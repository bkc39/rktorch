#lang racket/base

(require (only-in racket/file file->bytes)
         (only-in racket/list append* last remove-duplicates take)
         (only-in racket/match match match* match-define struct*)
         (only-in racket/path file-name-from-path)
         (only-in racket/string string-replace)
         rackunit
         (only-in threading ~> ~>>)
         (only-in "../../data/loader.rkt" dataloader default-collate tensor-dataset)
         (only-in "../../main.rkt"
                  * + arange copy! generator-state make-generator manual-seed! ones randn rng-state
                  tensor->list with-no-grad zeros)
         (only-in "../../nn.rkt"
                  Dropout Linear Sequential adamw cosine-annealing-lr ema ema-n-averaged
                  ema-update! grad-scaler-state-dict linear-lr mse-loss named-parameters
                  optimizer-state-dict scheduler-state-dict sequential-lr set-ema-n-averaged!
                  state-dict weight-decay-param-groups)
         (only-in "../../private/util.rkt" with-temporary-directory)
         "../../train.rkt"
         (only-in "../../train/private/types.rkt" callback-hook)
         (only-in "checkpoint-kit.rkt" directory-names)
         (only-in "comparable.rkt" comparable host-bytes)
         (only-in "trainer-kit.rkt"
                  apply-keywords collecting-hparams collecting-logger collecting-steps))

(provide check-resume
         every-epoch-saver
         fixture-fit-args
         fixture-world
         training-world
         (struct-out world))

(struct world (trainer train val callbacks generators fingerprints))

(define (resumable-net)
  (Sequential (Linear 4 8) (Dropout #:p 0.5) (Linear 8 1)))

(define-trainer Resumable (net temperature scale seen)
  (define-init (s)
    (set! net (resumable-net))
    (set! temperature 1.0)
    (set! scale 1.0)
    (set! seen s))
  (define-hparams temperature scale)
  (define-optimizers
    (define opt (adamw (weight-decay-param-groups net #:weight-decay 0.1) #:lr 0.01))
    (define warmup (linear-lr opt #:start-factor 0.1 #:total-iters 2))
    (values opt
            (scheduler-config (sequential-lr opt (list warmup (cosine-annealing-lr opt #:t-max 6))
                                             #:milestones '(2))
                              #:interval 'step)))
  (define-training-step (x y i)
    (set-box! seen (cons (tensor->list i) (unbox seen)))
    (define loss (~> (net x) (mse-loss y) (* temperature scale)))
    (log! 'train-loss loss)
    (log! 'train-mean loss #:on-step? #f #:on-epoch? #t)
    (when (= (run-batch-index run) 6)
      (log! 'rare loss))
    loss)
  (define-hook (on-train-epoch-start)
    (set! scale (* scale 0.5)))
  (define-validation-step (x y _i)
    (log! 'val-loss (mse-loss (net x) y) #:on-step? #t)))

(define (metric-reader)
  (define reads '())
  (lambda-callback #:state-key "metric-reader"
                   #:on-train-epoch-start
                   (lambda (r)
                     (define named
                       (for/list ([key (in-list '(train-loss train-mean rare val-loss))])
                         (run-metric r key)))
                     (set! reads (cons (list (run-epoch r) named (run-metrics r)) reads)))
                   #:state-dict (lambda (_r) reads)
                   #:load-state! (lambda (_r state) (set! reads state))))

(define (counting-callback)
  (define count 0)
  (define total (zeros 1))
  (lambda-callback #:state-key "counting"
                   #:on-train-batch-end (lambda (_r . _)
                                          (set! count (add1 count))
                                          (set! total (+ total (ones 1))))
                   #:state-dict (lambda (_r) (hash "count" count "total" total))
                   #:load-state! (lambda (_r state)
                                   (set! count (hash-ref state "count"))
                                   (set! total (hash-ref state "total")))))

(define-callback averaging (average e)
  (define-init () (set! average (resumable-net)) (set! e #f))
  (define-state-key "averaging")
  (define-hook (setup _stage)
    (set! e (ema (run-trainer run) average #:decay 0.9)))
  (define-hook (on-train-batch-end _loss _extra . _batch) (ema-update! e))
  (define-hook (state-dict)
    (hash "n" (ema-n-averaged e) "average" (make-immutable-hash (named-parameters average))))
  (define-hook (load-state! state)
    (with-no-grad
      (for ([entry (in-list (named-parameters average))])
        (match-define (cons name p) entry)
        (copy! p (hash-ref (hash-ref state "average") name))))
    (set-ema-n-averaged! e (hash-ref state "n"))))

(define (data n generator)
  (tensor-dataset (randn n 4 #:generator generator)
                  (randn n 1 #:generator generator)
                  (arange n)))

(define fixture-fit-args
  '((#:accumulate-grad-batches . 2) (#:gradient-clip-val . 0.5) (#:log-every-n-steps . 3)))

(define (own-train-generator)
  (values (make-generator 11) #f))

(define (training-world #:generator? [generator? #f] #:loader-generators [make-generators #f]
                        #:workers [workers 0] #:collate [collate default-collate])
  (define seen (box '()))
  (define-values (g val-g)
    (cond
      [make-generators (make-generators)]
      [generator? (own-train-generator)]
      [else (values #f #f)]))
  (define source (make-generator 3))
  (world (Resumable seen)
         (dataloader (data 16 source) #:batch-size 2 #:shuffle? #t #:generator g
                     #:workers workers #:collate collate)
         (dataloader (data 8 source) #:batch-size 4 #:shuffle? (and val-g #t) #:generator val-g)
         (list (hparam-scheduler 'temperature (lambda (t) (/ 1.0 (add1 t))))
               (counting-callback)
               (averaging)
               (metric-reader))
         (remove-duplicates (filter values (list g val-g)) eq?)
         seen))

(define (fixture-world dir #:generator? [generator? #f] #:loader-generators [make-generators #f]
                       #:workers [workers 0])
  (define w (training-world #:generator? generator? #:loader-generators make-generators
                            #:workers workers))
  (struct-copy world w
               [callbacks (append (world-callbacks w)
                                  (list (model-checkpoint #:dirpath dir #:monitor 'val-loss
                                                          #:save-top-k 2)))]))

(define (every-epoch-saver dir)
  (model-checkpoint #:dirpath dir #:filename "split-{epoch}-{step}" #:save-top-k -1))

(define ((every-steps-saver n) dir)
  (model-checkpoint #:dirpath dir #:filename "split-{epoch}-{step}" #:save-top-k -1
                    #:every-n-train-steps n))

(define (monitor-checkpoint w)
  (for/first ([cb (in-list (world-callbacks w))] #:when (model-checkpoint? cb)) cb))

(define (dir-relative dir v)
  (define here (path->string dir))
  (let walk ([v v])
    (match v
      [(? string?) (string-replace v here "<leg>")]
      [(? path?) (walk (path->string v))]
      [(? hash?) (for/hash ([(k x) (in-hash v)]) (values (walk k) (walk x)))]
      [(cons a d) (cons (walk a) (walk d))]
      [_ v])))

(define (without-keys v ignored)
  (define (ignored? k)
    (memq (if (string? k) (string->symbol k) k) ignored))
  (let walk ([v v])
    (match v
      [(? hash?) (for/hash ([(k x) (in-hash v)] #:unless (ignored? k)) (values k (walk x)))]
      [(cons a d) (cons (walk a) (walk d))]
      [_ v])))

(define (callback-states w r dir)
  (for/list ([cb (in-list (world-callbacks w))])
    (define hook (callback-hook cb 'state-dict))
    (and hook (dir-relative dir (comparable (hook cb r))))))

(define (checkpoint-contents dir)
  (for/hash ([name (in-list (directory-names dir))])
    (values name (~> (build-path dir name) read-checkpoint comparable (dir-relative dir _)))))

(define (snapshot leg-run)
  (match-define (struct* leg ([world w] [run r] [dir dir])) leg-run)
  (define tr (world-trainer w))
  (hasheq 'parameters (comparable (state-dict tr))
          'hparams (trainer-hparams tr)
          'optimizers (for/list ([opt (in-list (run-optimizers r))])
                        (comparable (optimizer-state-dict opt tr)))
          'schedulers (for/list ([c (in-list (run-schedulers r))])
                        (scheduler-state-dict (scheduler-config-scheduler c)))
          'scaler (and (run-grad-scaler r) (grad-scaler-state-dict (run-grad-scaler r)))
          'callbacks (callback-states w r dir)
          'cpu-rng (host-bytes (rng-state))
          'racket-rng (pseudo-random-generator->vector (current-pseudo-random-generator))
          'loader-generators (map (lambda (g) (host-bytes (generator-state g)))
                                  (world-generators w))
          'files (checkpoint-contents dir)
          'epoch (run-epoch r)
          'global-step (run-global-step r)
          'best-k (match (monitor-checkpoint w)
                    [#f #f]
                    [cb (for/hash ([(path score) (in-hash (model-checkpoint-best-k-models cb))])
                          (values (path->string (file-name-from-path path)) score))])))

(struct leg (world run logger saver dir from cuts))

(struct resumed-from (path bytes key step content))

(define (seed! n)
  (manual-seed! n)
  (random-seed n))

(define (mid-epoch-key tree)
  (match (~> tree (hash-ref "loops") (hash-ref "fit_loop"))
    [(hash-table ("phase" (and phase (or "batch-end" "validation-end"))) ("epoch" e)
                 ("batch_index" i))
     (list e i phase)]
    [_ #f]))

(define (resumed-from-file dir path)
  (define tree (read-checkpoint path))
  (resumed-from path (file->bytes path) (mid-epoch-key tree) (hash-ref tree "global_step")
                (~> tree comparable (dir-relative dir _))))

(define (row-marker l)
  (define cuts (make-hash))
  (define pending #f)
  (define (cut! _r . _)
    (when pending
      (hash-set! cuts pending (length (collecting-steps l)))
      (set! pending #f)))
  (values cuts
          (lambda-callback #:on-save-checkpoint
                           (lambda (_r tree) (set! pending (mid-epoch-key tree)))
                           #:on-validation-start cut!
                           #:on-train-batch-start cut!
                           #:on-train-epoch-end cut!
                           #:on-train-end cut!)))

(define (fit-leg make-world dir fit-args #:seed seed #:ckpt-path [ckpt-path #f] #:bounds bounds
                 #:saver make-saver #:from [from #f])
  (seed! seed)
  (define w (make-world dir))
  (define l (collecting-logger))
  (define saver (make-saver dir))
  (define-values (cuts marker) (row-marker l))
  (define r
    (apply-keywords fit
                    (append bounds
                            fit-args
                            (list (cons '#:val (world-val w))
                                  (cons '#:logger l)
                                  (cons '#:callbacks
                                        (append (world-callbacks w) (list marker saver)))
                                  (cons '#:ckpt-path ckpt-path)))
                    (world-trainer w)
                    (world-train w)))
  (leg w r l saver dir from cuts))

(define (rows-before-resume l next)
  (define rows (collecting-steps (leg-logger l)))
  (match (and next (resumed-from-key (leg-from next)))
    [#f rows]
    [key (take rows (hash-ref (leg-cuts l) key))]))

(define (check-resumed-from-kept! l)
  (match-define (struct* resumed-from ([path path] [bytes bytes] [step step])) (leg-from l))
  (when (and (file-exists? path) (~> (file->bytes path) (equal? bytes) not))
    (check > (hash-ref (read-checkpoint path) "global_step") step
           (format "resume law: the leg rewrote ~a, which it resumed from, at the same step"
                   (file-name-from-path path)))))

(define (fingerprints l)
  (~> (leg-world l) world-fingerprints unbox reverse))

(define (latest-best saver _r _dir)
  (model-checkpoint-best-model-path saver))

(define (check-resume make-world #:split [splits '()] #:total n #:fit-args [fit-args '()]
                      #:split-step [split-step #f]
                      #:saver [chosen-saver #f]
                      #:resume-path [resume-path latest-best]
                      #:keeps-resumed-from? [keeps? #f]
                      #:ignore-keys [ignored '()])
  (define (check-same actual expected what)
    (check-equal? (without-keys actual ignored) (without-keys expected ignored)
                  (format "resume law: ~a" what)))
  (define make-saver
    (or chosen-saver
        (match split-step
          [#f every-epoch-saver]
          [(list _ ...) (every-steps-saver 1)]
          [step (every-steps-saver step)])))
  (with-temporary-directory (root #:template "resume-~a")
    (define straight (fit-leg make-world (build-path root "straight") fit-args #:saver make-saver
                              #:seed 0 #:bounds (list (cons '#:max-epochs n))))
    (define straight-snapshot (snapshot straight))
    (define split-dir (build-path root "split"))
    (define (epochs-bound e) (list (cons '#:max-epochs e)))
    (define (steps-bound step) (list (cons '#:max-epochs n) (cons '#:max-steps step)))
    (match-define (cons first-bounds later-bounds)
      (match* (split-step splits)
        [(#f (cons _ _)) (map epochs-bound (append splits (list n)))]
        [((list steps ...) '()) (append (map steps-bound steps) (list (epochs-bound n)))]
        [(step '()) (list (steps-bound step) (epochs-bound n))]))
    (define first-leg
      (fit-leg make-world split-dir fit-args #:seed 0 #:saver make-saver #:bounds first-bounds))
    (define legs
      (for/fold ([legs (list first-leg)] #:result (reverse legs))
                ([bounds (in-list later-bounds)])
        (match-define (cons previous _) legs)
        (define ckpt-path (resume-path (leg-saver previous) (leg-run previous) (leg-dir previous)))
        (define from
          (~>> (if (eq? ckpt-path 'last)
                   (model-checkpoint-last-model-path (leg-saver previous))
                   ckpt-path)
               (resumed-from-file split-dir)))
        (define resumed-leg
          (fit-leg make-world split-dir fit-args #:seed 12345 #:saver make-saver
                   #:ckpt-path ckpt-path #:from from #:bounds bounds))
        (check-resumed-from-kept! resumed-leg)
        (cons resumed-leg legs)))
    (define straight-files (hash-ref straight-snapshot 'files))
    (match-define (cons _ resumed-legs) legs)
    (define expected
      (if keeps?
          (hash-set straight-snapshot 'files
                    (for/fold ([files straight-files]) ([l (in-list resumed-legs)])
                      (match-define (struct* resumed-from ([path path] [content content]))
                        (leg-from l))
                      (~> path file-name-from-path path->string (hash-set files _ content))))
          straight-snapshot))
    (when keeps?
      (check-not-equal? (~> expected (hash-ref 'files) hash-keys (sort string<?))
                        (~> straight-files hash-keys (sort string<?))
                        "the straight run deletes a file the split run resumed from"))
    (define actual (snapshot (last legs)))
    (for ([(key v) (in-hash expected)])
      (check-same (hash-ref actual key) v key))
    (check-same (append* (map rows-before-resume legs (append resumed-legs (list #f))))
                (collecting-steps (leg-logger straight))
                "the logged rows")
    (check-equal? (collecting-hparams (leg-logger first-leg))
                  (collecting-hparams (leg-logger straight))
                  "resume law: the hyperparameter row")
    (check-equal? (append* (map fingerprints legs)) (fingerprints straight)
                  "resume law: the batches drawn")))
