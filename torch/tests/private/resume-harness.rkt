#lang racket/base

(require (only-in racket/list append* last remove-duplicates take)
         (only-in racket/match match match* match-define)
         (only-in racket/path file-name-from-path)
         (only-in racket/string string-replace)
         rackunit
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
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
    (define loss (* (mse-loss (net x) y) temperature scale))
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

(define (training-world #:generator? [generator? #f] #:workers [workers 0])
  (define seen (box '()))
  (define g (and generator? (make-generator 11)))
  (define source (make-generator 3))
  (world (Resumable seen)
         (dataloader (data 16 source) #:batch-size 2 #:shuffle? #t #:generator g
                     #:workers workers)
         (dataloader (data 8 source) #:batch-size 4)
         (list (hparam-scheduler 'temperature (lambda (t) (/ 1.0 (add1 t))))
               (counting-callback)
               (averaging)
               (metric-reader))
         (if g (list g) '())
         seen))

(define (fixture-world dir #:generator? [generator? #f] #:workers [workers 0])
  (define w (training-world #:generator? generator? #:workers workers))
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

(define (callback-states w r dir)
  (for/list ([cb (in-list (world-callbacks w))])
    (define hook (callback-hook cb 'state-dict))
    (and hook (dir-relative dir (comparable (hook cb r))))))

(define (snapshot leg-run)
  (match-define (leg w r _logger _saver dir _from _rows) leg-run)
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
          'files (directory-names dir)
          'epoch (run-epoch r)
          'global-step (run-global-step r)
          'best-k (match (monitor-checkpoint w)
                    [#f #f]
                    [cb (for/hash ([(path score) (in-hash (model-checkpoint-best-k-models cb))])
                          (values (path->string (file-name-from-path path)) score))])))

(struct leg (world run logger saver dir from epoch-end-rows))

(define (seed! n)
  (manual-seed! n)
  (random-seed n))

(define (fit-leg make-world dir fit-args #:seed seed #:ckpt-path [ckpt-path #f] #:bounds bounds
                 #:saver make-saver #:from [from ckpt-path])
  (seed! seed)
  (define w (make-world dir))
  (define l (collecting-logger))
  (define saver (make-saver dir))
  (define epoch-end-rows (box #f))
  (define row-marker
    (lambda-callback #:on-train-epoch-end
                     (lambda (_r) (set-box! epoch-end-rows (length (collecting-steps l))))))
  (define r
    (apply-keywords fit
                    (append bounds
                            fit-args
                            (list (cons '#:val (world-val w))
                                  (cons '#:logger l)
                                  (cons '#:callbacks
                                        (append (world-callbacks w) (list row-marker saver)))
                                  (cons '#:ckpt-path ckpt-path)))
                    (world-trainer w)
                    (world-train w)))
  (leg w r l saver dir from (unbox epoch-end-rows)))

(define (mid-epoch-file? path)
  (and path
       (member (~> (read-checkpoint path) (hash-ref "loops") (hash-ref "fit_loop") (hash-ref "phase"))
               '("batch-end" "validation-end"))
       #t))

(define (rows-before-resume l next)
  (define rows (collecting-steps (leg-logger l)))
  (if (and next (mid-epoch-file? (leg-from next)))
      (take rows (leg-epoch-end-rows l))
      rows))

(define (fingerprints l)
  (~> (leg-world l) world-fingerprints unbox reverse))

(define (latest-best saver _r _dir)
  (model-checkpoint-best-model-path saver))

(define (check-resume make-world #:split [splits '()] #:total n #:fit-args [fit-args '()]
                      #:split-step [split-step #f]
                      #:saver [chosen-saver #f]
                      #:resume-path [resume-path latest-best]
                      #:keeps-resumed-from? [keeps? #f])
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
        (cons (fit-leg make-world split-dir fit-args #:seed 12345 #:saver make-saver
                       #:ckpt-path ckpt-path
                       #:from (if (eq? ckpt-path 'last)
                                  (model-checkpoint-last-model-path (leg-saver previous))
                                  ckpt-path)
                       #:bounds bounds)
              legs)))
    (define straight-files (hash-ref straight-snapshot 'files))
    (match-define (cons _ resumed-legs) legs)
    (define resumed
      (map (lambda (l) (~> l leg-from file-name-from-path path->string)) resumed-legs))
    (define expected
      (if keeps?
          (hash-set straight-snapshot 'files
                    (~> (append straight-files resumed) remove-duplicates (sort string<?)))
          straight-snapshot))
    (when keeps?
      (check-not-equal? (hash-ref expected 'files) straight-files
                        "the straight run deletes a file the split run resumed from"))
    (define actual (snapshot (last legs)))
    (for ([(key v) (in-hash expected)])
      (check-equal? (hash-ref actual key) v (format "resume law: ~a" key)))
    (check-equal? (append* (map rows-before-resume legs (append (cdr legs) (list #f))))
                  (collecting-steps (leg-logger straight))
                  "resume law: the logged rows")
    (check-equal? (collecting-hparams (leg-logger first-leg))
                  (collecting-hparams (leg-logger straight))
                  "resume law: the hyperparameter row")
    (check-equal? (append* (map fingerprints legs)) (fingerprints straight)
                  "resume law: the batches drawn")))
