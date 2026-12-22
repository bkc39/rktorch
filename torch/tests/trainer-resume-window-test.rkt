#lang racket/base

(module+ test
  (require (only-in racket/match match match-define struct*)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in "../main.rkt"
                    + generator-state make-generator manual-seed! rand-like randn rng-state)
           (only-in "../nn.rkt"
                    Dropout Linear Sequential adamw cosine-annealing-lr mse-loss
                    optimizer-state-dict parameters scheduler-state-dict state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/saved-tree.rkt" fit-loop)
           (only-in "private/checkpoint-kit.rkt"
                    check-malformed-refused edit-at removed reshaping)
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at toy-loader))

  (define epochs 3)

  (struct config (accumulate dropout shuffle? schedulers? rows workers generator? collate
                             val-check-interval)
    #:name config-struct
    #:constructor-name make-config)

  (define (config #:accumulate [accumulate 4] #:dropout [dropout 0.5] #:shuffle? [shuffle? #t]
                  #:schedulers? [schedulers? #t] #:rows [rows 16] #:workers [workers 0]
                  #:generator? [generator? #f] #:collate [collate default-collate]
                  #:val-check-interval [val-check-interval #f])
    (make-config accumulate dropout shuffle? schedulers? rows workers generator? collate
                 val-check-interval))

  (define-trainer Dropping (net schedulers?)
    (define-init (p s?)
      (set! net (Sequential (Linear 4 8) (Dropout #:p p) (Linear 8 1)))
      (set! schedulers? s?))
    (define-optimizers
      (define opt (adamw (parameters net) #:lr 0.01))
      (if schedulers?
          (values opt (scheduler-config (cosine-annealing-lr opt #:t-max 6) #:interval 'step))
          opt))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

  (define (outcome tr r generators)
    (hasheq 'parameters (comparable (state-dict tr))
            'optimizers (for/list ([opt (in-list (run-optimizers r))])
                          (comparable (optimizer-state-dict opt tr)))
            'schedulers (for/list ([c (in-list (run-schedulers r))])
                          (~> c scheduler-config-scheduler scheduler-state-dict))
            'global-step (run-global-step r)
            'cpu-rng (host-bytes (rng-state))
            'racket-rng (pseudo-random-generator->vector (current-pseudo-random-generator))
            'loader-generators (map (lambda (g) (host-bytes (generator-state g))) generators)))

  (define (fit-seeded c seed #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
    (match-define (struct* config-struct ([accumulate a] [dropout p] [shuffle? shuffle?]
                                          [schedulers? schedulers?] [rows rows]
                                          [workers workers] [generator? generator?]
                                          [collate collate] [val-check-interval interval]))
      c)
    (manual-seed! seed)
    (random-seed seed)
    (define source (make-generator 3))
    (define (data n)
      (tensor-dataset (randn n 4 #:generator source) (randn n 1 #:generator source)))
    (define tr (Dropping p schedulers?))
    (define g (and generator? (make-generator 11)))
    (define val-g (make-generator 13))
    (define train
      (dataloader (data rows) #:batch-size 2 #:shuffle? shuffle? #:generator g #:workers workers
                  #:collate collate))
    (define val
      (and interval (dataloader (data 8) #:batch-size 2 #:shuffle? #t #:generator val-g)))
    (define r
      (call-with-quiet-stderr
       (lambda ()
         (fit tr train #:val val #:val-check-interval interval #:max-epochs epochs #:logger #f
              #:accumulate-grad-batches a #:callbacks callbacks #:ckpt-path ckpt-path))))
    (outcome tr r (if g (list g val-g) (list val-g))))

  (define (failing-after-draw epoch batch)
    (lambda-callback #:on-before-backward
                     (lambda (r _loss)
                       (when (equal? (list (run-epoch r) (run-batch-index r)) (list epoch batch))
                         (error 'fit "planned failure")))))

  (define (failed-file c dir failing #:seed [seed 0] #:ckpt-path [ckpt-path #f]
                       #:edits [edits '()])
    (check-exn #rx"planned failure"
               (lambda ()
                 (fit-seeded c seed #:ckpt-path ckpt-path
                             #:callbacks (append edits
                                                 (list failing
                                                       (on-exception-checkpoint #:dirpath dir))))))
    (build-path dir "on_exception.ckpt"))

  (define (window-start-entry path)
    (~> path read-checkpoint fit-loop (hash-ref "window_start_rng" #f)))

  (define (check-exact c what . failures)
    (with-temporary-directory (dir #:template "window-~a")
      (define straight (fit-seeded c 0))
      (define path
        (for/fold ([path #f]) ([failing (in-list failures)] [k (in-naturals)])
          (failed-file c (build-path dir (number->string k)) failing #:ckpt-path path
                       #:seed (if path 777 0))))
      (define resumed (fit-seeded c 12345 #:ckpt-path path))
      (for ([(key v) (in-hash straight)])
        (check-equal? (hash-ref resumed key) v (format "~a: ~a" what key)))))

  (for* ([shuffle? (in-list '(#t #f))]
         [schedulers? (in-list '(#t #f))])
    (test-case (format "#668: the resumed fit equals the straight one, shuffled ~a, schedulers ~a"
                       shuffle? schedulers?)
      (for* ([a (in-list '(1 2 4))]
             [p (in-list '(0.5 0.0))])
        (check-exact (config #:accumulate a #:dropout p #:shuffle? shuffle?
                             #:schedulers? schedulers?)
                     (format "accumulating ~a, p ~a" a p)
                     (failing-at 1 3)))))

  (for ([batch (in-list '(4 5 6 7))]
        [where (in-list '("the first" "the second" "the third" "the last"))])
    (test-case (format "#668: a failure at ~a batch of a window, after its Dropout drew" where)
      (check-exact (config) (format "batch ~a" batch) (failing-after-draw 1 batch))))

  (test-case "#668: a failure in a short last window"
    (for* ([rows (in-list '(14 13))]
           [generator? (in-list '(#f #t))]
           [batch (in-list '(5 6))])
      (check-exact (config #:rows rows #:generator? generator?)
                   (format "~a rows, batch ~a" rows batch)
                   (failing-after-draw 1 batch)))
    (check-exact (config #:accumulate 2 #:rows 14) "a window of one batch"
                 (failing-after-draw 1 6)))

  (for ([batches (in-list '((3 1) (1 3) (2 2) (3 2 0)))])
    (test-case (format "#668: failures at batches ~a of one window, each fit resuming the last" batches)
      (for* ([workers (in-list '(0 1))]
             [generator? (in-list '(#f #t))])
        (apply check-exact (config #:rows 15 #:workers workers #:generator? generator?)
               (format "workers ~a, own generator ~a" workers generator?)
               (for/list ([batch (in-list batches)]) (failing-after-draw 1 batch))))))

  (define (jittering-collate samples)
    (define-values (x y) (default-collate samples))
    (values (+ x (rand-like x)) y))

  (for ([workers (in-list '(0 1 2))])
    (test-case (format "#668: a drawing #:collate and the loader's generator, #:workers ~a" workers)
      (for* ([generator? (in-list '(#f #t))]
             [rows (in-list '(16 15))]
             [batch (in-list '(1 3 6 7))])
        (check-exact (config #:workers workers #:generator? generator? #:rows rows
                             #:collate jittering-collate)
                     (format "own generator ~a, ~a rows, batch ~a" generator? rows batch)
                     (failing-after-draw 1 batch)))))

  (test-case "#668: a validation loop inside the window draws from its loader's generator again"
    (check-exact (config #:val-check-interval 1) "validating each batch" (failing-after-draw 1 2)))

  (test-case "#668: only a fit that accumulates keeps the streams of its window's start"
    (with-temporary-directory (dir #:template "kept-~a")
      (define (entry a)
        (~> (config #:accumulate a) (failed-file dir (failing-at 1 3)) window-start-entry))
      (check-false (entry 1))
      (check-true (hash? (entry 2)))))

  (test-case "#668: a file without its window's streams resumes on those of the failure"
    (with-temporary-directory (dir #:template "older-~a")
      (define c (config))
      (define (failed name edits)
        (failed-file c (build-path dir name) (failing-after-draw 1 2) #:edits edits))
      (define path (failed "newer" '()))
      (define older
        (failed "older"
                (list (reshaping "window"
                                 (edit-at '("loops" "fit_loop" "window_start_rng") removed)))))
      (check-true (hash? (window-start-entry path)))
      (check-false (window-start-entry older))
      (define straight (fit-seeded c 0))
      (define resumed (fit-seeded c 12345 #:ckpt-path older))
      (check-equal? (hash-ref resumed 'global-step) (hash-ref straight 'global-step))
      (check-equal? (hash-ref resumed 'loader-generators) (hash-ref straight 'loader-generators))
      (check-not-equal? (hash-ref resumed 'parameters) (hash-ref straight 'parameters))
      (check-equal? (hash-ref (fit-seeded c 12345 #:ckpt-path path) 'parameters)
                    (hash-ref straight 'parameters))))

  (check-malformed-refused
   (list (list '("loops" "fit_loop" "window_start_rng") 1)
         (list '("loops" "fit_loop" "window_start_rng") (hash "racket" '(0 0 0 0 0 0))))
   (lambda () (toy-loader 8))
   #:template "malformed-window-start-~a" #:law "#668"))
