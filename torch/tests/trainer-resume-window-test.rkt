#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" default-collate)
           (only-in "../main.rkt" + rand-like)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train/private/restore.rkt" rng-bundle)
           (only-in "private/checkpoint-kit.rkt"
                    check-malformed-refused check-refused-before-any-hook loop-edit
                    mid-epoch-file removed)
           (only-in "private/exception-kit.rkt"
                    check-exact config failed-file failing-after-draw failing-in-validation
                    failing-next-bundle fit-seeded resume-rng-entry)
           (only-in "private/trainer-kit.rkt" failing-at toy-loader))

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
    (for ([failing (in-list (list (failing-after-draw 1 2) (failing-in-validation 1)))]
          [where (in-list '("training" "validating"))])
      (check-exact (config #:val-check-interval 1) (format "fails while ~a" where) failing)))

  (for* ([a (in-list '(1 2 4))]
         [interval (in-list '(4 #f))])
    (define (validating val-generator?)
      (config #:accumulate a #:val? #t #:val-check-interval interval
              #:val-generator? val-generator?))
    (define when-due (if interval (format "each ~a batches" interval) "once an epoch"))
    (test-case (format "#668: a failure in a validation loop ~a, accumulating ~a" when-due a)
      (for ([val-generator? (in-list '(#f #t))])
        (define c (validating val-generator?))
        (define what (format "own generator ~a" val-generator?))
        (check-exact c what (failing-in-validation 1))
        (check-exact c (format "~a, twice" what)
                     (failing-in-validation 2) (failing-in-validation 0))))
    (test-case (format "#668: a failure once the validation loop ~a is over, accumulating ~a"
                       when-due a)
      (for ([val-generator? (in-list '(#f #t))])
        (check-exact (validating val-generator?) (format "own generator ~a" val-generator?)
                     (failing-at 1 #f #:hook '#:on-validation-end)))))

  (test-case "#668: a failure in training, then one in the validation loop that ends the window"
    (check-exact (config #:val-check-interval 4) "training first"
                 (failing-after-draw 1 2) (failing-in-validation 1))
    (check-exact (config #:val-check-interval 4) "validation first"
                 (failing-in-validation 1) (failing-after-draw 1 6)))

  (test-case "#668: without accumulation, a failure after the batch drew"
    (for* ([generator? (in-list '(#f #t))]
           [workers (in-list '(0 1))])
      (check-exact (config #:accumulate 1 #:generator? generator? #:workers workers
                           #:collate jittering-collate)
                   (format "own generator ~a, workers ~a" generator? workers)
                   (failing-after-draw 1 3))))

  (test-case "#668: a failure while the next window's streams are taken"
    (for* ([a (in-list '(1 2 4))]
           [generator? (in-list '(#f #t))]
           [workers (in-list '(0 1))])
      (define-values (observed failing) (failing-next-bundle 1 3))
      (check-exact (config #:accumulate a #:generator? generator? #:workers workers
                           #:collate jittering-collate)
                   (format "accumulating ~a, own generator ~a, workers ~a" a generator? workers)
                   #:observing observed failing))
    (for ([a (in-list '(1 4))])
      (define-values (observed failing) (failing-next-bundle 1 #f #:hook '#:on-validation-end))
      (check-exact (config #:accumulate a #:val-check-interval 4)
                   (format "accumulating ~a, after a validation loop" a)
                   #:observing observed failing)))

  (test-case "#668: gradient-accumulation-scheduler's epochs, accumulating and not"
    (for* ([factors (in-list (list (hasheqv 0 4 1 1) (hasheqv 0 1 1 4)))]
           [batch (in-list '(3 6))])
      (check-exact (config #:accumulate 1 #:factors factors)
                   (format "~a, batch ~a" factors batch)
                   (failing-after-draw 1 batch))))

  (test-case "#668: a file holds the streams its resume goes on from, unless they are the save's"
    (with-temporary-directory (dir #:template "kept-~a")
      (define (entry a failing)
        (~> (config #:accumulate a #:val-check-interval 4) (failed-file dir failing)
            resume-rng-entry))
      (check-true (hash? (entry 1 (failing-at 1 3))))
      (check-true (hash? (entry 2 (failing-at 1 3))))
      (check-true (hash? (entry 4 (failing-in-validation 1))))
      (check-false (entry 4 (failing-at 1 3 #:hook '#:on-train-batch-end)))
      (check-false (entry 4 (failing-at 1 #f #:hook '#:on-validation-end)))))

  (test-case "#668: a file without its window's streams resumes on those of the failure"
    (with-temporary-directory (dir #:template "older-~a")
      (define c (config))
      (define (failed name edits)
        (failed-file c (build-path dir name) (failing-after-draw 1 2) #:edits edits))
      (define path (failed "newer" '()))
      (define older
        (failed "older" (list (loop-edit "resume_rng" removed))))
      (check-true (hash? (resume-rng-entry path)))
      (check-false (resume-rng-entry older))
      (define straight (fit-seeded c 0))
      (define resumed (fit-seeded c 12345 #:ckpt-path older))
      (check-equal? (hash-ref resumed 'global-step) (hash-ref straight 'global-step))
      (check-equal? (hash-ref resumed 'loader-generators) (hash-ref straight 'loader-generators))
      (check-not-equal? (hash-ref resumed 'parameters) (hash-ref straight 'parameters))
      (check-equal? (hash-ref (fit-seeded c 12345 #:ckpt-path path) 'parameters)
                    (hash-ref straight 'parameters))))

  (test-case "#668: a resume_rng without a current_generator is refused, naming the key"
    (with-temporary-directory (dir #:template "no-generator-~a")
      (define bundle (hash-remove (rng-bundle) "current_generator"))
      (check-refused-before-any-hook
       #rx"cannot be resumed.*key: \"loops.fit_loop.resume_rng.current_generator"
       (mid-epoch-file dir "one.ckpt" #:edits (list (loop-edit "resume_rng" bundle)))
       (toy-loader 8)
       "no current_generator")))

  (check-malformed-refused
   (list (list '("loops" "fit_loop" "resume_rng") 1)
         (list '("loops" "fit_loop" "resume_rng") (hash "racket" '(0 0 0 0 0 0)))
         (list '("loops" "fit_loop" "epoch_start_rng" "current_generator") removed)
         (list '("rng" "current_generator") removed))
   (lambda () (toy-loader 8))
   #:template "malformed-resume-rng-~a" #:law "#668"))
