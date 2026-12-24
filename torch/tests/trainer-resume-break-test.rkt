#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           rackunit
           (only-in (submod "../data/loader.rkt" private) dataloader-generator)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train.rkt" lambda-callback)
           (only-in "private/exception-kit.rkt"
                    breaking-at check-exact config failed-file failing-after-draw fit-seeded)
           (only-in "private/race-harness.rkt" with-race-hook))

  (define (check-exact-after-break c what point occurrence batch
                                   #:epoch [epoch 1]
                                   #:hook [hook '#:on-train-batch-end]
                                   #:after [earlier '()])
    (define-values (break-here! arming) (breaking-at point occurrence epoch batch #:hook hook))
    (with-race-hook break-here!
      (apply check-exact c (format "~a, break ~a of ~a" what occurrence point)
             (append earlier (list arming)))))

  (for* ([a (in-list '(1 2 4))]
         [workers (in-list '(0 1))]
         [interval (in-list '(#f 4))])
    (define c (config #:accumulate a #:workers workers #:val-check-interval interval))
    (define what (format "accumulating ~a, ~a workers, ~a" a workers
                         (if interval "validating" "not validating")))
    (test-case (format "#684: a break as the fit moves to the next batch, ~a" what)
      (for* ([batch (in-list '(1 2 3))]
             [occurrence (in-range 4)])
        (check-exact-after-break c what 'batch-moving occurrence batch)))
    (test-case (format "#684: a break as the fit leaves the epoch's last batch, ~a" what)
      (check-exact-after-break c what 'epoch-closing 0 7)))

  (test-case "#684: a break as a validation loop is marked over"
    (for* ([a (in-list '(1 4))]
           [occurrence (in-range 1 3)])
      (check-exact-after-break (config #:accumulate a #:val-check-interval 4)
                               (format "accumulating ~a" a)
                               'loop-finishing occurrence 3 #:hook '#:on-validation-batch-end)))

  (test-case "#684: a break as the optimizer's step is counted"
    (for* ([a (in-list '(1 4))]
           [occurrence (in-range 1 3)])
      (check-exact-after-break (config #:accumulate a #:schedulers? #f)
                               (format "accumulating ~a" a)
                               'step-marking occurrence 3 #:hook '#:on-before-optimizer-step)))

  (test-case "#684: a break between the phase a resume goes on from and its random state"
    (for ([occurrence (in-range 12)])
      (check-exact-after-break (config #:val-check-interval 4) "a validation loop" 'resume-phase
                               occurrence 3)))

  (test-case "#684: a break as a batch stepped by hand is marked stepped"
    (for ([occurrence (in-range 1 3)])
      (check-exact-after-break (config #:accumulate 1 #:manual? #t) "stepping by hand"
                               'resume-phase occurrence 3 #:hook '#:on-before-optimizer-step)))

  (test-case "#684: a break as a resumed fit takes up the saved batch"
    (for* ([failing (in-list (list (failing-after-draw 1 2) (failing-after-draw 1 6)))]
           [occurrence (in-range 1 8)])
      (check-exact-after-break (config) "resumed" 'saved-batch-marking occurrence #f
                               #:hook '#:on-train-start #:after (list failing))))

  (test-case "#684: a break before a resumed fit takes up the saved batch writes no checkpoint"
    (with-temporary-directory (dir #:template "taking-up-~a")
      (define-values (break-here! arming)
        (breaking-at 'saved-batch-marking 0 1 #f #:hook '#:on-train-start))
      (define path (failed-file (config) dir (failing-after-draw 1 2)))
      (define saved (file->bytes path))
      (with-race-hook break-here!
        (failed-file (config) dir arming #:ckpt-path path))
      (check-equal? (file->bytes path) saved)))

  (test-case "#684: breaks stay enabled in steps, validation, hooks and the random state's save"
    (define disabled '())
    (define ((noting where) . _)
      (unless (break-enabled)
        (set! disabled (cons where disabled))))
    (define reads 0)
    (define (observed loader)
      (chaperone-struct loader dataloader-generator
                        (lambda (_loader g)
                          (set! reads (add1 reads))
                          ((noting 'save))
                          g)))
    (void (fit-seeded (config #:generator? #t #:val-check-interval 4) 0
                      #:observing observed
                      #:callbacks (list (lambda-callback
                                         #:on-train-batch-start (noting 'batch)
                                         #:on-before-backward (noting 'step)
                                         #:on-before-optimizer-step (noting 'optimizer)
                                         #:on-validation-batch-end (noting 'validation)
                                         #:on-validation-end (noting 'validation-end)
                                         #:on-train-epoch-end (noting 'epoch-end)))))
    (check-true (positive? reads))
    (check-equal? disabled '()))

  (test-case "#684: a break once the epoch is closed leaves no batch to resume at"
    (for ([occurrence (in-range 1 7)])
      (with-temporary-directory (dir #:template "closed-~a")
        (define-values (break-here! arming)
          (breaking-at 'epoch-closing occurrence 1 7))
        (define path
          (with-race-hook break-here!
            (failed-file (config) dir arming)))
        (check-exn #rx"saved on an exception outside a training batch"
                   (lambda () (fit-seeded (config) 0 #:ckpt-path path)))))))
