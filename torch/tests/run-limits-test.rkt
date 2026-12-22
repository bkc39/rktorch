#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" Small)
           (only-in "private/lightning-names.rkt" fixture)
           (only-in "private/stopping-world.rkt" fit-hooks [fixture stopping-fixture])
           (only-in "private/trainer-kit.rkt" apply-keywords toy-loader)
           (only-in "private/within.rkt" bounded-test))

  (define (limits r)
    (list (run-max-epochs r) (run-max-steps r)))

  (define-trainer Limited (net read!)
    (define-init (note!) (set! net (Linear 2 1)) (set! read! note!))
    (define-optimizers (read! run) (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define (limits-read batches keyword-values #:callbacks [callbacks '()])
    (define read '())
    (define (read! r) (set! read (cons (limits r) read)))
    (define r
      (apply-keywords fit
                      (append keyword-values
                              (list '(#:logger . #f)
                                    (cons '#:callbacks
                                          (cons (lambda-callback #:setup
                                                                 (lambda (r _stage) (read! r)))
                                                callbacks))))
                      (Limited read!)
                      (toy-loader (* 2 batches))))
    (read! r)
    (reverse read))

  (bounded-test "T4a-L18: the limits are the fit's in setup, in define-optimizers and after it"
    (for ([row (in-list '((((#:max-epochs . 3)) (3 #f))
                          (((#:max-steps . 7)) (#f 7))
                          (((#:max-epochs . 3) (#:max-steps . 7)) (3 7))
                          (((#:max-epochs . 3) (#:fast-dev-run . #t)) (1 1))
                          (((#:max-epochs . 3) (#:max-steps . 7) (#:fast-dev-run . 3)) (1 3))))])
      (match-define (list kws want) row)
      (check-equal? (limits-read 4 kws) (list want want want) (format "~s" kws))))

  (bounded-test "T4a-L18: a fit with neither limit is refused, a timer or not"
    (for ([callbacks (in-list (list '() (list (timer #:duration 60))))])
      (check-exn #rx"#:max-epochs" (lambda ()
                                     (limits-read 4 '((#:max-epochs . #f) (#:max-steps . #f))
                                                  #:callbacks callbacks)))))

  (define (lightning-limit row key)
    (match (hash-ref row key)
      [-1 #f]
      [n n]))

  (bounded-test "T4a-L19: the limits are Lightning's max_epochs and max_steps on the fixture table"
    (for ([row (in-list (hash-ref fixture 'stepping))])
      (define want
        (list (lightning-limit row 'max-epochs-read) (lightning-limit row 'max-steps-read)))
      (define (opt key) (hash-ref row key #f))
      (check-equal? (limits-read (opt 'train)
                                 (list (cons '#:max-epochs (opt 'max-epochs))
                                       (cons '#:max-steps (opt 'max-steps))
                                       (cons '#:accumulate-grad-batches (opt 'accumulate))
                                       (cons '#:limit-train-batches (opt 'limit))
                                       (cons '#:fast-dev-run (opt 'fast-dev-run))))
                    (list want want want)
                    (format "~s" row))))

  (define (nothing-left-hooks name)
    (hash-ref (hash-ref stopping-fixture 'nothing-left) name))

  (define (resumed-hooks bound . callbacks)
    (with-temporary-directory (dir #:template "nothing-left-~a")
      (define saver (model-checkpoint #:dirpath dir))
      (define (go callbacks ckpt-path)
        (apply-keywords fit
                        (list bound '(#:logger . #f) (cons '#:callbacks callbacks)
                              (cons '#:ckpt-path ckpt-path))
                        (Small)
                        (toy-loader 4)))
      (void (go (list saver) #f))
      (fit-hooks
       (lambda (hooks)
         (go (append callbacks (list hooks)) (model-checkpoint-best-model-path saver))))))

  (bounded-test "T4a-L21: a fit with nothing left to train runs no train hook, as in Lightning"
    (check-equal? (resumed-hooks '(#:max-epochs . 2)) (nothing-left-hooks 'at-max-epochs))
    (check-equal? (resumed-hooks '(#:max-steps . 2)) (nothing-left-hooks 'at-max-steps))
    (check-equal? (resumed-hooks '(#:max-epochs . 2)
                                 (lambda-callback #:state-key "stopper"
                                                  #:on-fit-start request-stop!))
                  (nothing-left-hooks 'stopped-in-on-fit-start))
    (check-equal? (fit-hooks
                   (lambda (hooks)
                     (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                          #:callbacks (list (lambda-callback #:state-key "stopper"
                                                             #:on-fit-start request-stop!)
                                            hooks))))
                  (nothing-left-hooks 'stopped-in-on-fit-start))))
