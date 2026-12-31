#lang racket/base

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in "../main.rkt" tensor->list)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/syntax-errors.rkt" check-refused)
           (only-in "private/trainer-kit.rkt" toy-loader))

  (define-syntax-parse-rule (events-of note!:id body:expr ...+)
    (let* ([events '()]
           [note! (lambda (event) (set! events (cons event events)))])
      body ...
      (reverse events)))

  (define-trainer (Staged note!)
    (define-field net (Linear 2 1))
    (define (scored stage x y)
      (note! stage)
      (mse-loss (net x) y))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (log! 'train 1.0)
      (scored 'train x y))
    (define-validation-step (x y)
      (log! 'val 2.0)
      (scored 'val x y))
    (define-test-step (x y)
      (log! 'test 3.0)
      (scored 'test x y))
    (define-predict-step (x _y)
      (note! 'predict)
      (tensor->list (net x))))

  (test-case "each step runs in its own loop, and what it logs is that loop's metric"
    (check-equal?
     (events-of note!
       (define r (fit (Staged note!) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2
                      #:num-sanity-val-steps 0 #:logger #f))
       (check-equal? (list (run-metric r 'train) (run-metric r 'val)) '(1.0 2.0)))
     '(train train val train train val))
    (check-equal?
     (events-of note!
       (define r (validate (Staged note!) (toy-loader 4) #:logger #f))
       (check-equal? (run-metrics r) (hasheq 'val 2.0)))
     '(val val))
    (check-equal?
     (events-of note!
       (define r (test (Staged note!) (toy-loader 4) #:logger #f))
       (check-equal? (run-metrics r) (hasheq 'test 3.0)))
     '(test test))
    (check-equal?
     (events-of note!
       (define outputs (predict (Staged note!) (toy-loader 4)))
       (check-equal? (map length outputs) '(2 2)))
     '(predict predict)))

  (test-case "a predict step has nothing to log to"
    (check-refused (define-trainer) "log!: predict-step cannot log"
                   (Predicting) (define-predict-step (x) (log! 'x 1.0) x)))

  (define-callback (watching name note!)
    #:kind monitor
    (define-hook (on-train-epoch-end) (note! name)))

  (define-callback (plain name note!)
    (define-hook (on-train-epoch-end) (note! name)))

  (define-callback (saving name note!)
    #:kind checkpoint
    (define-hook (on-train-epoch-end) (note! name)))

  (define-trainer (Ending note!)
    (define-field net (Linear 2 1))
    (define-hook (on-train-epoch-end) (note! 'trainer))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "a callback's kind places it in on-train-epoch-end"
    (check-equal?
     (events-of note!
       (fit (Ending note!) (toy-loader 4) #:max-epochs 1 #:logger #f
            #:callbacks (list (saving 'checkpoint note!)
                              (watching 'monitor note!)
                              (plain 'plain note!))))
     '(plain trainer monitor checkpoint)))

  (define-callback (offering last best note!)
    #:kind checkpoint
    (define-hook (on-load-checkpoint checkpoint) (note! (hash-ref checkpoint "global_step")))
    (define-last-checkpoints (list last))
    (define-best-checkpoint best))

  (test-case "'last and 'best resolve through the offers a checkpoint callback defines"
    (with-temporary-directory (dir #:template "offers-~a")
      (define (saved-after epochs)
        (define path (build-path dir (format "~a.ckpt" epochs)))
        (save-checkpoint! (fit (Ending void) (toy-loader 4) #:max-epochs epochs #:logger #f) path)
        path)
      (define last (saved-after 3))
      (define best (saved-after 1))
      (define (steps-loaded alias)
        (events-of note!
          (fit (Ending void) (toy-loader 4) #:max-epochs 3 #:logger #f #:ckpt-path alias
               #:callbacks (list (offering last best note!)))))
      (check-equal? (steps-loaded 'last) '(6))
      (check-equal? (steps-loaded 'best) '(2))))

  (define-trainer (Manual steps-per-batch)
    #:automatic-optimization? #f
    (define-field net (Linear 2 1))
    (define-field optimizer #f)
    (define-optimizers
      (set! optimizer (sgd (parameters net) #:lr 0.1))
      optimizer)
    (define-training-step (x y)
      (for ([_ (in-range steps-per-batch)])
        (manual-zero-grads! run optimizer)
        (manual-backward! run (mse-loss (net x) y))
        (manual-step! run optimizer))
      #f))

  (test-case "#:automatic-optimization? #f leaves every step to the training step"
    (define (steps-taken trainer)
      (run-global-step (fit trainer (toy-loader 4) #:max-epochs 2 #:logger #f)))
    (define idle (Manual 0))
    (define start (layer-bytes idle))
    (check-equal? (steps-taken idle) 0)
    (check-equal? (layer-bytes idle) start)
    (define stepping (Manual 3))
    (define before (layer-bytes stepping))
    (check-equal? (steps-taken stepping) 12)
    (check-not-equal? (layer-bytes stepping) before)))
