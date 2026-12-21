#lang racket/base

(module+ test
  (require (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" Small)
           (only-in "private/trainer-kit.rkt" toy-loader))

  (define (quiet-fit tr #:callbacks [callbacks '()] #:max-epochs [epochs 1])
    (parameterize ([current-error-port (open-output-nowhere)])
      (fit tr (toy-loader 4) #:max-epochs epochs #:logger #f #:callbacks callbacks)))

  (test-case "L9: save-checkpoint!'s refusal names the callback by its define-callback name"
    (define-callback note ()
      (define-hook (state-dict) (hash "f" void)))
    (with-temporary-directory (dir #:template "note-~a")
      (check-exn #rx"callback: 'note\n"
                 (lambda ()
                   (quiet-fit (Small)
                              #:callbacks (list (note) (model-checkpoint #:dirpath dir)))))))

  (define-trainer Owning (net make)
    (define-init (m) (set! net (Linear 2 1)) (set! make m))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (make)))

  (test-case "L10: two definitions that share a name are two callbacks to define-callbacks"
    (define runs (box 0))
    (define own
      (let ()
        (define-callback saver ()
          (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
        saver))
    (define passed
      (let ()
        (define-callback saver ()
          (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
        saver))
    (quiet-fit (Owning own) #:callbacks (list (passed)))
    (check-equal? (unbox runs) 2))

  (test-case "L10: the trainer's instance replaces a passed one of the same definition"
    (define runs (box 0))
    (define-callback saver ()
      (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
    (quiet-fit (Owning saver) #:callbacks (list (saver)))
    (check-equal? (unbox runs) 1)))
