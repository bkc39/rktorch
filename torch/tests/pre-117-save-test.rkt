#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/match match-define)
           rackunit
           (only-in torch/nn Linear)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/comparable layer-bytes)
           (only-in torch/tests/private/trainer-kit collecting-hparams collecting-logger)
           (only-in torch/train fit load-from-checkpoint read-checkpoint trainer-hparams)
           (only-in "private/pre-117-models.rkt" fit-saved saved-rows saving-at-end)
           (only-in "private/pre-117-trainers.rkt" counting trainers))

  (define (saved-by make path #:epochs epochs #:ckpt-path [from #f])
    (define trainer (make))
    (void (fit-saved trainer (list (counting 2) (saving-at-end path))
                     #:epochs epochs #:ckpt-path from))
    trainer)

  (define unsaved-arguments (hasheq 'object car 'net (Linear 3 1)))

  (define logged
    (hash "Saved" (hasheq 'width 3 'out 1 'gain 2.0 'kind 'other 'notes '(a "b"))
          "Positional" (hasheq 'rate 0.5)))

  (for ([trainer (in-list trainers)])
    (match-define (list name constructor make (list one-epoch two-epochs)) trainer)

    (test-case (format "L3: ~a saves the bytes the form before #117 saved" name)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define path (build-path dir "saved.ckpt"))
        (define trained (saved-by make path #:epochs 1))
        (check-equal? (hash-ref (read-checkpoint one-epoch) "callbacks")
                      (hash "counting/2" (hash "seen" 2 "fired" 1)))
        (check-equal? (file->bytes path) (file->bytes one-epoch))
        (define loaded
          (load-from-checkpoint constructor one-epoch #:init-args unsaved-arguments))
        (check-equal? (layer-bytes loaded) (layer-bytes trained))
        (check-equal? (trainer-hparams loaded) (trainer-hparams trained))
        (saved-by make path #:epochs 2)
        (check-equal? (file->bytes path) (file->bytes two-epochs))))

    (test-case (format "L3: ~a resumes the file to the bytes a straight fit saved" name)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define path (build-path dir "resumed.ckpt"))
        (saved-by make path #:epochs 2 #:ckpt-path one-epoch)
        (check-equal? (file->bytes path) (file->bytes two-epochs))))

    (test-case (format "~a: a logger receives the hyperparameters it did before #117" name)
      (define logger (collecting-logger))
      (void (fit (make) (saved-rows) #:max-epochs 1 #:logger logger))
      (check-equal? (collecting-hparams logger) (list (hash-ref logged name))))))
