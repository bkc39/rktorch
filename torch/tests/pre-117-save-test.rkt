#lang racket/base

(module+ test
  (require (only-in racket/match match* match-define)
           rackunit
           (only-in torch/nn Linear)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/comparable comparable layer-bytes)
           (only-in torch/tests/private/trainer-kit collecting-hparams collecting-logger)
           (only-in torch/train fit load-from-checkpoint read-checkpoint trainer-hparams)
           (only-in "private/pre-117-models.rkt" fit-saved saved-rows saving-at-end)
           (only-in "private/pre-117-trainers.rkt" counting trainers))

  (define (saved-by make path #:epochs epochs #:ckpt-path [from #f])
    (define trainer (make))
    (void (fit-saved trainer (list (counting 2) (saving-at-end path))
                     #:epochs epochs #:ckpt-path from))
    trainer)

  (define (contents path) (comparable (read-checkpoint path)))

  (define (over-keys-of frozen now)
    (match* (frozen now)
      [((? hash?) (? hash?))
       (for/hash ([(key value) (in-hash frozen)] #:when (hash-has-key? now key))
         (values key (over-keys-of value (hash-ref now key))))]
      [((cons first rest) (cons first-now rest-now))
       (cons (over-keys-of first first-now) (over-keys-of rest rest-now))]
      [(_ _) now]))

  (define-check (check-holds path frozen-path)
    (define frozen (contents frozen-path))
    (check-equal? (over-keys-of frozen (contents path)) frozen))

  (define unsaved-arguments (hasheq 'object car 'net (Linear 3 1)))

  (define logged
    (hash "Saved" (hasheq 'width 3 'out 1 'gain 2.0 'kind 'other 'notes '(a "b"))
          "Positional" (hasheq 'rate 0.5)))

  (for ([trainer (in-list trainers)])
    (match-define (list name constructor make (list one-epoch two-epochs)) trainer)

    (test-case (format "~a's checkpoints hold what its files from before #117 hold" name)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define path (build-path dir "saved.ckpt"))
        (for ([epochs (in-list '(1 2))] [frozen (in-list (list one-epoch two-epochs))])
          (saved-by make path #:epochs epochs)
          (check-holds path frozen))
        (check-equal? (hash-ref (read-checkpoint one-epoch) "callbacks")
                      (hash "counting/2" (hash "seen" 2 "fired" 1)))))

    (test-case (format "~a loads its file from before #117 as trained: weights, buffers, hparams"
                       name)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define trained (saved-by make (build-path dir "saved.ckpt") #:epochs 1))
        (define loaded
          (load-from-checkpoint constructor one-epoch #:init-args unsaved-arguments))
        (check-equal? (layer-bytes loaded) (layer-bytes trained))
        (check-equal? (trainer-hparams loaded) (trainer-hparams trained))))

    (test-case (format "~a resumed from its first epoch's file ends with its second's contents" name)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define path (build-path dir "resumed.ckpt"))
        (saved-by make path #:epochs 2 #:ckpt-path one-epoch)
        (check-holds path two-epochs)))

    (test-case (format "a logger receives ~a's constructor arguments as hyperparameters" name)
      (define logger (collecting-logger))
      (void (fit (make) (saved-rows) #:max-epochs 1 #:logger logger))
      (check-equal? (collecting-hparams logger) (list (hash-ref logged name))))))
