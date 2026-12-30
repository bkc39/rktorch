#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/match match match-define)
           rackunit
           (only-in threading ~>)
           (only-in torch manual-seed!)
           (only-in torch/nn Linear)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/comparable comparable layer-bytes)
           (only-in torch/tests/private/trainer-kit collecting-hparams collecting-logger)
           (only-in torch/train
                    fit load-from-checkpoint read-checkpoint timer trainer-hparams)
           (only-in "private/pre-117-models.rkt" fit-saved saved-rows saving-at-end)
           (prefix-in newer: (only-in "private/pre-117-trainers.rkt" counting trainers))
           (prefix-in older: (submod "private/trainer-twins.rkt" older)))

  (define (made make)
    (manual-seed! 1)
    (make))

  (define (saved-by make callbacks path #:epochs [epochs 1] #:ckpt-path [from #f])
    (define trainer (made make))
    (void (fit-saved trainer (append callbacks (list (saving-at-end path)))
                     #:epochs epochs #:ckpt-path from))
    trainer)

  (define unsaved-arguments (hasheq 'object car 'net (Linear 3 1)))

  (define (loaded constructor path)
    (define trainer (load-from-checkpoint constructor path #:init-args unsaved-arguments))
    (list (layer-bytes trainer) (trainer-hparams trainer)))

  (define (logged make)
    (define logger (collecting-logger))
    (void (fit (made make) (saved-rows) #:max-epochs 1 #:logger logger))
    (collecting-hparams logger))

  (for ([old (in-list older:makers)] [new (in-list newer:trainers)])
    (match-define (list name old-constructor make-old) old)
    (match-define (list _ new-constructor make-new _) new)

    (test-case (format "~a: both forms save the same bytes, and each loads the other's" name)
      (with-temporary-directory (dir #:template "twins-~a")
        (define old-path (build-path dir "old.ckpt"))
        (define new-path (build-path dir "new.ckpt"))
        (define old-trainer (saved-by make-old (list (older:counting 2)) old-path))
        (define new-trainer (saved-by make-new (list (newer:counting 2)) new-path))
        (define trained (list (layer-bytes old-trainer) (trainer-hparams old-trainer)))
        (check-equal? (hash-ref (read-checkpoint old-path) "callbacks")
                      (hash "counting/2" (hash "seen" 2 "fired" 1)))
        (check-equal? (file->bytes new-path) (file->bytes old-path))
        (check-equal? (list (layer-bytes new-trainer) (trainer-hparams new-trainer)) trained)
        (check-equal? (loaded new-constructor old-path) trained)
        (check-equal? (loaded old-constructor new-path) trained)))

    (test-case (format "~a: each form resumes the other's checkpoint to the same bytes" name)
      (with-temporary-directory (dir #:template "twins-~a")
        (define (path file) (build-path dir file))
        (void (saved-by make-old (list (older:counting 2)) (path "old.ckpt"))
              (saved-by make-new (list (newer:counting 2)) (path "new.ckpt"))
              (saved-by make-old (list (older:counting 2)) (path "straight.ckpt") #:epochs 2)
              (saved-by make-new (list (newer:counting 2)) (path "new-from-old.ckpt")
                        #:epochs 2 #:ckpt-path (path "old.ckpt"))
              (saved-by make-old (list (older:counting 2)) (path "old-from-new.ckpt")
                        #:epochs 2 #:ckpt-path (path "new.ckpt")))
        (define straight (file->bytes (path "straight.ckpt")))
        (check-equal? (file->bytes (path "new-from-old.ckpt")) straight)
        (check-equal? (file->bytes (path "old-from-new.ckpt")) straight)))

    (test-case (format "~a: a logger receives the same hyperparameters from both forms" name)
      (check-equal? (logged make-new) (logged make-old))))

  (define (without-elapsed tree)
    (define callbacks (hash-ref tree "callbacks"))
    (check-pred real? (~> callbacks (hash-ref "Timer") (hash-ref "time_elapsed") (hash-ref "train")))
    (comparable (hash-set tree "callbacks" (hash-remove callbacks "Timer"))))

  (test-case "with a timer, the two forms differ at most in the time it saved"
    (with-temporary-directory (dir #:template "twins-~a")
      (define (saved makers name)
        (define path (build-path dir name))
        (match makers
          [(cons (list* _ _ make _) _) (void (saved-by make (list (timer)) path))])
        (without-elapsed (read-checkpoint path)))
      (check-equal? (saved newer:trainers "new.ckpt") (saved older:makers "old.ckpt")))))
