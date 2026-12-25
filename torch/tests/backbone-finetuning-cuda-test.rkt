#lang racket/base

(module+ test
  (require rackunit
           (only-in "../main.rkt" cuda-device device)
           (only-in "../nn.rkt" parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt" fitted saving seeded)
           (only-in "private/finetuning-world.rkt" Finetuned outcome trainable-names)
           (only-in "private/switches.rkt" bounded-switches-test))

  (define (cuda-fit callbacks #:seed [seed 0] #:ckpt-path [path #f])
    (fitted (seeded Finetuned #:seed seed)
            (cons (backbone-finetuning #:unfreeze-backbone-at-epoch 1) callbacks)
            #:device (cuda-device 0) #:seed seed #:ckpt-path path))

  (bounded-switches-test "on CUDA: frozen after the move, trained from its epoch, resumed exactly"
    #:seconds 540 #:on-cuda
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define (file name) (build-path dir name))
      (define trainable '())
      (define (note r) (set! trainable (cons (trainable-names (run-trainer r)) trainable)))
      (define r
        (cuda-fit (list (saving '#:on-train-epoch-end (file "before.ckpt") #:at 0)
                        (saving '#:on-train-batch-end (file "inside.ckpt") #:at 1 #:batch 3)
                        (saving '#:on-train-epoch-end (file "after.ckpt") #:at 1)
                        (lambda-callback #:on-train-epoch-end note))))
      (define straight (outcome r))
      (check-equal? (device (car (parameters (run-trainer r)))) (cuda-device 0))
      (check-equal? (map length trainable) '(8 8 4))
      (for ([name (in-list '("before.ckpt" "inside.ckpt" "after.ckpt"))])
        (check-equal? (outcome (cuda-fit '() #:seed 777 #:ckpt-path (file name))) straight
                      name)))))
