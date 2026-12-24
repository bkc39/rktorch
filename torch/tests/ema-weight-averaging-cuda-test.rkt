#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" cuda-device device)
           (only-in "../nn.rkt" parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt"
                    Averaged fitted outcome saving seeded val weights-of)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/trainer-kit.rkt" failing-at))

  (define (cuda-fit callbacks #:seed [seed 0] #:ckpt-path [path #f])
    (fitted (seeded Averaged #:seed seed) (cons (ema-weight-averaging #:decay 0.5) callbacks)
            #:device (cuda-device 0) #:seed seed #:ckpt-path path))

  (define ((resumes-exactly? straight) path)
    (check-equal? (outcome (cuda-fit '() #:seed 777 #:ckpt-path path)) straight))

  (bounded-switches-test "the average on CUDA: on the device, scored in validation, resumed exactly"
    #:seconds 540 #:on-cuda
    (with-temporary-directory (dir #:template "averaged-~a")
      (define (file name) (build-path dir name))
      (define scores '())
      (define (note r) (set! scores (cons (run-metric r 'val-loss) scores)))
      (define r
        (cuda-fit (list (saving '#:on-train-epoch-end (file "epoch.ckpt"))
                        (saving '#:on-train-batch-end (file "batch.ckpt") #:batch 3)
                        (saving '#:on-validation-end (file "validation.ckpt"))
                        (lambda-callback #:on-validation-end note))))
      (define straight (outcome r))
      (define tr (run-trainer r))
      (check-equal? (device (car (parameters tr))) (cuda-device 0))
      (check-not-equal? (hash-ref straight "state_dict") (hash-ref straight "current_model_state"))
      (check-equal? (~> tr (validate (val) #:logger #f #:device (cuda-device 0))
                        (run-metric 'val-loss))
                    (car scores))
      (for ([name (in-list '("epoch.ckpt" "batch.ckpt" "validation.ckpt"))])
        ((resumes-exactly? straight) (file name)))))

  (bounded-switches-test "a failure in validation on CUDA puts the training weights back"
    #:seconds 540 #:on-cuda
    (define raw #f)
    (define tr (seeded Averaged))
    (define (note r . _) (set! raw (~> r run-trainer weights-of)))
    (check-exn #rx"planned failure"
               (lambda ()
                 (fitted tr (list (ema-weight-averaging #:decay 0.5)
                                  (lambda-callback #:on-train-batch-end note)
                                  (failing-at 1 0 #:hook '#:on-validation-batch-end))
                         #:device (cuda-device 0))))
    (check-equal? (weights-of tr) raw)))
