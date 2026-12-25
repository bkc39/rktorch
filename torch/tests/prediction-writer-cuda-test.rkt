#lang racket/base

(module+ test
  (require (only-in racket/sequence sequence->list)
           rackunit
           (only-in "../main.rkt" * cpu-device cuda-device device ones to-device view)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/prediction-world.rkt" Answering dtypes inputs shaped-outputs)
           (only-in "private/switches.rkt" bounded-switches-test))

  (bounded-switches-test "P1 on CUDA: outputs on the device are written, and read back on the CPU"
    #:seconds 240 #:on-cuda
    (for ([size (list 1 200)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (define gpu (cuda-device 0))
        (define (answer net i x)
          (define-values (dt) (list-ref dtypes i))
          (define turned (to-device (cdr (list-ref (shaped-outputs i dt) 5)) gpu))
          (check-exn #rx"view size is not compatible" (lambda () (view turned 12)))
          (hasheq 'net (net x)
                  'turned turned
                  'empty (to-device (cdr (list-ref (shaped-outputs i dt) 2)) gpu)
                  'host (ones 2)))
        (define kept
          (predict (Answering answer) (inputs (length dtypes)) #:device gpu
                   #:callbacks (list (prediction-writer dir #:max-shard-size size))))
        (check-equal? (device (hash-ref (car kept) 'net)) gpu)
        (define read (sequence->list (in-predictions dir)))
        (check-equal? (comparable read) (comparable kept))
        (for* ([p (in-list read)] [t (in-hash-values p)])
          (check-equal? (device t) (cpu-device)))))))
