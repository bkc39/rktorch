#lang racket/base

(module+ test
  (require (only-in racket/future processor-count)
           rackunit
           (only-in threading ~>)
           (only-in "../foreign/raw/fault.rkt" native-fault-policy)
           (only-in "../main.rkt" num-threads set-num-threads!)
           (only-in "private/blame.rkt" arity-error-of? blames-caller?)
           (only-in "private/fault-latch.rkt" with-native-fault-noted)
           (only-in "private/intra-op.rkt" intra-op-child native-counts with-num-threads))

  (test-case "N1: num-threads reads back what set-num-threads! set"
    (for ([k (in-range 1 5)])
      (with-num-threads k
        (check-equal? (num-threads) k))))

  (test-case "N2: a count that is not a positive int blames the caller and sets nothing"
    (define before (num-threads))
    (for ([v (in-list `(0 -1 1.5 ,(expt 2 31) four))])
      (check-exn (blames-caller? "num-threads-test.rkt")
                 (lambda () (set-num-threads! v))
                 (format "~s" v))
      (check-equal? (num-threads) before (format "after ~s" v)))
    (check-exn (arity-error-of? "num-threads") (lambda () (num-threads 1))))

  (test-case "N3: a fresh thread starts at OMP_NUM_THREADS, then at main's last setting"
    (define-values (status counts stderr)
      (intra-op-child
       '(begin
          (require (only-in torch num-threads set-num-threads!)
                   (only-in torch/tests/private/intra-op on-own-thread))
          (define fresh (on-own-thread num-threads))
          (set-num-threads! 3)
          (write (list fresh (num-threads) (on-own-thread num-threads))))))
    (check-equal? status 0 stderr)
    (check-equal? counts '(2 3 3)))

  (test-case "N4: both cross the fault latch"
    (when (eq? native-fault-policy 'raise)
      (with-native-fault-noted "testing the thread count's latch"
        (check-exn #rx"^rktorch: native code faulted earlier" num-threads)
        (check-exn #rx"^rktorch: native code faulted earlier"
                   (lambda () (set-num-threads! 1))))))

  (define (fresh-count #:omp omp #:mkl [mkl #f])
    (define-values (status count stderr)
      (intra-op-child '(begin
                         (require (only-in torch num-threads)
                                  (only-in torch/tests/private/intra-op on-own-thread))
                         (write (on-own-thread num-threads)))
                      #:omp omp
                      #:mkl mkl))
    (check-equal? status 0 stderr)
    count)

  (cond
    [native-counts
     (test-case "N5: MKL caps either variable at the host's physical cores"
       (define above (fresh-count #:omp #"4096"))
       (check-true (<= 1 above (processor-count)) (format "OMP_NUM_THREADS=4096 reads ~s" above))
       (check-equal? (fresh-count #:omp #f #:mkl #"4096") above "MKL_NUM_THREADS=4096")
       (check-equal? (fresh-count #:omp (~> (processor-count) number->string string->bytes/utf-8))
                     above
                     "OMP_NUM_THREADS at the logical count"))]
    [else (displayln "[num-threads-test] skipped N5: libtorch has no MKL here")]))
