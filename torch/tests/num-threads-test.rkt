#lang racket/base

(module+ test
  (require rackunit
           (only-in "../foreign/raw/fault.rkt"
                    native-fault-policy note-native-fault! reset-native-fault-latch!)
           (only-in "../main.rkt" num-threads set-num-threads!)
           (only-in "private/blame.rkt" arity-error-of? blames-caller?)
           (only-in "private/intra-op.rkt" intra-op-child))

  (test-case "N1: num-threads reads back what set-num-threads! set"
    (define start (num-threads))
    (dynamic-wind
     void
     (lambda ()
       (for ([k (in-range 1 5)])
         (set-num-threads! k)
         (check-equal? (num-threads) k)))
     (lambda () (set-num-threads! start))))

  (test-case "N2: a count that is not a positive int blames the caller and sets nothing"
    (define before (num-threads))
    (for ([v (in-list (list 0 -1 1.5 (expt 2 31) 'four))])
      (check-exn (blames-caller? "num-threads-test.rkt")
                 (lambda () (set-num-threads! v))
                 (format "~s" v))
      (check-equal? (num-threads) before (format "after ~s" v)))
    (check-exn (arity-error-of? "num-threads") (lambda () (num-threads 1))))

  (test-case "N3: a fresh thread starts at OMP_NUM_THREADS, then at main's last setting"
    (check-equal? (intra-op-child
                   '(begin
                      (require (only-in torch num-threads set-num-threads!)
                               (only-in torch/tests/private/intra-op on-own-thread))
                      (define fresh (on-own-thread num-threads))
                      (set-num-threads! 2)
                      (write (list fresh (num-threads) (on-own-thread num-threads)))))
                  '(3 2 2)))

  (test-case "N4: both cross the fault latch"
    (when (eq? native-fault-policy 'raise)
      (dynamic-wind
       (lambda () (note-native-fault! "testing the thread count's latch"))
       (lambda ()
         (check-exn #rx"^rktorch: native code faulted earlier" num-threads)
         (check-exn #rx"^rktorch: native code faulted earlier"
                    (lambda () (set-num-threads! 1))))
       reset-native-fault-latch!))))
