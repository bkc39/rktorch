#lang racket/base

(module+ test
  (require rackunit
           (only-in "../foreign.rkt" mps-available?)
           (only-in "private/wedge.rkt" status-and-stderr-of))

  (define first-uses-on-two-threads-program
    '(begin
       (module run racket/base
         (require (only-in torch + abs mps-device stack tensor to))
         (define acc (mps-device))
         (define first-uses
           (list stack
                 (lambda (xs) (abs (car xs)))
                 (lambda (xs) (+ (car xs) (cadr xs)))))
         (for* ([dtype (in-list '(int64 float32 uint8 float16 bfloat16))]
                [first-use (in-list first-uses)])
           (define xs
             (for/list ([i (in-range 4)])
               (to (tensor (list i) #:dtype dtype) acc)))
           (define go (box #f))
           (define racers
             (for/list ([_ (in-range 2)])
               (thread #:pool 'own
                       (lambda ()
                         (let spin () (unless (unbox go) (spin)))
                         (void (first-use xs))))))
           (sleep 0.02)
           (set-box! go #t)
           (for-each thread-wait racers))
         (for ([i (in-range 20000)])
           (tensor (list i)))
         (eprintf "every first use ran\n"))
       (require 'run)))

  (define runs 8)

  (test-case "two threads' first use of an MPS kernel at the same moment leaves the heap intact"
    (cond
      [(mps-available?)
       (for ([run (in-range runs)])
         (define-values (status stderr)
           (status-and-stderr-of first-uses-on-two-threads-program #:within 120))
         (check-equal? (list status stderr) (list 0 "every first use ran\n")
                       (format "run ~a of ~a" (add1 run) runs)))]
      [else (displayln "skipped: no MPS on this host")])))
