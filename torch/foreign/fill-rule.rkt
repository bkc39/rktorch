#lang racket/base

(require (only-in racket/match match)
         (only-in racket/math infinite? nan?)
         (only-in "ops.rkt" float-dtype-max)
         (only-in "raw/tensor.rkt" dtype-bytes integer-dtype?))

(provide fill-verdict
         integer-range-text
         stored-integer
         stored-number)

(define (integer-range dtype)
  (define patterns (expt 2 (* 8 (hash-ref dtype-bytes dtype))))
  (define lowest (if (eq? dtype 'uint8) 0 (- (/ patterns 2))))
  (values lowest (+ lowest patterns -1)))

(define (integer-range-text dtype)
  (match dtype
    ['int64 "-2^63 to 2^63 - 1"]
    [_
     (define-values (lowest highest) (integer-range dtype))
     (format "~a to ~a" lowest highest)]))

(define (stored-integer value dtype)
  (define-values (lowest highest) (integer-range dtype))
  (define v (if (exact-integer? value) value (real->double-flonum value)))
  (cond
    [(not (rational? v)) #f]
    [(and (<= lowest v) (< v (add1 highest))) (inexact->exact (truncate v))]
    [(and (eq? dtype 'uint8) (exact-integer? v) (< -256 v 0)) (+ v 256)]
    [else #f]))

(define (stored-number value dtype)
  (match dtype
    [(? integer-dtype?) (stored-integer value dtype)]
    ['bool (if (zero? (real->double-flonum value)) 0 1)]
    [_ (real->double-flonum value)]))

(define (fill-verdict value dtype)
  (define limit (hash-ref float-dtype-max dtype #f))
  (match dtype
    [_ #:when limit
       (or (<= (- limit) value limit)
           (nan? value)
           (infinite? value)
           (format "a ~a fill value must be NaN, infinite or within ±~a"
                   dtype limit))]
    [(? integer-dtype?)
     (or (and (stored-integer value dtype) #t)
         (format "~a ~a fill value must be from ~a, a fraction truncated~a"
                 (if (eq? dtype 'uint8) "a" "an")
                 dtype
                 (integer-range-text dtype)
                 (if (eq? dtype 'uint8) ", or an exact integer from -255 to -1" "")))]
    ['bool #t]
    [_ (error 'fill-verdict "no fill range for dtype ~e" dtype)]))
