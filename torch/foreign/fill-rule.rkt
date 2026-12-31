#lang racket/base

(require (only-in racket/fixnum
                  fl->fx fx<= most-negative-fixnum most-positive-fixnum)
         (only-in racket/flonum fl->exact-integer fl< fl<= fltruncate)
         (only-in racket/match match)
         (only-in racket/math infinite? nan?)
         (only-in "ops.rkt" float-dtype-max)
         (only-in "raw/tensor.rkt" dtype-bytes integer-dtype?))

(provide assignment-verdict
         boolean->number
         fill-verdict
         integer-bounds
         integer-range-text
         integer-store
         stored-number)

(define (integer-bounds dtype)
  (define patterns (expt 2 (* 8 (hash-ref dtype-bytes dtype))))
  (define lowest (if (eq? dtype 'uint8) 0 (- (/ patterns 2))))
  (values lowest (+ lowest patterns)))

(define (integer-range-text dtype #:wraps? [wraps? #t])
  (define-values (lowest past)
    (if (eq? dtype 'int64) (values "-2^63" "2^63") (integer-bounds dtype)))
  (define range (format "from ~a up to, but not including, ~a" lowest past))
  (match dtype
    ['uint8 #:when wraps? (string-append range ", or an exact integer from -255 to -1")]
    [_ range]))

(define (integer-store dtype)
  (define-values (lowest past) (integer-bounds dtype))
  (define least (max lowest (most-negative-fixnum)))
  (define greatest (min (sub1 past) (most-positive-fixnum)))
  (define float-least (real->double-flonum least))
  (define float-beyond (real->double-flonum (add1 greatest)))
  (define float-lowest (real->double-flonum lowest))
  (define float-past (real->double-flonum past))
  (define (stored v)
    (cond
      [(and (fixnum? v) (fx<= least v greatest)) v]
      [(and (flonum? v) (fl<= float-least v) (fl< v float-beyond)) (fl->fx v)]
      [(flonum? v)
       (and (fl<= float-lowest v) (fl< v float-past) (fl->exact-integer (fltruncate v)))]
      [(not (exact-integer? v)) (stored (real->double-flonum v))]
      [(and (<= lowest v) (< v past)) v]
      [(and (eq? dtype 'uint8) (< -256 v 0)) (+ v 256)]
      [else #f]))
  stored)

(define (boolean->number v)
  (match v
    [#t 1]
    [#f 0]
    [_ v]))

(define (stored-number v dtype)
  (define value (boolean->number v))
  (match dtype
    [(? integer-dtype?) ((integer-store dtype) value)]
    ['bool (if (zero? (real->double-flonum value)) 0 1)]
    [_ (real->double-flonum value)]))

(define (fill-verdict v dtype #:wraps? [wraps? #t])
  (define value (boolean->number v))
  (define limit (hash-ref float-dtype-max dtype #f))
  (match dtype
    [_ #:when limit
       (or (<= (- limit) value limit)
           (nan? value)
           (infinite? value)
           (format "a ~a fill value must be NaN, infinite or within ±~a"
                   dtype limit))]
    [(? integer-dtype?) #:when (stored-number value dtype) #t]
    [(? integer-dtype?)
     (format "~a ~a fill value must be ~a; a fraction is truncated"
             (if (eq? dtype 'uint8) "a" "an")
             dtype
             (integer-range-text dtype #:wraps? wraps?))]
    ['bool #t]
    [_ (error 'fill-verdict "no fill range for dtype ~e" dtype)]))

;; PyTorch's t[...] = v rounds a number to a half dtype, past its largest value
;; to an infinity; full, fill_ and scatter refuse one, as every other dtype does.
(define (assignment-verdict v dtype)
  (match dtype
    [(or 'float16 'bfloat16) #t]
    [_ (fill-verdict v dtype)]))
