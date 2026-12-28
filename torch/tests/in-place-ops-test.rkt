#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" arity-error-of? refused-by?)
           (only-in "private/diagnostic.rkt" diagnostic)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" contents integers)
           (only-in "private/within.rkt" bounded-test))

  (define (receiver)
    (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))

  (define other (tensor '((0.5 -1.0 2.0) (4.0 0.25 -3.0))))
  (define columns (tensor '(2 0)))
  (define pair (tensor '((9.0 8.0) (7.0 6.0))))
  (define places (tensor '((2 0) (1 1))))
  (define mask (gt other 0))

  (define rows
    (list (list 'add! add! other)
          (list 'sub! sub! other)
          (list 'mul! mul! other)
          (list 'sin! sin!)
          (list 'fill! fill! 7)
          (list 'zero! zero!)
          (list 'copy! copy! other)
          (list 'addcmul! addcmul! other other)
          (list 'addcdiv! addcdiv! other other)
          (list 'lerp! lerp! other (full 0.25 2 3))
          (list 'index-copy! index-copy! 1 columns pair)
          (list 'index-add! index-add! 1 columns pair)
          (list 'index-fill! index-fill! 1 columns -1)
          (list 'scatter! scatter! 1 places pair)
          (list 'scatter-add! scatter-add! 1 places pair)
          (list 'masked-fill! masked-fill! mask 0)
          (list 'masked-scatter! masked-scatter! mask other)
          (list 'uniform! uniform! 2.0 3.0)
          (list 'normal! normal! 1.0 2.0)))

  (define (returning f . arguments)
    (keyword-apply f '(#:return-self?) '(#t) arguments))

  (test-case "I10: nothing by default, the receiver itself when asked, the same contents"
    (for ([row (in-list rows)])
      (match-define (list* name f arguments) row)
      (define a (receiver))
      (define b (receiver))
      (manual-seed! 67)
      (check-pred void? (apply f a arguments) (symbol->string name))
      (manual-seed! 67)
      (check-eq? (apply returning f b arguments) b (symbol->string name))
      (check-equal? (contents a) (contents b) (symbol->string name))
      (check-not-equal? (contents a) (contents (receiver)) (symbol->string name))
      (check-pred void? (keyword-apply f '(#:return-self?) '(#f) (receiver) arguments))))

  (test-case "I10: a chain writes one tensor"
    (define t (receiver))
    (define chained
      (~> t
          (add! 1 #:return-self? #t)
          (mul! 2 #:return-self? #t)
          (sub! other #:alpha 2 #:return-self? #t)))
    (check-eq? chained t)
    (check-equal? (contents t) (contents (- (* (+ (receiver) 1) 2) (* other 2)))))

  (define (check-writes f expected t . arguments)
    (define kept (to expected (dtype t)))
    (define result (apply returning f t arguments))
    (check-equal? (contents result) (contents kept)))

  (test-case "I11: an op in place leaves what the op gives, at the receiver's dtype and shape"
    (for* ([make (in-list (list receiver
                               (lambda () (to (receiver) 'float64))
                               (lambda () (to (receiver) 'float16))))]
          [by (in-list (list other (to other 'float64) (tensor '((3) (-2)))
                             (tensor '(#t #f #t)) (tensor 2)))])
      (check-writes add! (+ (make) by) (make) by)
      (check-writes mul! (* (make) by) (make) by)
      (check-writes sub! (- (make) (to by 'float32)) (make) (to by 'float32)))
    (for ([by (in-list '(3 -2.5 1/2))])
      (check-writes add! (+ (receiver) by) (receiver) by)
      (check-writes mul! (* (receiver) by) (receiver) by))
    (check-writes sin! (sin (receiver)) (receiver)))

  (test-case "I11: integers and booleans keep their dtype"
    (for ([d (in-list '(int64 int8 uint8))])
      (define (make) (to (integers 2 3) d))
      (for ([by (in-list (list 3 (tensor 2) (tensor '(1 2 3) #:dtype 'uint8)))])
        (check-writes add! (+ (make) by) (make) by)
        (check-writes mul! (* (make) by) (make) by)))
    (define flags (tensor '(#t #t #f #f)))
    (define others (tensor '(#t #f #t #f)))
    (check-writes mul! (logical-and flags others) (to flags 'uint8) others)
    (check-equal? (contents (mul! (tensor '(#t #t #f #f)) others #:return-self? #t))
                  (contents (logical-and flags others)))
    (check-equal? (contents (add! (tensor '(#t #t #f #f)) others #:return-self? #t))
                  (contents (logical-or flags others))))

  (test-case "I11: #:alpha and #:value scale before the write"
    (define scaled (* other 3))
    (for ([f (in-list (list add! sub!))] [op (in-list (list + -))])
      (define t (receiver))
      (f t other #:alpha 3)
      (check-equal? (contents t) (contents (op (receiver) scaled))))
    (define t (receiver))
    (addcmul! t other other #:value 2)
    (check-equal? (contents t) (contents (+ (receiver) (* 2 (* other other)))))
    (define u (receiver))
    (addcdiv! u other other #:value -1)
    (check-equal? (contents u) (contents (- (receiver) 1))))

  (define dtypes
    '(bool uint8 int8 int16 int32 int64 float16 bfloat16 float32 float64))
  (define fills
    (list 0 1 -1 0.5 -0.5 1.5 -0.0 127 128 255 256 -255 -256 70000 1e39 (expt 2 63)
          (- (expt 2 63)) 7/2 +inf.0 +nan.0))

  (define (stored-or-refused make)
    (with-handlers ([exn:fail:contract? (lambda (_e) 'refused)])
      (contents (make))))

  (test-case "I12: fill! leaves what full-like gives, and refuses what it refuses"
    (for* ([d (in-list dtypes)] [v (in-list fills)])
      (define t (zeros 2 #:dtype d))
      (check-equal? (stored-or-refused (lambda () (fill! t v #:return-self? #t)))
                    (stored-or-refused (lambda () (full-like (zeros 2 #:dtype d) v)))
                    (format "~a into ~a" v d)))
    (define t (receiver))
    (fill! t (tensor 7))
    (check-equal? (contents t) (contents (full 7.0 2 3))))

  (define refused (curry refused-by? "in-place-ops-test"))

  (define refusals
    (let ([i (tensor '(1 2))] [x (tensor '(1.0 2.0))] [flags (tensor '(#t #f))])
      `((add! ,(lambda () (add! i 1.5)) ,(lambda () (add! i x)) ,(lambda () (add! i 1/2))
              ,(lambda () (add! i i #:alpha 2.0)) ,(lambda () (add! flags 1))
              ,(lambda () (add! flags i)) ,(lambda () (add! x x #:return-self? 1))
              ,(lambda () (add! 1 x)))
        (mul! ,(lambda () (mul! i 2.0)) ,(lambda () (mul! i x)) ,(lambda () (mul! flags 2)))
        (sin! ,(lambda () (sin! i)) ,(lambda () (sin! flags)))
        (fill! ,(lambda () (fill! i +nan.0)) ,(lambda () (fill! x (tensor '(1.0))))
               ,(lambda () (fill! (zeros 1 #:dtype 'float16) 70000))))))

  (test-case "I13: what the receiver cannot hold is refused, blaming the caller"
    (for ([row (in-list refusals)])
      (match-define (cons name calls) row)
      (for ([(call position) (in-indexed calls)])
        (check-exn (refused (symbol->string name)) call (format "~a, case ~a" name position)))))

  (test-case "I13: a scale is a keyword, no longer a last argument"
    (check-exn (arity-error-of? "sub!") (lambda () (apply sub! (list (receiver) other 2))))
    (check-exn (arity-error-of? "addcmul!")
               (lambda () (apply addcmul! (list (receiver) other other 2))))
    (check-exn (arity-error-of? "addcdiv!")
               (lambda () (apply addcdiv! (list (receiver) other other 2)))))

  (define changes
    (list (lambda (t) (add! t t))
          (lambda (t) (add! t 1 #:alpha 2))
          (lambda (t) (mul! t t))
          (lambda (t) (mul! t 0.5))
          (lambda (t) (sin! t))
          (lambda (t) (fill! t 1))
          (lambda (t) (fill! t (tensor 1.0)))))

  (for ([(change! position) (in-indexed changes)])
    (bounded-test (format "I16: a thousand calls leave nothing, case ~a" position)
      (define t (ones 4 4))
      (check-nothing-stays 1000 65536 (lambda () (change! t)))))

  (bounded-test "I16: a chain in place makes no tensor"
    (define t (ones 4 4))
    (define entries (diagnostic 'ledger-entries))
    (for ([_ (in-range 100)])
      (~> t
          (fill! 1 #:return-self? #t)
          (add! 1 #:return-self? #t)
          (mul! t #:return-self? #t)
          (sin! #:return-self? #t)
          (zero! #:return-self? #t)))
    (check-equal? (diagnostic 'ledger-entries) entries)
    (check-equal? (contents t) (contents (zeros 4 4)))))
