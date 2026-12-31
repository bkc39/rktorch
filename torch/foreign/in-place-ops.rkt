#lang racket/base

(require (only-in racket/contract/base ->i)
         (prefix-in g: (only-in "../generated.rkt"
                                add-scalar! add-tensor!
                                fill-scalar! fill-tensor!
                                mul-scalar! mul-tensor!
                                sin!
                                unsqueeze!))
         (only-in "../private/contract.rkt" supplied-or)
         (only-in "contracts.rkt"
                  fill-operand/c fill-operand-verdict float-verdict index/c receiver-verdict
                  scalar/c tensor-or-scalar/c)
         (only-in "define-in-place.rkt" define/in-place)
         (only-in "fill-rule.rkt" stored-number)
         (only-in "from-data.rkt" tensor)
         (only-in "math-contracts.rkt" new-dim-verdict)
         (only-in "ops.rkt" tensor-dtype)
         (only-in "structs.rkt" tensor?))

(define/in-place (add! t other #:alpha [alpha 1])
  (->i ([t tensor?] [other tensor-or-scalar/c])
       (#:alpha [alpha scalar/c])
       #:pre/desc (t other alpha) (receiver-verdict t other (supplied-or alpha 1)))
  (if (tensor? other)
      (g:add-tensor! t other alpha)
      (g:add-scalar! t other alpha)))

(define/in-place (mul! t other)
  (->i ([t tensor?] [other tensor-or-scalar/c])
       ()
       #:pre/desc (t other) (receiver-verdict t other 1))
  (cond
    [(tensor? other) (g:mul-tensor! t other)]
    [(memq (tensor-dtype t) '(float16 bfloat16))
     (g:mul-tensor! t (tensor other #:device 'cpu))]
    [else (g:mul-scalar! t other)]))

(define/in-place (sin! t)
  (->i ([t tensor?]) () #:pre/desc (t) (float-verdict t #f))
  (g:sin! t))

(define/in-place (fill! t value)
  (->i ([t tensor?] [value fill-operand/c])
       ()
       #:pre/desc (t value) (fill-operand-verdict t value))
  (if (tensor? value)
      (g:fill-tensor! t value)
      (g:fill-scalar! t (stored-number value (tensor-dtype t)))))

(define/in-place (unsqueeze! t dim)
  (->i ([t tensor?] [dim index/c]) () #:pre/desc (t dim) (new-dim-verdict t dim))
  (g:unsqueeze! t dim))
