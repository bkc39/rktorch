#lang racket/base

(require (only-in racket/contract/base ->i)
         (only-in "../foreign.rkt" group-norm ones zeros)
         (only-in "layer.rkt" define-layer)
         (only-in "parameter.rkt" Parameter)
         (only-in "private/body-forms.rkt" define-field* define-forward))

(define-layer (GroupNorm num-groups num-channels #:eps [eps 1e-5]) ;; noqa
  #:contract (->i ([num-groups exact-positive-integer?]
                   [num-channels exact-positive-integer?])
                  (#:eps [eps real?])
                  #:pre/name (num-groups num-channels)
                  "the groups must divide the channels"
                  (zero? (remainder num-channels num-groups))
                  [result group-norm?])
  (define-field* [weight (Parameter (ones num-channels))]
                 [bias (Parameter (zeros num-channels))])
  (define-forward (x)
    (group-norm x num-groups #:weight weight #:bias bias #:eps eps)))
