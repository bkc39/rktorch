#lang racket/base

(require (only-in racket/contract/base ->* non-empty-listof or/c)
         (only-in "../foreign.rkt" layer-norm ones zeros)
         (only-in "layer.rkt" define-layer)
         (only-in "parameter.rkt" Parameter)
         (only-in "private/body-forms.rkt" define-field* define-forward))

(define-layer (LayerNorm normalized-shape #:eps [eps 1e-5] #:bias? [bias? #t]) ;; noqa
  #:contract (->* [(or/c exact-positive-integer?
                         (non-empty-listof exact-positive-integer?))]
                  [#:eps real? #:bias? boolean?]
                  layer-norm?)
  (define dims
    (if (list? normalized-shape) normalized-shape (list normalized-shape)))
  (define-field* [weight (Parameter (apply ones dims))]
                 [bias (and bias? (Parameter (apply zeros dims)))])
  (define-forward (x)
    (layer-norm x dims #:weight weight #:bias bias #:eps eps)))
