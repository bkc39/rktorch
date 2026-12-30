#lang racket/base

(require (only-in racket/contract/base ->)
         (only-in "../foreign.rkt" embedding)
         (only-in "init.rkt" normal-init)
         (only-in "layer.rkt" define-layer)
         (only-in "parameter.rkt" Parameter)
         (only-in "private/body-forms.rkt" define-field define-forward))

(define-layer (Embedding num-embeddings embedding-dim) ;; noqa
  #:contract (-> exact-positive-integer? exact-positive-integer? embedding?)
  (define-field weight (Parameter (normal-init (list num-embeddings embedding-dim))))
  (define-forward (indices) (embedding indices weight)))
