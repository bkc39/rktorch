#lang racket/base

(require (only-in racket/contract/base -> listof)
         (only-in "layer.rkt" children-by-index define-layer step/c)
         (only-in "private/body-forms.rkt" define-field define-forward))

(define-layer (LayerList layers) ;; noqa
  #:contract (-> (listof step/c) layer-list?)
  (define-field items (children-by-index layers))
  (define-forward (_x)
    (raise-arguments-error 'LayerList "not applicable; iterate with in-layers")))
