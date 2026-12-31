#lang racket/base

(require (only-in racket/contract/base -> cons/c listof)
         (only-in "layer.rkt"
                  child-name/c children-by-key define-layer step/c)
         (only-in "private/body-forms.rkt" define-field define-forward))

(define-layer (LayerHash entries) ;; noqa
  #:contract (-> (listof (cons/c child-name/c step/c)) layer-hash?)
  (define-field items (children-by-key entries))
  (define-forward (_x)
    (raise-arguments-error 'LayerHash
                           "not applicable; look up a child with child-ref")))
