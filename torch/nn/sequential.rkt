#lang racket/base

(require (only-in racket/contract/base ->* list/c listof or/c)
         (only-in racket/match match)
         (only-in "layer.rkt"
                  children-by-index define-layer in-layers step/c)
         (only-in "private/body-forms.rkt" define-field define-forward))

(define-layer (Sequential . ms) ;; noqa
  #:contract (->* [] #:rest (or/c (list/c (listof step/c)) (listof step/c))
                  sequential?)
  (define-field steps (children-by-index (match ms
                                           [(cons (? list? given) _) given]
                                           [_ ms])))
  (define-forward (x)
    (for/fold ([acc x])
              ([m (in-layers steps)])
      (m acc))))
