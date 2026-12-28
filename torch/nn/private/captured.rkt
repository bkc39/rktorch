#lang racket/base

(require (only-in racket/list append-map)
         (only-in racket/match match)
         (only-in "layer-containers.rkt" Children% Parameters%)
         (only-in "layer-core.rkt" layer?)
         (only-in "layer-fields.rkt" registered?))

(provide check-captured!
         check-closures!)

(define (entries-of v)
  (match v
    [(or (Children% entries) (Parameters% entries)) (map cdr entries)]
    [_ '()]))

(define ((hidden-from fields) v)
  (and (registered? v)
       (not (memq v fields))
       (not (memq v (append-map entries-of fields)))))

(define (raise-hidden who user variable)
  (raise-arguments-error
   who
   (format (string-append "a constructor variable that ~a uses holds a layer, parameter or"
                          " buffer; declare it with define-field")
           user)
   "variable" variable))

(define (raise-closed who procedure field)
  (raise-arguments-error
   who
   (format (string-append "a procedure made in the constructor uses a registered field;"
                          " write it as (define (~a arg ...) ...)")
           procedure)
   "procedure" procedure
   "field" field))

(define (check-captured! who names users values fields)
  (define hidden? (hidden-from fields))
  (for ([name (in-list names)] [user (in-list users)] [v (in-vector values)])
    (when (hidden? v)
      (raise-hidden who user name))))

(define (closure? v)
  (and (procedure? v) (not (layer? v))))

(define (check-closures! who starts graph values fields)
  (define hidden? (hidden-from fields))
  (define (name-of node) (car (vector-ref graph node)))
  (define (check-uses! procedure node seen)
    (for/fold ([seen (cons node seen)])
              ([used (in-list (cdr (vector-ref graph node)))]
               #:unless (memv used seen))
      (define v (vector-ref values used))
      (cond
        [(hidden? v) (raise-hidden who procedure (name-of used))]
        [(registered? v) (raise-closed who procedure (name-of used))]
        [(closure? v) (check-uses! procedure used seen)]
        [else seen])))
  (for ([node (in-range starts)])
    (when (closure? (vector-ref values node))
      (check-uses! (name-of node) node '()))))
