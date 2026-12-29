#lang racket/base

(require (only-in racket/match match match-define)
         (only-in racket/promise delay force)
         (only-in "layer-containers.rkt" Children% Parameters%)
         (only-in "layer-core.rkt" layer-named-children layer-own-tensors layer?)
         (only-in "layer-fields.rkt" registered?))

(provide check-captured!
         check-closures!)

(define (registered-under fields)
  (define found (make-hasheq))
  (define (visit-entries! entries)
    (for ([entry (in-list entries)])
      (visit! (cdr entry))))
  (define (visit! v)
    (match v
      [(or (Children% entries) (Parameters% entries)) (visit-entries! entries)]
      [(? layer?)
       (unless (hash-ref found v #f)
         (hash-set! found v #t)
         (visit-entries! (layer-named-children v))
         (for-each visit! (layer-own-tensors v)))]
      [(? registered?) (hash-set! found v #t)]
      [_ (void)]))
  (for-each visit! fields)
  found)

(define (hidden-from fields)
  (define tree (delay (registered-under fields)))
  (define (hidden? v)
    (match v
      [(or (Children% entries) (Parameters% entries)) (ormap hidden? (map cdr entries))]
      [_ (and (registered? v)
              (not (memq v fields))
              (not (hash-ref (force tree) v #f)))]))
  hidden?)

(define (raise-hidden who user variable)
  (raise-arguments-error
   who
   (format (string-append "a constructor variable that ~a uses holds a layer, parameter or"
                          " buffer; declare it with define-field")
           user)
   "variable" variable))

(define (raise-closed who problem procedure field)
  (raise-arguments-error
   who
   (format (string-append "a procedure made in the constructor ~a;"
                          " write it as (define (~a arg ...) ...), or, if only the choice of"
                          " procedure depends on the field, compute that part in its own"
                          " definition first")
           problem procedure)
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
  (define (check-closure! procedure node seen)
    (match-define (list _ _ uses assigned) (vector-ref graph node))
    (unless (null? assigned)
      (raise-closed who "assigns a field" procedure (car assigned)))
    (for/fold ([seen (cons node seen)]) ([used (in-list uses)] #:unless (memv used seen))
      (match-define (list name assigned-later? _ _) (vector-ref graph used))
      (define v (vector-ref values used))
      (cond
        [(hidden? v) (raise-hidden who procedure name)]
        [(registered? v) (raise-closed who "uses a registered field" procedure name)]
        [assigned-later?
         (raise-closed who "reads a field that is assigned later" procedure name)]
        [(closure? v) (check-closure! procedure used seen)]
        [else seen])))
  (for ([node (in-list starts)] #:when (closure? (vector-ref values node)))
    (match-define (list name _ _ _) (vector-ref graph node))
    (check-closure! name node '())))
