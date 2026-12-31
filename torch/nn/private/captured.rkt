#lang racket/base

(require (only-in racket/match match match-define)
         (only-in racket/promise delay force)
         (only-in "hash-keys.rkt" hash-parts)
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

(define (raise-closed who problem procedure function? kind variable)
  (define advice
    (if function?
        "drop (define-field ~a): the later bodies can call the function without it"
        (string-append "write it as (define (~a arg ...) ...), or, if only the choice of"
                       " procedure depends on the " kind ", compute that part in its own"
                       " definition first")))
  (raise-arguments-error
   who
   (format "a procedure made in the constructor ~a; ~a" problem (format advice procedure))
   "procedure" procedure
   kind variable))

(define (check-captured! who names users values fields exempt?)
  (define hidden? (hidden-from fields))
  (for ([name (in-list names)] [user (in-list users)] [v (in-vector values)])
    (when (and (hidden? v) (not (exempt? v)))
      (raise-hidden who user name))))

(define (closure? v)
  (and (procedure? v) (not (layer? v))))

(define (parts-of container)
  (match container
    [(cons a d) (list a d)]
    [(box x) (list x)]
    [(? vector?) (vector->list container)]
    [_ (hash-parts container)]))

(define (mutable-container-in? v)
  (define seen (make-hasheq))
  (let mutable-in? ([v v])
    (match v
      [(? mpair?) #t]
      [(and (or (? box?) (? vector?) (? hash?)) (not (? immutable?))) #t]
      [(or (? pair?) (? box?) (? vector?) (? hash?))
       #:when (not (hash-ref seen v #f))
       (hash-set! seen v #t)
       (ormap mutable-in? (parts-of v))]
      [_ #f])))

(define (check-closures! who starts graph values fields exempt?)
  (define hidden? (hidden-from fields))
  (define (check-closure! procedure function? node seen)
    (match-define (list _ _ _ uses) (vector-ref graph node))
    (define (refuse problem variable #:kind [kind "field"])
      (raise-closed who problem procedure function? kind variable))
    (for/fold ([seen (cons node seen)]) ([use (in-list uses)])
      (match-define (list kind used later?) use)
      (match-define (list name _ assigned-later? _) (vector-ref graph used))
      (define v (vector-ref values used))
      (cond
        [(eq? kind 'assign)
         (when (or later? (registered? v))
           (refuse "assigns a field" name))
         seen]
        [(and (hidden? v) (exempt? v))
         (refuse "uses a layer held in a constructor variable" name #:kind "variable")]
        [(hidden? v) (raise-hidden who procedure name)]
        [(registered? v) (refuse "uses a registered field" name)]
        [(and later? assigned-later?) (refuse "reads a field that is assigned later" name)]
        [(and later? (mutable-container-in? v))
         (refuse "reads a mutable container, so a copy would use the original's" name
                 #:kind "variable")]
        [(memv used seen) seen]
        [(closure? v) (check-closure! procedure function? used seen)]
        [else seen])))
  (for ([node (in-list starts)] #:when (closure? (vector-ref values node)))
    (match-define (list name function? _ _) (vector-ref graph node))
    (check-closure! name function? node '())))
