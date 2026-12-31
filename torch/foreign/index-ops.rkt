#lang racket/base

(require (only-in racket/contract/base ->i listof or/c)
         (only-in racket/list count dropf index-where make-list)
         (only-in racket/match match)
         (only-in threading ~>)
         (prefix-in g: (only-in "../generated.rkt"
                                alias broadcast-to copy! fill-scalar! fill-tensor! index-put! index-select
                                index-tensor lt-scalar select-int slice-tensor))
         (only-in "../private/contract.rkt" define/checked-out)
         (only-in "addresses.rkt" tensor-data-ptr)
         (only-in "contracts.rkt" fill-operand/c index-spec/c)
         (only-in "device-type.rkt" device-type)
         (only-in "fill-rule.rkt" stored-number)
         (only-in "from-data.rkt" tensor)
         (only-in "ops.rkt" item tensor-device tensor-dtype tensor-shape to-device to-dtype)
         (only-in "shape-contracts.rkt"
                  index-vector? index-write-verdict indexing-verdict mask? position? spec-dims)
         (only-in "slice.rkt" slice-end slice-start slice-step slice?)
         (only-in "structs.rkt" tensor?)
         (only-in "tensor-ops.rkt" add mul reshape unsqueeze))

(provide index-write/c
         indexing/c
         positions->tensor
         wrapped)

(define indexing/c
  (->i ([t tensor?])
       #:rest [specs (listof index-spec/c)]
       #:pre/desc (t specs) (indexing-verdict t specs)
       [result (or/c tensor? number? boolean?)]))

;; Neighbours along an axis that expand made have one address.
(define (repeated? t)
  (define shape (tensor-shape t))
  (define start (tensor-data-ptr t))
  (and (not (memv 0 shape))
       (for/or ([n (in-list shape)] [dim (in-naturals)] #:when (< 1 n))
         (= start (tensor-data-ptr (g:select-int t dim 1))))))

(define (selected t specs)
  (define-values (view _indices) (sliced t specs))
  view)

(define (shared-places-verdict t v specs)
  (cond
    [(or (tensor? v)
         (ormap index-vector? specs)
         (= (length (tensor-shape t)) (count position? specs))
         (not (repeated? t))
         (~> (selected t specs) repeated? not))
     #t]
    [else "several of the elements to write share one place in memory; clone the tensor first"]))

(define index-write/c
  (->i ([t tensor?] [v fill-operand/c])
       #:rest [specs (listof index-spec/c)]
       #:pre/desc (t v specs) (index-write-verdict t v specs)
       #:pre/desc (t v specs) (shared-places-verdict t v specs)
       [result void?]))

;; ATen fills through a lone mask only from a value on the CPU
(define (number->tensor v t)
  (define device (tensor-device t))
  (tensor v
          #:dtype (tensor-dtype t)
          #:device (if (eq? (device-type device) 'cuda) 'cpu device)))

(define (positions->tensor positions t)
  (tensor positions #:dtype 'int64 #:device (tensor-device t)))

(define (wrapped index n)
  (add index (~> (g:lt-scalar index 0) (to-dtype 'int64) (mul n))))

(define (index-beside t spec)
  (match spec
    [#f #f]
    [(? tensor?) (to-device spec (tensor-device t))]
    [_ (positions->tensor spec t)]))

;; ATen counts a mask as one index per dim it covers, and #f as a whole dim.
(define (sliced t specs)
  (define rank (length (tensor-shape t)))
  (define spare (- rank (apply + (map spec-dims specs))))
  (for/fold ([view t] [dim 0] [indices '()] #:result (values view (reverse indices)))
            ([spec (in-list specs)])
    (match spec
      [(? exact-integer?) (values (g:select-int view dim spec) dim indices)]
      [(? slice?)
       (values (g:slice-tensor view dim (slice-start spec) (slice-end spec) (slice-step spec))
               (add1 dim)
               (cons #f indices))]
      [#f (values (unsqueeze view dim) (add1 dim) (cons #f indices))]
      ['... (values view (+ dim spare) (append (make-list spare #f) indices))]
      [(? index-vector?)
       (values view
               (+ dim (spec-dims spec))
               (cons (if (vector? spec) (vector->list spec) spec) indices))]
      [_ (values (g:select-int view dim (item spec)) dim indices)])))

(define (select-positions view dim spec)
  (define n (list-ref (tensor-shape view) dim))
  (define index
    (match spec
      [(? tensor?) (~> spec (to-device (tensor-device view)) (wrapped n))]
      [_ (~> (lambda (i) (if (negative? i) (+ i n) i))
             (map spec)
             (positions->tensor view))]))
  (g:index-select view dim index))

(define (rank-1-positions? spec)
  (not (or (mask? spec) (and (tensor? spec) (< 1 (length (tensor-shape spec)))))))

(define (picked view indices)
  (match (filter values indices)
    ['() view]
    [(list (? rank-1-positions? spec)) (select-positions view (index-where indices values) spec)]
    [_ (g:index-tensor view (map (lambda (spec) (index-beside view spec)) indices))]))

(define/checked-out (tensor-ref t . specs)
  indexing/c
  (define-values (view indices) (sliced t specs))
  (define result (picked view indices))
  (cond
    [(pair? (tensor-shape result)) (if (eq? result t) (g:alias t) result)]
    [(eq? (tensor-dtype result) 'bool) (~> (item result) zero? not)]
    [else (item result)]))

(define (without-leading-ones v)
  (define shape (tensor-shape v))
  (define core (dropf shape (lambda (n) (= n 1))))
  (if (equal? core shape) v (apply reshape v core)))

;; copy_ takes a source that shares its target's storage only in the target's shape
(define (stretched v shape)
  (if (equal? (tensor-shape v) shape)
      v
      (g:broadcast-to (without-leading-ones v) shape)))

(define (write-indexed! t v specs)
  (define-values (view indices) (sliced t specs))
  (define dtype (tensor-dtype t))
  (cond
    [(ormap values indices)
     (g:index-put! view
                   (map (lambda (spec) (index-beside view spec)) indices)
                   (if (tensor? v) (without-leading-ones v) (number->tensor v t))
                   #f)]
    [(tensor? v) (g:copy! view (stretched v (tensor-shape view)) #f)]
    [(memq dtype '(float16 bfloat16)) (g:fill-tensor! view (number->tensor v t))]
    [else (g:fill-scalar! view (stored-number v dtype))]))

(define/checked-out (tensor-ref! t v . specs)
  index-write/c
  (write-indexed! t v specs)
  (void))
