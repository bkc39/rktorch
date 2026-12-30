#lang racket/base

(require (only-in racket/contract/base ->i listof or/c)
         (only-in racket/list dropf index-where make-list)
         (only-in racket/match match)
         (only-in threading ~>)
         (prefix-in g: (only-in "../generated.rkt"
                                alias broadcast-to copy! fill-scalar! index-put! index-select
                                index-tensor lt-scalar masked-fill-scalar! masked-fill-tensor!
                                masked-scatter! select-int slice-tensor))
         (only-in "../private/contract.rkt" define/checked-out)
         (only-in "contracts.rkt" index-spec/c tensor-or-scalar/c)
         (only-in "creation-ops.rkt" tensor)
         (only-in "fill-rule.rkt" stored-number)
         (only-in "ops.rkt" item tensor-device tensor-dtype tensor-shape to-device to-dtype)
         (only-in "reduce-ops.rkt" sum)
         (only-in "shape-contracts.rkt"
                  index-vector? index-write-verdict indexing-verdict mask? spec-dims)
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

(define index-write/c
  (->i ([t tensor?] [v tensor-or-scalar/c])
       #:rest [specs (listof index-spec/c)]
       #:pre/desc (t v specs) (index-write-verdict t v specs)
       [result void?]))

(define (number->tensor v t)
  (define dtype (tensor-dtype t))
  (tensor (stored-number v dtype) #:dtype dtype #:device (tensor-device t)))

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

(define (spread v shape)
  (define core (without-leading-ones v))
  (define lengths (reverse (tensor-shape core)))
  (unless (and (<= (length lengths) (length shape))
               (for/and ([from (in-list lengths)] [to (in-list (reverse shape))])
                 (memv from (list 1 to))))
    (error 'tensor-ref! "source shape ~s cannot broadcast to the true mask positions ~s"
           (tensor-shape v) shape))
  (g:broadcast-to core shape))

(define (write-mask! t mask v)
  (define trailing (list-tail (tensor-shape t) (length (tensor-shape mask))))
  ;; ATen lines a mask up with the last dims, so it needs a dim of 1 for each
  ;; one it does not cover.
  (define aligned
    (~> mask
        (to-device (tensor-device t))
        (apply reshape _ (append (tensor-shape mask) (map (lambda (_n) 1) trailing)))))
  (cond
    [(not (tensor? v)) (g:masked-fill-scalar! t aligned (stored-number v (tensor-dtype t)))]
    [(null? (tensor-shape v)) (g:masked-fill-tensor! t aligned v)]
    [else (g:masked-scatter! t aligned (spread v (cons (item (sum mask)) trailing)))]))

(define (write-indexed! t v specs)
  (define-values (view indices) (sliced t specs))
  (define source (if (tensor? v) (without-leading-ones v) v))
  (cond
    [(ormap values indices)
     (g:index-put! view
                   (map (lambda (spec) (index-beside view spec)) indices)
                   (if (tensor? source) source (number->tensor source t))
                   #f)]
    [(tensor? source) (g:copy! view source #f)]
    [else (g:fill-scalar! view (stored-number source (tensor-dtype t)))]))

(define/checked-out (tensor-ref! t v . specs)
  index-write/c
  (match specs
    [(list (? mask? mask)) (write-mask! t mask v)]
    [_ (write-indexed! t v specs)])
  (void))
