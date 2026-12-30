#lang racket/base

(require (only-in racket/base [abs base:abs] [cos base:cos] [sin base:sin])
         (only-in racket/contract/base
                  -> ->* ->i none/c or/c unsupplied-arg?)
         (only-in racket/list
                  drop [flatten list-flatten] [take list-take])
         (prefix-in g: (only-in "../generated.rkt"
                                abs-tensor
                                cos-tensor
                                eq-scalar eq-tensor
                                gather
                                ge-scalar ge-tensor
                                gt-scalar gt-tensor
                                index-add! index-copy!
                                index-fill-int-scalar!
                                index-select
                                le-scalar le-tensor
                                lt-scalar lt-tensor
                                masked-fill-scalar!
                                masked-scatter!
                                masked-select
                                maximum minimum
                                narrow
                                ne-scalar ne-tensor
                                nonzero
                                scatter-add! scatter-src scatter-src! scatter-value
                                scatter-value!
                                select-int
                                sin-tensor
                                take
                                take-along-dim
                                where-scalar
                                where-scalarother
                                where-scalarself
                                where-self))
         (only-in "../private/contract.rkt"
                  define/checked-out define/contract-out)
         (only-in "contracts.rkt"
                  bool-tensor/c compare/c extremum/c fill-operand/c flatten/c gather-index/c
                  index-tensor/c index-vector/c index/c int64-tensor/c int64-vector/c positive-size/c
                  same-rank? scalar/c take-index/c tensor-or-scalar/c tensors/c unary-numeric/c
                  unary-real/c)
         (only-in "define-in-place.rkt" define/in-place)
         (only-in "device-type.rkt" device-type)
         (only-in "fill-rule.rkt" stored-number)
         (only-in "from-data.rkt" tensor)
         (only-in "index-ops.rkt" positions->tensor wrapped)
         (only-in "ops.rkt" tensor-device tensor-dtype tensor-shape tensor->list)
         (only-in "shape-contracts.rkt" scatter-verdict)
         (only-in "structs.rkt" tensor?)
         (only-in "tensor-ops.rkt" reshape))

(define/contract-out narrow ;; noqa
  (-> tensor? index/c index/c positive-size/c tensor?)
  g:narrow)
(define/contract-out select (-> tensor? index/c index/c tensor?) g:select-int) ;; noqa
(define/contract-out index-select ;; noqa
  (-> tensor? index/c index-vector/c tensor?)
  g:index-select)
(define/contract-out masked-select ;; noqa
  (-> tensor? bool-tensor/c tensor?)
  g:masked-select)
(define/contract-out nonzero (-> tensor? tensor?) g:nonzero) ;; noqa

(define/contract-out maximum extremum/c g:maximum) ;; noqa
(define/contract-out minimum extremum/c g:minimum) ;; noqa

(define/contract-out (abs x) unary-real/c ;; noqa
  (if (tensor? x) (g:abs-tensor x) (base:abs x)))
(define/contract-out (sin x) unary-numeric/c ;; noqa
  (if (tensor? x) (g:sin-tensor x) (base:sin x)))
(define/contract-out (cos x) unary-numeric/c ;; noqa
  (if (tensor? x) (g:cos-tensor x) (base:cos x)))

(define/contract-out (take v n)
  (->i ([v (or/c tensor? list?)]
        [n (v) (if (tensor? v) take-index/c exact-nonnegative-integer?)])
       [result (v) (if (tensor? v) tensor? list?)])
  (cond
    [(not (tensor? v)) (list-take v n)]
    [else
     (define idx (if (tensor? n) n (positions->tensor n v)))
     (cond
       [(eq? (device-type (tensor-device v)) 'mps)
        ;; the vendored schema registers at::take for CPU/CUDA only;
        ;; the device check pre-empts the wrap's silent to-device
        (unless (equal? (tensor-device idx) (tensor-device v))
          (error 'take
                 "index tensor must be on the same device as the input"))
        ;; explicit sizes: -1 is ambiguous for zero-element reshapes
        (define size (apply * (tensor-shape v)))
        (define idx-flat (reshape idx (apply * (tensor-shape idx))))
        (define flat-out
          (g:index-select (reshape v size) 0 (wrapped idx-flat size)))
        (apply reshape flat-out (tensor-shape idx))]
       [else (g:take v idx)])]))

(define/contract-out (gather t dim index) ;; noqa
  (->i ([t tensor?]
        [dim index/c]
        [index (t dim) (gather-index/c t dim)])
       [result tensor?])
  (g:gather t dim index #f))

(define/contract-out (take-along-dim t indices [dim #f]) ;; noqa
  (->i ([t tensor?] [indices int64-tensor/c])
       ([dim (or/c #f index/c)])
       #:pre/name (t indices dim) "indices of the input's rank when dim is given"
       (or (unsupplied-arg? dim) (not dim) (same-rank? t indices))
       [result tensor?])
  (g:take-along-dim t indices dim))

(define/contract-out where
  (->i ([c bool-tensor/c])
       ([a tensor-or-scalar/c]
        [b (a) (if (unsupplied-arg? a) none/c tensor-or-scalar/c)])
       #:pre/name (a b) "a condition alone, or condition + both arms"
       (eq? (unsupplied-arg? a) (unsupplied-arg? b))
       [result (a) (if (unsupplied-arg? a) tensors/c tensor?)])
  (case-lambda
    [(mask)
     (cond
       [(null? (tensor-shape mask))
        (list (tensor (if (zero? (car (tensor->list mask))) '() '(0))
                      #:dtype 'int64 #:device (tensor-device mask)))]
       [else
        (define coords (g:nonzero mask))
        (for/list ([d (in-range (length (tensor-shape mask)))])
          (g:select-int coords 1 d))])]
    [(mask a) (error 'where "expected both value arms, got one: ~e" a)]
    [(mask a b)
     (cond
       [(and (tensor? a) (tensor? b)) (g:where-self mask a b)]
       [(tensor? a) (g:where-scalarother mask a b)]
       [(tensor? b) (g:where-scalarself mask a b)]
       [else (g:where-scalar mask a b)])]))

(define/in-place (index-copy! t dim index source)
  (->i ([t tensor?] [dim index/c] [index int64-vector/c] [source tensor?]) ())
  (g:index-copy! t dim index source))

(define/in-place (index-add! t dim index source #:alpha [alpha 1])
  (->i ([t tensor?] [dim index/c] [index index-vector/c] [source tensor?])
       (#:alpha [alpha scalar/c]))
  (g:index-add! t dim index source alpha))

(define/in-place (index-fill! t dim index v)
  (->i ([t tensor?] [dim index/c] [index int64-vector/c] [v scalar/c]) ())
  (g:index-fill-int-scalar! t dim index v))

(define scattering/c
  (->i ([t tensor?] [dim index/c] [index index-tensor/c] [v fill-operand/c])
       #:pre/desc (t dim index v) (scatter-verdict t dim index v)
       [result tensor?]))

(define/contract-out (scatter t dim index v) ;; noqa
  scattering/c
  (if (tensor? v)
      (g:scatter-src t dim index v)
      (g:scatter-value t dim index (stored-number v (tensor-dtype t)))))

(define/in-place (scatter! t dim index v)
  (->i ([t tensor?] [dim index/c] [index index-tensor/c] [v fill-operand/c])
       ()
       #:pre/desc (t dim index v) (scatter-verdict t dim index v))
  (if (tensor? v)
      (g:scatter-src! t dim index v)
      (g:scatter-value! t dim index (stored-number v (tensor-dtype t)))))

(define/in-place (scatter-add! t dim index src)
  (->i ([t tensor?] [dim index/c] [index index-tensor/c] [src tensor?])
       ()
       #:pre/desc (t dim index src) (scatter-verdict t dim index src))
  (g:scatter-add! t dim index src))

(define/in-place (masked-fill! t mask v)
  (->i ([t tensor?] [mask bool-tensor/c] [v scalar/c]) ())
  (g:masked-fill-scalar! t mask v))

(define/in-place (masked-scatter! t mask source)
  (->i ([t tensor?] [mask bool-tensor/c] [source tensor?]) ())
  (g:masked-scatter! t mask source))

(define/contract-out (flatten v [start-dim 0] [end-dim -1])
  flatten/c
  (cond
    [(tensor? v)
     (define shp (tensor-shape v))
     (define n (length shp))
     (cond
       [(zero? n)
        (unless (and (memv start-dim '(0 -1)) (memv end-dim '(0 -1)))
          (error 'flatten
                 "invalid dim range [~a, ~a] for a 0-d tensor"
                 start-dim end-dim))
        (reshape v 1)]
       [else
        (define s (if (negative? start-dim) (+ n start-dim) start-dim))
        (define e (if (negative? end-dim) (+ n end-dim) end-dim))
        (unless (and (<= 0 s e) (< e n))
          (error 'flatten
                 "invalid dim range [~a, ~a] for a ~a-d tensor"
                 start-dim end-dim n))
        ;; not for/product — that would raise the racket/base version floor
        (define collapsed
          (apply * (for/list ([d (in-list shp)] [i (in-naturals)]
                                                 #:when (<= s i e))
                     d)))
        (apply reshape v (append (list-take shp s)
                                 (list collapsed)
                                 (drop shp (add1 e))))])]
    [else (list-flatten v)]))

;; --------------------------------------------------- comparison dispatchers

(define ((comparison t-op s-op) a b)
  (if (tensor? b) (t-op a b) (s-op a b)))

(define/contract-out eq compare/c (comparison g:eq-tensor g:eq-scalar)) ;; noqa
(define/contract-out ne compare/c (comparison g:ne-tensor g:ne-scalar)) ;; noqa
(define/checked-out lt compare/c (comparison g:lt-tensor g:lt-scalar)) ;; noqa
(define/checked-out le compare/c (comparison g:le-tensor g:le-scalar)) ;; noqa
(define/checked-out gt compare/c (comparison g:gt-tensor g:gt-scalar)) ;; noqa
(define/checked-out ge compare/c (comparison g:ge-tensor g:ge-scalar)) ;; noqa
