#lang racket/base

(require (only-in ffi/vector list->s64vector)
         (only-in racket/base
                  [exp base:exp]
                  [log base:log]
                  [sqrt base:sqrt])
         (only-in racket/contract/base -> ->* non-empty-listof or/c)
         (only-in racket/math [tanh base:tanh])
         (only-in "../private/contract.rkt"
                  define/checked-out
                  define/contract-out)
         (only-in "contracts.rkt"
                  binary-arith/c
                  index/c
                  log/c
                  tensor-or-scalar/c
                  unary-numeric/c)
         (only-in "error.rkt" check-handle)
         (only-in "ops.rkt" tensor-shape)
         (only-in "raw/elementwise.rkt"
                  tr-add-scalar/raw
                  tr-add/raw
                  tr-div-scalar/raw
                  tr-div/raw
                  tr-exp/raw
                  tr-gelu/raw
                  tr-log/raw
                  tr-mul-scalar/raw
                  tr-mul/raw
                  tr-neg/raw
                  tr-pow-scalar/raw
                  tr-pow/raw
                  tr-relu/raw
                  tr-rsub-scalar/raw
                  tr-sigmoid/raw
                  tr-sqrt/raw
                  tr-sub-scalar/raw
                  tr-sub/raw
                  tr-tanh/raw)
         (only-in "raw/linalg.rkt"
                  tr-dot/raw
                  tr-matmul/raw
                  tr-mm/raw
                  tr-mv/raw)
         (only-in "raw/reduce.rkt"
                  tr-log-softmax/raw
                  tr-softmax/raw)
         (only-in "raw/shape-ops.rkt"
                  tr-cat/raw
                  tr-permute/raw
                  tr-reshape/raw
                  tr-squeeze-dim/raw
                  tr-squeeze/raw
                  tr-stack/raw
                  tr-transpose/raw
                  tr-unsqueeze/raw
                  tr-view/raw)
         (only-in "structs.rkt" tensor? wrap-tensor))

(define (wrap who h)
  (wrap-tensor (check-handle who h)))

;; --------------------------------------------------------------- shape ops

(define/checked-out (reshape t . dims)
  (-> tensor? index/c ... tensor?)
  (wrap 'reshape (tr-reshape/raw t (list->s64vector dims) (length dims))))

(define/contract-out (view t . dims)
  (-> tensor? index/c ... tensor?)
  (wrap 'view (tr-view/raw t (list->s64vector dims) (length dims))))

(define/contract-out (transpose t dim0 dim1)
  (-> tensor? index/c index/c tensor?)
  (wrap 'transpose (tr-transpose/raw t dim0 dim1)))

(define/contract-out (permute t . dims)
  (-> tensor? index/c ... tensor?)
  (wrap 'permute (tr-permute/raw t (list->s64vector dims) (length dims))))

(define/contract-out (T x) ;; noqa
  (-> tensor? tensor?)
  (apply permute x (reverse (build-list (length (tensor-shape x)) values))))

(define/contract-out (squeeze t [dim #f])
  (->* [tensor?] [index/c] tensor?)
  (if dim
      (wrap 'squeeze (tr-squeeze-dim/raw t dim))
      (wrap 'squeeze (tr-squeeze/raw t))))

(define/checked-out (unsqueeze t dim)
  (-> tensor? index/c tensor?)
  (wrap 'unsqueeze (tr-unsqueeze/raw t dim)))

(define/contract-out (cat ts [dim 0])
  (->* [(non-empty-listof tensor?)] [index/c] tensor?)
  (wrap 'cat (tr-cat/raw ts (length ts) dim)))

(define/contract-out (stack ts [dim 0])
  (->* [(non-empty-listof tensor?)] [index/c] tensor?)
  (wrap 'stack (tr-stack/raw ts (length ts) dim)))

;; -------------------------------------------------------------- elementwise

(define (binary-dispatch who t-op s-op a b swapped-scalar)
  (cond
    [(and (tensor? a) (tensor? b)) (wrap who (t-op a b))]
    [(tensor? a) (wrap who (s-op who a b))]
    [(tensor? b) (swapped-scalar a b)]
    [else (error who "expected at least one tensor, got ~e and ~e" a b)]))

(define/checked-out (add a b)
  binary-arith/c
  (binary-dispatch 'add tr-add/raw tr-add-scalar/raw a b
                   (lambda (s t) (add t s))))

(define/checked-out (sub a b)
  binary-arith/c
  (binary-dispatch 'sub tr-sub/raw tr-sub-scalar/raw a b
                   (lambda (s t) (wrap 'sub (tr-rsub-scalar/raw 'sub t s)))))

(define/checked-out (mul a b)
  binary-arith/c
  (binary-dispatch 'mul tr-mul/raw tr-mul-scalar/raw a b
                   (lambda (s t) (mul t s))))

(define/checked-out (div a b)
  binary-arith/c
  (binary-dispatch 'div tr-div/raw tr-div-scalar/raw a b
                   (lambda (s t) (wrap 'div (tr-mul-scalar/raw 'div (pow t -1.0) s)))))

(define/contract-out (pow a b)
  (-> tensor? tensor-or-scalar/c tensor?)
  (wrap 'pow
        (if (tensor? b)
            (tr-pow/raw a b)
            (tr-pow-scalar/raw 'pow a b))))

(define/checked-out (neg t)
  (-> tensor? tensor?)
  (wrap 'neg (tr-neg/raw t)))

(define/contract-out (exp v)
  unary-numeric/c
  (if (tensor? v) (wrap 'exp (tr-exp/raw v)) (base:exp v)))

(define/contract-out (log v [base #f])
  log/c
  (cond
    [(and (tensor? v) base) (error 'log "tensor log takes no base argument")]
    [(tensor? v) (wrap 'log (tr-log/raw v))]
    [base (base:log v base)]
    [else (base:log v)]))

(define/contract-out (sqrt v)
  unary-numeric/c
  (if (tensor? v) (wrap 'sqrt (tr-sqrt/raw v)) (base:sqrt v)))

(define/contract-out (relu t)
  (-> tensor? tensor?)
  (wrap 'relu (tr-relu/raw t)))

(define/contract-out (sigmoid t)
  (-> tensor? tensor?)
  (wrap 'sigmoid (tr-sigmoid/raw t)))

(define/contract-out (tanh v)
  unary-numeric/c
  (if (tensor? v) (wrap 'tanh (tr-tanh/raw v)) (base:tanh v)))

(define/contract-out (gelu t #:approximate [approximate 'none])
  (->* [tensor?] [#:approximate (or/c 'none 'tanh)] tensor?)
  (wrap 'gelu (tr-gelu/raw t approximate)))

;; ----------------------------------------------------------------- softmax

(define/contract-out (softmax t dim)
  (-> tensor? index/c tensor?)
  (wrap 'softmax (tr-softmax/raw t dim)))

(define/contract-out (log-softmax t dim)
  (-> tensor? index/c tensor?)
  (wrap 'log-softmax (tr-log-softmax/raw t dim)))

;; ------------------------------------------------------------------ linalg

(define/checked-out (matmul a b)
  (-> tensor? tensor? tensor?)
  (wrap 'matmul (tr-matmul/raw a b)))

(define/contract-out (mm a b)
  (-> tensor? tensor? tensor?)
  (wrap 'mm (tr-mm/raw a b)))

(define/contract-out (mv a b)
  (-> tensor? tensor? tensor?)
  (wrap 'mv (tr-mv/raw a b)))

(define/contract-out (dot a b)
  (-> tensor? tensor? tensor?)
  (wrap 'dot (tr-dot/raw a b)))
