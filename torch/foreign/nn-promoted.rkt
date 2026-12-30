#lang racket/base

(require (only-in racket/contract/base
                  -> ->* ->i </c >=/c and/c flat-contract-predicate
                  flat-named-contract list/c non-empty-listof or/c)
         (only-in racket/list index-of)
         (only-in racket/match match match*)
         (prefix-in g: (only-in "../generated.rkt"
                                adaptive-avg-pool2d
                                affine-grid-generator
                                avg-pool2d
                                batch-norm
                                clamp
                                conv-transpose2d-input
                                conv1d
                                conv2d
                                embedding
                                flip
                                grid-sampler-2d
                                group-norm
                                layer-norm
                                leaky-relu
                                linear
                                masked-fill-scalar
                                max-pool2d
                                repeat-interleave-self-int
                                scaled-dot-product-attention
                                silu
                                tril
                                triu
                                upsample-bicubic2d))
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "contracts.rkt"
                  attention-input/c image-batch/c index/c nonneg-size-1d/c
                  nonneg-size/c pool-size/c pos-size-1d/c pos-size/c scalar/c)
         (only-in "math-contracts.rkt" adaptive-size/c pool-verdict)
         (only-in "ops.rkt"
                  any-float-dtype/c tensor-device tensor-dtype tensor-shape)
         (only-in "size.rkt" ->1d ->2d)
         (only-in "structs.rkt" tensor?))

(define/contract-out (conv1d input weight ;; noqa
                             #:bias [bias #f]
                             #:stride [stride 1]
                             #:padding [padding 0]
                             #:dilation [dilation 1]
                             #:groups [groups 1])
  (->* [tensor? tensor?]
       [#:bias (or/c tensor? #f) #:stride pos-size-1d/c
        #:padding nonneg-size-1d/c #:dilation pos-size-1d/c
        #:groups exact-positive-integer?]
       tensor?)
  (g:conv1d input weight bias
            (->1d stride) (->1d padding) (->1d dilation) groups))

(define/contract-out (conv2d input weight ;; noqa
                             #:bias [bias #f]
                             #:stride [stride 1]
                             #:padding [padding 0]
                             #:dilation [dilation 1]
                             #:groups [groups 1])
  (->* [tensor? tensor?]
       [#:bias (or/c tensor? #f) #:stride pool-size/c
        #:padding pool-size/c #:dilation pool-size/c
        #:groups index/c]
       tensor?)
  (g:conv2d input weight bias
            (->2d stride) (->2d padding) (->2d dilation) groups))

(define/contract-out (max-pool2d input kernel-size ;; noqa
                                 #:stride [stride #f]
                                 #:padding [padding 0]
                                 #:dilation [dilation 1]
                                 #:ceil-mode? [ceil-mode? #f])
  (->* [tensor? pool-size/c]
       [#:stride (or/c pool-size/c #f) #:padding pool-size/c
        #:dilation pool-size/c #:ceil-mode? boolean?]
       tensor?)
  (g:max-pool2d input
                (->2d kernel-size)
                (->2d (or stride kernel-size))
                (->2d padding) (->2d dilation) ceil-mode?))

(define/contract-out (avg-pool2d input kernel-size ;; noqa
                                 #:stride [stride #f]
                                 #:padding [padding 0]
                                 #:ceil-mode? [ceil-mode? #f]
                                 #:count-include-pad? [count-include-pad? #t]
                                 #:divisor-override [divisor-override #f])
  (->i ([input tensor?] [kernel-size pos-size/c])
       (#:stride [stride (or/c pos-size/c #f)]
        #:padding [padding nonneg-size/c]
        #:ceil-mode? [ceil-mode? boolean?]
        #:count-include-pad? [count-include-pad? boolean?]
        #:divisor-override [divisor-override (or/c exact-positive-integer? #f)])
       #:pre/desc (kernel-size padding)
       (pool-verdict (->2d kernel-size) (->2d (supplied-or padding 0)))
       [result tensor?])
  (g:avg-pool2d input
                (->2d kernel-size)
                (->2d (or stride kernel-size))
                (->2d padding) ceil-mode? count-include-pad? divisor-override))

(define (image-lengths t)
  (match (reverse (tensor-shape t))
    [(list* w h _) (list h w)]
    [_ '(1 1)]))

(define/contract-out (adaptive-avg-pool2d input output-size) ;; noqa
  (-> tensor? adaptive-size/c tensor?)
  (define lengths
    (map (lambda (size own) (or size own)) (->2d output-size) (image-lengths input)))
  (g:adaptive-avg-pool2d input lengths))

(define/contract-out (tril self [diagonal 0]) ;; noqa
  (->* [tensor?] [exact-integer?] tensor?)
  (g:tril self diagonal))

(define/contract-out (triu self [diagonal 0]) ;; noqa
  (->* [tensor?] [exact-integer?] tensor?)
  (g:triu self diagonal))

(define/contract-out (masked-fill self mask value) ;; noqa
  (-> tensor? tensor? scalar/c tensor?)
  (g:masked-fill-scalar self mask value))

(define/contract-out (embedding indices weight #:padding-idx [padding-idx #f]) ;; noqa
  (->* [tensor? tensor?]
       [#:padding-idx (or/c #f exact-nonnegative-integer?)]
       tensor?)
  (g:embedding weight indices (or padding-idx -1) #f #f))

(define/contract-out (layer-norm input normalized-shape ;; noqa
                                 #:weight [weight #f]
                                 #:bias [bias #f]
                                 #:eps [eps 1e-5])
  (->* [tensor?
        (or/c exact-positive-integer?
              (non-empty-listof exact-positive-integer?))]
       [#:weight (or/c tensor? #f)
        #:bias (or/c tensor? #f)
        #:eps real?]
       tensor?)
  (define shape
    (if (list? normalized-shape) normalized-shape (list normalized-shape)))
  (g:layer-norm input shape weight bias eps #t))

(define/contract-out (conv-transpose2d input weight ;; noqa
                                       #:bias [bias #f]
                                       #:stride [stride 1]
                                       #:padding [padding 0]
                                       #:output-padding [output-padding 0]
                                       #:dilation [dilation 1]
                                       #:groups [groups 1])
  (->* [tensor? tensor?]
       [#:bias (or/c tensor? #f) #:stride pos-size/c
        #:padding nonneg-size/c #:output-padding nonneg-size/c
        #:dilation pos-size/c #:groups exact-positive-integer?]
       tensor?)
  (g:conv-transpose2d-input input weight bias
                            (->2d stride) (->2d padding) (->2d output-padding)
                            groups (->2d dilation)))

(define/contract-out (group-norm input num-groups ;; noqa
                                 #:weight [weight #f]
                                 #:bias [bias #f]
                                 #:eps [eps 1e-5])
  (->* [tensor? exact-positive-integer?]
       [#:weight (or/c tensor? #f) #:bias (or/c tensor? #f) #:eps real?]
       tensor?)
  (g:group-norm input num-groups weight bias (exact->inexact eps) #t))

(define/contract-out silu (-> tensor? tensor?) g:silu) ;; noqa

(define/contract-out (clamp self #:min [min #f] #:max [max #f]) ;; noqa
  (->i ([self tensor?])
       (#:min [min (or/c #f scalar/c)] #:max [max (or/c #f scalar/c)])
       #:pre/name (min max)
       "at least one bound"
       (or (supplied-or min) (supplied-or max))
       [result tensor?])
  (g:clamp self min max))

(define/contract-out (upsample-nearest2d input #:scale [scale 2]) ;; noqa
  (->* [image-batch/c] [#:scale exact-positive-integer?] tensor?)
  (g:repeat-interleave-self-int
   (g:repeat-interleave-self-int input scale 2 #f) scale 3 #f))

(define/contract-out (batch-norm input ;; noqa
                                 #:running-mean [running-mean #f]
                                 #:running-var [running-var #f]
                                 #:weight [weight #f]
                                 #:bias [bias #f]
                                 #:training? [training? #f]
                                 #:momentum [momentum 0.1]
                                 #:eps [eps 1e-5])
  (->i ([input tensor?])
       (#:running-mean [running-mean (or/c tensor? #f)]
        #:running-var [running-var (or/c tensor? #f)]
        #:weight [weight (or/c tensor? #f)]
        #:bias [bias (or/c tensor? #f)]
        #:training? [training? boolean?]
        #:momentum [momentum real?]
        #:eps [eps real?])
       #:pre/name (running-mean running-var training?)
       "running statistics as a pair, required unless training"
       (let ([mean (supplied-or running-mean)] [var (supplied-or running-var)])
         (if (supplied-or training?)
             (eq? (and mean #t) (and var #t))
             (and mean var #t)))
       [result tensor?])
  (g:batch-norm input weight bias running-mean running-var training?
                (exact->inexact momentum) (exact->inexact eps) #t))

(define/contract-out (linear input weight #:bias [bias #f]) ;; noqa
  (->* [tensor? tensor?] [#:bias (or/c tensor? #f)] tensor?)
  (g:linear input weight bias))

(define (size-from-end t i)
  (list-ref (reverse (tensor-shape t)) i))

(define/contract-out (scaled-dot-product-attention query key value ;; noqa
                                                   #:mask [mask #f]
                                                   #:causal? [causal? #f]
                                                   #:dropout [dropout 0.0]
                                                   #:scale [scale #f])
  (->i ([query attention-input/c]
        [key attention-input/c]
        [value attention-input/c])
       (#:mask [mask (or/c tensor? #f)]
        #:causal? [causal? boolean?]
        #:dropout [dropout (and/c real? (>=/c 0) (</c 1))]
        #:scale [scale (or/c real? #f)])
       #:pre/name (query key) "query and key end in the same size, E"
       (= (size-from-end query 0) (size-from-end key 0))
       #:pre/name (key value) "key and value have the same length, S"
       (= (size-from-end key 1) (size-from-end value 1))
       #:pre/name (mask causal?)
       "either #:mask or #:causal?, not both"
       (not (and (supplied-or mask) (supplied-or causal?)))
       [result tensor?])
  (g:scaled-dot-product-attention query key value mask
                                  (exact->inexact dropout) causal?
                                  (and scale (exact->inexact scale)) #f))

(define/contract-out (leaky-relu self #:negative-slope [negative-slope 0.01]) ;; noqa
  (->* [tensor?] [#:negative-slope scalar/c] tensor?)
  (g:leaky-relu self negative-slope))

(define/contract-out (flip self dims) ;; noqa
  (-> tensor? (or/c index/c (non-empty-listof index/c)) tensor?)
  (g:flip self (if (list? dims) dims (list dims))))

(define float-dtype? (flat-contract-predicate any-float-dtype/c))

(define float-batch/c
  (flat-named-contract
   'float-image-batch
   (and/c image-batch/c (lambda (x) (float-dtype? (tensor-dtype x))))))

(define affine-matrices/c
  (flat-named-contract
   'affine-matrices
   (lambda (x)
     (and (tensor? x)
          (float-dtype? (tensor-dtype x))
          (match (tensor-shape x)
            [(list n 2 3) (positive? n)]
            [_ #f])))))

(define (grid-size/c theta)
  (flat-named-contract
   'grid-size
   (lambda (size)
     (match* (size (tensor-shape theta))
       [((list n
               (? exact-positive-integer?)
               (? exact-positive-integer?)
               (? exact-positive-integer?))
         (list n _ _))
        #t]
       [(_ _) #f]))))

(define (sampling-grid/c input)
  (flat-named-contract
   'sampling-grid
   (lambda (grid)
     (and (tensor? grid)
          (match* ((tensor-shape grid) (tensor-shape input))
            [((list n _ _ 2) (list n _ _ _)) #t]
            [(_ _) #f])
          (eq? (tensor-dtype grid) (tensor-dtype input))
          (equal? (tensor-device grid) (tensor-device input))))))

(define/contract-out (affine-grid theta size #:align-corners? [align-corners? #f]) ;; noqa
  (->i ([theta affine-matrices/c]
        [size (theta) (grid-size/c theta)])
       (#:align-corners? [align-corners? boolean?])
       [result tensor?])
  (g:affine-grid-generator theta size align-corners?))

(define interpolation-modes '(bilinear nearest bicubic))
(define padding-modes '(zeros border reflection))
(define interpolation-mode/c (apply or/c interpolation-modes))
(define padding-mode/c (apply or/c padding-modes))

(define/contract-out (grid-sample input grid ;; noqa
                                  #:mode [mode 'bilinear]
                                  #:padding-mode [padding-mode 'zeros]
                                  #:align-corners? [align-corners? #f])
  (->i ([input float-batch/c]
        [grid (input) (sampling-grid/c input)])
       (#:mode [mode interpolation-mode/c]
        #:padding-mode [padding-mode padding-mode/c]
        #:align-corners? [align-corners? boolean?])
       [result tensor?])
  (g:grid-sampler-2d input grid
                     (index-of interpolation-modes mode)
                     (index-of padding-modes padding-mode)
                     align-corners?))

(define/contract-out (upsample-bicubic2d input size #:align-corners? [align-corners? #f]) ;; noqa
  (->* [float-batch/c (list/c exact-positive-integer? exact-positive-integer?)]
       [#:align-corners? boolean?]
       tensor?)
  (g:upsample-bicubic2d input size align-corners? #f #f))
