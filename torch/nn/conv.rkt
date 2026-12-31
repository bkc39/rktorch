#lang racket/base

(require (only-in racket/contract/base -> ->* ->i or/c unsupplied-arg?)
         (only-in "../foreign.rkt"
                  adaptive-avg-pool2d avg-pool2d conv-transpose2d conv1d conv2d
                  flatten max-pool2d tensor?)
         (only-in "../foreign/contracts.rkt"
                  nonneg-size-1d/c nonneg-size/c pos-size-1d/c pos-size/c
                  positive-size/c)
         (only-in "../foreign/math-contracts.rkt" adaptive-size/c pool-verdict)
         (only-in "../foreign/size.rkt" ->1d ->2d)
         (only-in "../private/contract.rkt" supplied-or)
         (only-in "init.rkt" fan-in kaiming-uniform uniform-bias)
         (only-in "layer.rkt" define-layer)
         (only-in "parameter.rkt" Parameter)
         (only-in "private/body-forms.rkt" define-field* define-forward))

(define-layer (Conv1d in-channels out-channels kernel-size ;; noqa
                      #:stride [stride 1]
                      #:padding [padding 0]
                      #:dilation [dilation 1])
  #:contract (->* [exact-positive-integer? exact-positive-integer? pos-size-1d/c]
                  [#:stride pos-size-1d/c
                   #:padding nonneg-size-1d/c
                   #:dilation pos-size-1d/c]
                  conv1d?)
  (define shape (list* out-channels in-channels (->1d kernel-size)))
  ;; weight before bias: nn.Conv1d.reset_parameters' RNG draw order
  (define-field* [weight (Parameter (kaiming-uniform shape))]
                 [bias (Parameter (uniform-bias out-channels (fan-in shape)))])
  (define-forward (x)
    (conv1d x weight #:bias bias #:stride stride #:padding padding
            #:dilation dilation)))

(define-layer (Conv2d in-channels out-channels kernel-size ;; noqa
                      #:stride [stride 1]
                      #:padding [padding 0]
                      #:bias? [bias? #t])
  #:contract (->* [exact-positive-integer? exact-positive-integer? pos-size/c]
                  [#:stride pos-size/c #:padding nonneg-size/c
                   #:bias? boolean?]
                  conv2d?)
  (define shape (list* out-channels in-channels (->2d kernel-size)))
  ;; weight before bias: nn.Conv2d.reset_parameters' RNG draw order
  (define-field* [weight (Parameter (kaiming-uniform shape))]
                 [bias (and bias? (Parameter (uniform-bias out-channels (fan-in shape))))])
  (define-forward (x)
    (conv2d x weight #:bias bias #:stride stride #:padding padding)))

(define-layer (ConvTranspose2d in-channels out-channels kernel-size ;; noqa
                               #:stride [stride 1]
                               #:padding [padding 0]
                               #:output-padding [output-padding 0]
                               #:dilation [dilation 1]
                               #:groups [groups 1]
                               #:bias? [bias? #t])
  #:contract (->i ([in-channels exact-positive-integer?]
                   [out-channels exact-positive-integer?]
                   [kernel-size pos-size/c])
                  (#:stride [stride pos-size/c]
                   #:padding [padding nonneg-size/c]
                   #:output-padding [output-padding nonneg-size/c]
                   #:dilation [dilation pos-size/c]
                   #:groups [groups exact-positive-integer?]
                   #:bias? [bias? boolean?])
                  #:pre/name (in-channels out-channels groups)
                  "groups must divide both channel counts"
                  (or (unsupplied-arg? groups)
                      (and (zero? (remainder in-channels groups))
                           (zero? (remainder out-channels groups))))
                  [result conv-transpose2d?])
  ;; the transposed layout (in, out/groups, kH, kW): fan-in reads out/groups
  (define shape (list* in-channels (quotient out-channels groups) (->2d kernel-size)))
  ;; weight before bias: _ConvNd.reset_parameters' RNG draw order
  (define-field* [weight (Parameter (kaiming-uniform shape))]
                 [bias (and bias? (Parameter (uniform-bias out-channels (fan-in shape))))])
  (define-forward (x)
    (conv-transpose2d x weight #:bias bias #:stride stride #:padding padding
                      #:output-padding output-padding #:dilation dilation
                      #:groups groups)))

(define-layer (MaxPool2d kernel-size ;; noqa
                         #:stride [stride #f]
                         #:padding [padding 0])
  #:contract (->* [pos-size/c]
                  [#:stride (or/c #f pos-size/c) #:padding nonneg-size/c]
                  max-pool2d?)
  (define-forward (x)
    (max-pool2d x kernel-size #:stride stride #:padding padding)))

(define-layer (Flatten #:start-dim [start-dim 1] #:end-dim [end-dim -1]) ;; noqa
  #:contract (->* [] [#:start-dim exact-integer? #:end-dim exact-integer?]
                  flatten?)
  (define-forward (x) (flatten x start-dim end-dim)))

(define-layer (AvgPool2d kernel-size ;; noqa
                         #:stride [stride #f]
                         #:padding [padding 0]
                         #:ceil-mode? [ceil-mode? #f]
                         #:count-include-pad? [count-include-pad? #t]
                         #:divisor-override [divisor-override #f])
  #:contract (->i ([kernel-size pos-size/c])
                  (#:stride [stride (or/c #f pos-size/c)]
                   #:padding [padding nonneg-size/c]
                   #:ceil-mode? [ceil-mode? boolean?]
                   #:count-include-pad? [count-include-pad? boolean?]
                   #:divisor-override [divisor-override (or/c #f positive-size/c)])
                  #:pre/desc (kernel-size padding)
                  (pool-verdict (->2d kernel-size) (->2d (supplied-or padding 0)))
                  [result avg-pool2d?])
  (define-forward ([x : tensor?])
    (avg-pool2d x kernel-size #:stride stride #:padding padding
                #:ceil-mode? ceil-mode? #:count-include-pad? count-include-pad?
                #:divisor-override divisor-override)))

(define-layer (AdaptiveAvgPool2d output-size) ;; noqa
  #:contract (-> adaptive-size/c adaptive-avg-pool2d?)
  (define-forward ([x : tensor?])
    (adaptive-avg-pool2d x output-size)))
