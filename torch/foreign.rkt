#lang racket/base

;; raco review lints unexpanded and reads a re-export facade's requires as
;; unused
#|review: ignore|#

(require (for-syntax racket/base (only-in syntax/parse str))
         (only-in racket/contract/base -> contract-out)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (submod "foreign/device-type.rkt" checked)
         (submod "foreign/error.rkt" checked)
         (only-in "foreign/structs.rkt" tensor-free!)
         (submod "foreign/structs.rkt" checked)
         (except-in "foreign/ops.rkt"
                    any-float-dtype/c cuda-available? cuda-bfloat16-supported? default-cuda-index
                    default-device
                    device->type+index dims-rest/c dtype/c size/c
                    item mps-available? to-dtype tensor-dtype to-device
                    tensor-device tensor-shape tensor->list)
         (submod "foreign/ops.rkt" checked)
         (only-in "foreign/accelerator.rkt"
                  accelerator-if-available mps-if-available)
         (except-in "foreign/creation-ops.rkt" zeros)
         (submod "foreign/creation-ops.rkt" checked)
         (except-in "foreign/from-data.rkt" fillable? infer-dtype tensor wrap)
         (submod "foreign/from-data.rkt" checked)
         (except-in "foreign/generator.rkt"
                    check-generator-on! generator-on? uniform-range?)
         (except-in "foreign/tensor-ops.rkt"
                    reshape unsqueeze matmul add sub mul div neg)
         (submod "foreign/tensor-ops.rkt" checked)
         "foreign/operators.rkt"
         "foreign/nn-promoted.rkt"
         "foreign/elementwise-ops.rkt"
         "foreign/in-place-ops.rkt"
         "foreign/linalg-ops.rkt"
         "foreign/logic-ops.rkt"
         "foreign/order-ops.rkt"
         (except-in "foreign/reduce-ops.rkt" sum)
         (submod "foreign/reduce-ops.rkt" checked)
         "foreign/spatial-ops.rkt"
         "foreign/sequences.rkt"
         "foreign/shape-ops.rkt"
         (submod "foreign/index-ops.rkt" checked)
         (except-in "foreign/promoted.rkt" ge gt le lt)
         (submod "foreign/promoted.rkt" checked)
         (only-in "foreign/ref-syntax.rkt" ref ref!)
         (only-in "foreign/sized.rkt" gen:sized length sized?)
         (except-in "foreign/autograd-ops.rkt" requires-grad!)
         (submod "foreign/autograd-ops.rkt" checked)
         (except-in "foreign/autocast.rkt" autocast-enabled?)
         (submod "foreign/autocast.rkt" checked)
         "foreign/switches.rkt"
         (submod "foreign/slice.rkt" checked))

(provide ref ref! with-no-grad with-autocast with-default-device)

(provide (rename-out [t+ +] [t- -] [t* *] [t/ /]
                     [t< <] [t<= <=] [t> >] [t>= >=])
         @)

;; every name below is contracted at its definition site
(provide torch-version
         manual-seed!
         randn
         rand
         uniform!
         normal!
         tensor?
         exn:fail:rktorch:oom?
         tensor-shape
         tensor-numel
         tensor->vector
         tensor->list
         in-tensor
         in-flattened-tensor
         tensor->bytes
         tensor->repr
         tensor->string)

(provide zeros
         ones
         empty-tensor
         full
         fill-value/c
         zeros-like
         ones-like
         empty-like
         full-like
         randn-like
         rand-like
         make-generator
         generator?
         generator-device
         cpu-generator/c
         randint
         randperm
         draw-seed
         current-generator
         rng-state
         set-rng-state!
         generator-state
         set-generator-state!
         seed/c
         size/c
         arange
         linspace
         eye
         tensor
         bytes->tensor)

(provide reshape
         view
         transpose
         (rename-out [transpose t])
         T
         permute
         squeeze
         unsqueeze
         cat
         stack
         flip
         flatten
         narrow
         select
         index-select
         masked-select
         nonzero
         take
         gather
         take-along-dim
         where
         tensor-ref
         tensor-ref!
         index-copy!
         index-add!
         index-fill!
         scatter
         scatter!
         scatter-add!
         masked-fill!
         masked-scatter!
         ::
         slice?)

(provide add
         sub
         mul
         div
         pow
         abs
         neg
         relu
         sigmoid
         gelu
         silu
         leaky-relu
         clamp
         maximum
         minimum
         exp
         log
         sqrt
         tanh
         sin
         cos
         floor
         ceil
         round
         sign
         asin
         log1p
         remainder
         isnan
         isinf
         isfinite
         max
         min)

(provide sum
         (rename-out [sum Σ])
         mean
         prod
         std
         var
         argmax
         argmin
         amax
         amin
         all
         tensor-any
         logsumexp
         cumsum
         norm
         linalg-vector-norm
         softmax
         log-softmax)

(provide split
         split-with-sizes
         chunk
         unbind
         repeat
         expand
         repeat-interleave
         meshgrid
         diag
         clone)

(provide one-hot
         unique)

(provide sort
         argsort
         topk
         multinomial)

(provide matmul
         mm
         mv
         dot)

(provide bmm
         outer
         linalg-cross
         linalg-det
         linalg-inv
         linalg-solve
         linalg-svd
         einsum)

(provide elu
         softplus
         cosine-similarity
         pixel-shuffle
         avg-pool1d
         pad
         interpolate)

(provide conv1d
         conv2d
         conv-transpose2d
         max-pool2d
         avg-pool2d
         adaptive-avg-pool2d)

(provide tril
         triu
         masked-fill
         embedding
         layer-norm
         group-norm
         batch-norm
         linear
         scaled-dot-product-attention
         upsample-nearest2d
         affine-grid
         grid-sample
         upsample-bicubic2d)

(provide eq
         ne
         lt
         le
         gt
         ge)

(provide logical-and
         logical-or
         logical-not
         bitwise-xor
         isclose
         allclose
         equal)

(provide item
         to-dtype
         tensor-dtype
         shape
         dtype
         numel
         length
         gen:sized
         sized?)

(provide native-memory-use
         native-memory-unaccounted
         native-memory-limit
         native-memory-fraction
         native-collect-margin
         native-collect-budget
         native-collect-at-troughs
         mps-memory-info
         cuda-memory-stats
         cuda-memory-info
         cuda-reset-peak-stats!
         cuda-allocator-settings!
         cuda-empty-cache!
         mps-empty-cache!
         reclaim-native-memory!
         finalizer-failures
         finalizer-diagnostics)

(provide device
         device?
         device-type
         device-index
         cpu-device
         cuda-device
         cuda-available?
         cuda-bfloat16-supported?
         cuda-if-available
         cuda-device-count
         mps-device
         mps-available?
         mps-if-available
         accelerator-if-available
         set-default-device!
         default-device
         call-with-default-device
         to-device
         tensor-device
         to
         to-able?
         prop:to
         device/c
         dtype/c)

(provide requires-grad!
         requires-grad?
         grad-fn
         backward!
         grad
         has-grad?
         maybe-grad
         detach
         grad-enabled?
         call-with-no-grad
         autocast-enabled?
         autocast-cache-enabled?
         autocast-dtype
         call-with-autocast
         use-deterministic-algorithms!
         deterministic-algorithms-enabled?
         deterministic-algorithms-warn-only?
         cudnn-deterministic?
         set-cudnn-deterministic!
         cudnn-benchmark?
         set-cudnn-benchmark!
         set-float32-matmul-precision!
         float32-matmul-precision
         cuda-matmul-allow-tf32?
         set-cuda-matmul-allow-tf32!
         cudnn-allow-tf32?
         set-cudnn-allow-tf32!
         cpu-capability
         num-threads
         set-num-threads!
         zero-grad!)

(provide add!
         sub!
         mul!
         sin!
         fill!
         zero!
         copy!
         addcmul!
         addcdiv!
         lerp!)

(provide unsqueeze!)

(module+ unsafe
  (require (submod "foreign/ops.rkt" unsafe))
  (provide
   to!
   (contract-out
    [tensor-free! (-> tensor? void?)])))

(define-syntax-parse-rule (provide-unchecked-from file:str ...)
  (begin
    (require (submod file unchecked) ...)
    (provide (all-from-out (submod file unchecked) ...))))

(module+ unchecked
  (provide-unchecked-from "foreign/accelerator.rkt"
                          "foreign/autocast.rkt"
                          "foreign/autograd-ops.rkt"
                          "foreign/creation-ops.rkt"
                          "foreign/device-type.rkt"
                          "foreign/elementwise-ops.rkt"
                          "foreign/error.rkt"
                          "foreign/from-data.rkt"
                          "foreign/generator.rkt"
                          "foreign/in-place-ops.rkt"
                          "foreign/index-ops.rkt"
                          "foreign/linalg-ops.rkt"
                          "foreign/logic-ops.rkt"
                          "foreign/nn-promoted.rkt"
                          "foreign/ops.rkt"
                          "foreign/order-ops.rkt"
                          "foreign/promoted.rkt"
                          "foreign/reduce-ops.rkt"
                          "foreign/sequences.rkt"
                          "foreign/shape-ops.rkt"
                          "foreign/sized.rkt"
                          "foreign/slice.rkt"
                          "foreign/spatial-ops.rkt"
                          "foreign/structs.rkt"
                          "foreign/switches.rkt"
                          "foreign/tensor-ops.rkt"))
