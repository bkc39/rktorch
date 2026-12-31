#lang racket/base

;; raco review lints unexpanded and reads a re-export facade's requires as
;; unused
#|review: ignore|#

(require "nn/attention.rkt"
         "nn/batch-norm.rkt"
         (except-in "nn/buffer.rkt" Buffer?)
         (submod "nn/buffer.rkt" checked)
         "nn/clip.rkt"
         "nn/conv.rkt"
         (submod "nn/copy.rkt" checked)
         "nn/dropout.rkt"
         "nn/ema.rkt"
         "nn/embedding.rkt"
         "nn/grad-scaler.rkt"
         "nn/group-norm.rkt"
         (submod "nn/init.rkt" checked)
         "nn/layer-hash.rkt"
         "nn/layer-list.rkt"
         "nn/layer-norm.rkt"
         (except-in "nn/layer.rkt"
                    child-name/c
                    children-by-index
                    children-by-key
                    parameters-by-key
                    in-layers
                    layer-rebuild
                    layer?
                    mode/c
                    named-buffers
                    named-parameters
                    step/c
                    training?)
         (submod "nn/layer.rkt" checked)
         "nn/linear.rkt"
         "nn/loss.rkt"
         "nn/metrics.rkt"
         "nn/mode.rkt"
         (only-in "nn/optim.rkt"
                  adam adam? adamw adamw? gen:optimizer lr-optimizer/c rmsprop rmsprop? sgd sgd?
                  step! zero-grads!)
         (submod "nn/optim.rkt" checked)
         "nn/optim-hyperparameters.rkt"
         "nn/optim-state.rkt"
         "nn/param-group.rkt"
         "nn/scheduler.rkt"
         (except-in "nn/parameter.rkt" Parameter Parameter?)
         (submod "nn/parameter.rkt" checked)
         "nn/positions.rkt"
         "nn/private/body-forms.rkt"
         "nn/recurrent.rkt"
         "nn/sequential.rkt"
         "nn/state-dict.rkt"
         "nn/transformer.rkt")

(provide define-field
         define-field*
         define-forward
         define-layer
         define-on-move
         gen:layer
         layer-parameters
         layer-named-parameters
         layer-buffers
         layer-named-buffers
         layer-named-children
         layer-mode
         layer-set-mode!
         layer-rebuild
         layer-copy
         with-mode
         in-mode
         in-eval-mode)

(provide layer?
         procedure->Layer
         parameters
         named-parameters
         in-parameters
         in-named-parameters
         buffers
         named-buffers
         children
         named-children
         train!
         eval!
         set-mode!
         layer-training?
         call-with-mode
         call-with-eval-mode
         mode/c
         training?
         evaluating?)

(provide Parameter
         Parameter?
         Buffer
         Buffer?
         LayerList
         layer-list?
         LayerHash
         layer-hash?
         children-by-index
         children-by-key
         Children?
         parameters-by-key
         Parameters?
         child-ref
         child-name/c
         in-layers
         step/c)

;; PascalCase constructors / lowercase predicates and functional ops keep
;; `(require torch torch/nn)` collision-free (#11).
(provide Linear
         linear?
         Conv1d
         conv1d?
         Conv2d
         conv2d?
         ConvTranspose2d
         conv-transpose2d?
         MaxPool2d
         max-pool2d?
         AvgPool2d
         avg-pool2d?
         AdaptiveAvgPool2d
         adaptive-avg-pool2d?
         Flatten
         flatten?
         Dropout
         dropout
         dropout?
         Embedding
         embedding?
         LayerNorm
         layer-norm?
         GroupNorm
         group-norm?
         BatchNorm2d
         batch-norm2d?
         BatchNorm1d
         batch-norm1d?
         Sequential
         sequential?
         LSTM
         lstm?
         GRU
         gru?
         RNN
         rnn?
         MultiheadAttention
         multihead-attention?
         TransformerEncoderLayer
         transformer-encoder-layer?
         TransformerDecoderLayer
         transformer-decoder-layer?
         TransformerEncoder
         transformer-encoder?
         TransformerDecoder
         transformer-decoder?)

(provide causal-mask
         sinusoidal-positions)

(provide uniform-init
         normal-init
         trunc-normal-init
         kaiming-uniform
         fan-in)

(provide sgd
         sgd?
         adam
         adam?
         adamw
         adamw?
         rmsprop
         rmsprop?
         optimizer?
         gen:optimizer
         lr-optimizer/c
         step!
         zero-grads!
         learning-rate
         set-learning-rate!
         hyperparameter-key/c
         param-group
         param-group?
         param-group-params
         param-group-hyperparameters
         weight-decay-param-groups
         param-group-count
         optimizer-param-groups
         add-param-group!
         param-group-ref
         param-group-set!
         optimizer-state/c
         optimizer-state-dict
         load-optimizer-state!)

(provide scheduler?
         scheduler-step-count
         scheduler-rate
         scheduler-optimizer-of
         step-lr
         multi-step-lr
         exponential-lr
         cosine-annealing-lr
         linear-lr
         one-cycle-lr
         lambda-lr
         chained-scheduler
         sequential-lr
         cosine-annealing-warm-restarts
         scheduler-state/c
         scheduler-state-dict
         load-scheduler-state!)

(provide clip-grad-norm!
         clip-grad-value!)

(provide grad-scaler
         grad-scaler?
         grad-scaler-scale-loss
         grad-scaler-unscale!
         grad-scaler-step!
         grad-scaler-update!
         grad-scaler-scale
         grad-scaler-enabled?
         grad-scaler-state/c
         grad-scaler-state-dict
         load-grad-scaler-state!)

(provide ema
         ema?
         ema-average
         ema-decay
         ema-update!
         ema-n-averaged
         set-ema-n-averaged!)

(provide mse-loss
         l1-loss
         smooth-l1-loss
         huber-loss
         kl-div
         binary-cross-entropy
         binary-cross-entropy-with-logits
         cross-entropy
         nll-loss
         ctc-loss)

(provide accuracy
         confusion-matrix
         perplexity
         accuracy-metric
         confusion-matrix-metric
         perplexity-metric
         metric?
         metric-update!
         metric-compute
         metric-reset!)

(provide state-dict
         save-state!
         load-state!)
