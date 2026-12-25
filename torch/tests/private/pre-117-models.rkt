#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre id))
         (only-in racket/match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~> ~>>)
         (only-in torch
                  * + / arange copy! manual-seed! ones reshape shape tensor with-no-grad zeros)
         (only-in torch/data/loader dataloader tensor-dataset)
         (only-in torch/nn
                  Buffer LayerHash Linear Sequential TransformerEncoder cross-entropy mse-loss
                  parameters sgd state-dict)
         torch/train
         (only-in torch/vision/resnet ResNet))

(provide Observed
         Renamed
         Saved
         callback-states
         callbacks-path
         epoch-at-load
         fit-and-save!
         fit-saved
         host-independent-directory
         layer-path
         loss-saver
         numbered!
         observed-rows
         saved-layers
         saved-rows
         saved-trainer
         saving-at-end
         stateful-callbacks
         trainer-path)

(define-runtime-path layer-path "../pre-117-layer.safetensors")
(define-runtime-path trainer-path "../pre-117-trainer.ckpt")
(define-runtime-path callbacks-path "../pre-117-callbacks.ckpt")

(define host-independent-directory "/pre-117")

(define (saved-layers)
  (LayerHash (list (cons "encoder" (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8
                                                       #:norm #t))
                   (cons "resnet" (ResNet #:base 2 #:classes 3 #:blocks '(1 1 1 1))))))

(define (count-from start t)
  (define dims (shape t))
  (~>> (apply * dims) arange (+ start) (apply reshape _ dims)))

(define (numbered! layer)
  (with-no-grad
    (for ([entry (in-list (state-dict layer))] [i (in-naturals)])
      (match-define (cons _ t) entry)
      (copy! t (count-from (* 1000 i) t))))
  layer)

(define epoch-at-load (box #f))

(define-syntax-parse-rule (define-saved-trainer name:id positional:id by-keyword:id)
  (define-trainer name (net gain scale epochs-seen)
    (define-init (positional #:gain [by-keyword 1.0])
      (set! net (Linear positional 1))
      (with-no-grad
        (for ([p (in-list (parameters net))])
          (copy! p (/ (count-from 1 p) 8))))
      (set! gain by-keyword)
      (set! scale 1.0)
      (set! epochs-seen (Buffer (zeros 1))))
    (define-hparams scale)
    (define-forward (x) (* gain (net x)))
    (define-optimizers (sgd (parameters net) #:lr 0.125 #:momentum 0.5))
    (define-training-step (x y)
      (define loss (* scale (mse-loss (* gain (net x)) y)))
      (log! 'loss loss #:on-epoch? #t)
      loss)
    (define-predict-step (x _y) (net x))
    (define-hook (on-load-checkpoint _tree)
      (set-box! epoch-at-load (run-epoch run)))
    (define-hook (on-train-epoch-start)
      (set! scale (* 0.5 scale))
      (with-no-grad (copy! epochs-seen (+ epochs-seen (ones 1)))))))

(define-saved-trainer Saved inputs initial-gain)
(define-saved-trainer Renamed width amplitude)

(define (saved-trainer) (Saved 3 #:gain 2.0))

(define (four-inputs)
  (tensor '((1.0 0.0 -1.0) (0.0 1.0 1.0) (-1.0 1.0 0.0) (1.0 -1.0 1.0))))

(define (saved-rows)
  (dataloader (tensor-dataset (four-inputs) (tensor '((1.0) (-2.0) (3.0) (0.0)))) #:batch-size 2))

(define (loss-saver dir)
  (model-checkpoint #:dirpath dir #:monitor 'loss))

(define (fit-saved trainer callbacks #:epochs epochs #:ckpt-path [from #f])
  (manual-seed! 0)
  (random-seed 0)
  (fit trainer (saved-rows)
       #:max-epochs epochs #:logger #f #:ckpt-path from #:callbacks callbacks))

(define-trainer Observed (net scale)
  (define-init ()
    (set! net (Linear 3 2))
    (set! scale 1.0))
  (define-hparams scale)
  (define-forward (x) (net x))
  (define-optimizers (sgd (parameters net) #:lr 0.125 #:momentum 0.5))
  (define-training-step (x y)
    (define loss (~> (net x) (cross-entropy y) (* scale)))
    (log! 'loss loss)
    (values loss x))
  (define-validation-step (x _y) x)
  (define-predict-step (x _y) (net x)))

(define (observed-set)
  (tensor-dataset (four-inputs) (tensor '(0 1 0 1))))

(define (observed-rows)
  (dataloader (observed-set) #:batch-size 2))

(define (counting-batches)
  (define batches 0)
  (lambda-callback #:on-train-batch-end (lambda _ (set! batches (add1 batches)))
                   #:state-dict (lambda (_r) (hash "batches" batches))
                   #:load-state! (lambda (_r state) (set! batches (hash-ref state "batches")))))

(define (stateful-callbacks)
  (list (ssl-online-evaluator 3 #:classes 2)
        (probe-evaluator (observed-set) #:pool #f #:classes 2 #:select-per-class 1 #:k 1
                         #:weight-decays '(0.1) #:max-iter 1)
        (counting-batches)
        (early-stopping 'loss)
        (timer)
        (spike-guard)
        (ema-weight-averaging)
        (backbone-finetuning #:backbone (lambda (_tr) (Sequential))
                             #:unfreeze-backbone-at-epoch 0)))

(define (callback-states path)
  (~> path read-checkpoint (hash-ref "callbacks")))

(define (saving-at-end path)
  (lambda-callback #:on-train-end (lambda (r) (save-checkpoint! r path))))

(define (fit-and-save! trainer rows path #:val [val #f] #:callbacks [callbacks '()])
  (void (fit trainer rows #:val val #:max-epochs 1 #:logger #f #:log-every-n-steps 1
             #:callbacks (append callbacks (list (saving-at-end path))))))
