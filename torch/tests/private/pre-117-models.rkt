#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre id))
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt"
                  * + / arange copy! manual-seed! ones reshape shape tensor with-no-grad zeros)
         (only-in "../../nn.rkt"
                  Buffer LayerHash Linear TransformerEncoder mse-loss parameters sgd state-dict)
         "../../train.rkt"
         (only-in "../../vision/resnet.rkt" ResNet))

(provide Renamed
         Saved
         epoch-at-load
         fit-saved
         layer-path
         numbered!
         saved-layers
         saved-trainer
         saving-at-end
         trainer-path)

(define-runtime-path layer-path "../pre-117-layer.safetensors")
(define-runtime-path trainer-path "../pre-117-trainer.ckpt")

(define (saved-layers)
  (LayerHash (list (cons "encoder" (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8
                                                       #:norm #t))
                   (cons "resnet" (ResNet #:base 2 #:classes 3 #:blocks '(1 1 1 1))))))

(define (count-from start t)
  (define dims (shape t))
  (apply reshape (+ start (arange (apply * dims))) dims))

(define (numbered! layer)
  (with-no-grad
    (for ([entry (in-list (state-dict layer))] [i (in-naturals)])
      (define t (cdr entry))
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
    (define-hook (on-load-checkpoint _tree)
      (set-box! epoch-at-load (run-epoch run)))
    (define-hook (on-train-epoch-start)
      (set! scale (* 0.5 scale))
      (with-no-grad (copy! epochs-seen (+ epochs-seen (ones 1)))))))

(define-saved-trainer Saved inputs initial-gain)
(define-saved-trainer Renamed width amplitude)

(define (saved-trainer) (Saved 3 #:gain 2.0))

(define rows
  (list (tensor '((1.0 0.0 -1.0) (0.0 1.0 1.0) (-1.0 1.0 0.0) (1.0 -1.0 1.0)))
        (tensor '((1.0) (-2.0) (3.0) (0.0)))))

(define (saving-at-end path)
  (lambda-callback #:on-train-end (lambda (r) (save-checkpoint! r path))))

(define (fit-saved trainer dir #:epochs epochs #:callbacks [callbacks '()] #:ckpt-path [from #f])
  (manual-seed! 0)
  (random-seed 0)
  (fit trainer
       (dataloader (apply tensor-dataset rows) #:batch-size 2)
       #:max-epochs epochs #:logger #f #:ckpt-path from
       #:callbacks (cons (model-checkpoint #:dirpath dir #:monitor 'loss) callbacks)))
