#lang racket/base

(require (only-in racket/dict in-dict)
         (only-in racket/string string-prefix?)
         (only-in threading ~>)
         (only-in "../../main.rkt" requires-grad?)
         (only-in "../../nn.rkt"
                  BatchNorm1d Dropout Linear Sequential adamw learning-rate mse-loss
                  named-parameters optimizer-param-groups param-group-count param-group-params
                  parameters step-lr)
         (only-in "../../private/util.rkt" with-temporary-directory)
         "../../train.rkt"
         (only-in "comparable.rkt" comparable host-bytes))

(provide batch-norm-names
         Finetuned
         group-names
         noting-groups
         only-optimizer
         outcome
         rates
         trainable-names
         trainable-parameters
         values-under)

(define (trainable-parameters r)
  (~> r run-trainer parameters (filter requires-grad? _)))

(define-trainer Finetuned (backbone head optimizer-of interval)
  (define-init (#:norm [norm BatchNorm1d]
                #:optimizer-of [make (lambda (r) (adamw (trainable-parameters r) #:lr 0.05))]
                #:schedule-interval [schedule-interval #f])
    (set! backbone (Sequential (Linear 4 8) (norm 8) (Dropout #:p 0.5) (Linear 8 8)))
    (set! head (Linear 8 1))
    (set! optimizer-of make)
    (set! interval schedule-interval))
  (define-forward (x) (head (backbone x)))
  (define-optimizers
    (define opt (optimizer-of run))
    (if interval
        (values opt (scheduler-config (step-lr opt #:step-size 2 #:gamma 0.5)
                                      #:interval interval))
        opt))
  (define-training-step (x y)
    (define loss (~> x backbone head (mse-loss y)))
    (log! 'train-loss loss)
    loss)
  (define-validation-step (x y) (log! 'val-loss (~> x backbone head (mse-loss y))))
  (define-test-step (x y) (log! 'test-loss (~> x backbone head (mse-loss y))))
  (define-predict-step (x _y) (head (backbone x))))

(define batch-norm-names '("backbone.1.weight" "backbone.1.bias"))

(define (values-under tr prefix #:except [except '()])
  (for/hash ([(name p) (in-dict (named-parameters tr))]
             #:when (and (string-prefix? name prefix) (not (member name except))))
    (values name (host-bytes p))))

(define (trainable-names tr)
  (for/list ([(name p) (in-dict (named-parameters tr))] #:when (requires-grad? p)) name))

(define (only-optimizer r) (~> r run-optimizers car))

(define (rates opt)
  (for/list ([i (in-range (param-group-count opt))]) (learning-rate opt #:group i)))

(define (group-names r opt)
  (define names
    (for/hasheq ([(name p) (in-dict (named-parameters (run-trainer r)))]) (values p name)))
  (for/list ([g (in-list (optimizer-param-groups opt))])
    (map (lambda (p) (hash-ref names p)) (param-group-params g))))

(define (noting-groups note!)
  (lambda-callback
   #:on-train-epoch-start
   (lambda (r)
     (define opt (only-optimizer r))
     (note! (list (run-epoch r) (rates opt) (group-names r opt)) r))))

(define (outcome r)
  (with-temporary-directory (dir #:template "finetuned-~a")
    (define path (build-path dir "outcome.ckpt"))
    (save-checkpoint! r path)
    (define tree (read-checkpoint path))
    (for/hash ([key (in-list '("state_dict" "current_model_state" "averaging_state" "callbacks"
                                            "optimizer_states" "lr_schedulers" "global_step"))])
      (values key (comparable (hash-ref tree key #f))))))
