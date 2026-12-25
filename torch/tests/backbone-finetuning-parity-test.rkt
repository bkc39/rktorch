#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/file file->value)
           (only-in racket/match match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    * + - arange copy! flatten narrow requires-grad! reshape sin tensor
                    tensor->list with-no-grad)
           (only-in "../nn.rkt"
                    BatchNorm1d Linear Sequential adam mse-loss named-parameters parameters sgd
                    state-dict step-lr)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-state-key)
           (only-in "private/finetuning-world.rkt"
                    noting-groups trainable-names trainable-parameters)
           (only-in "private/trainer-kit.rkt" apply-keywords callback-state))

  (define-runtime-path fixture-path "lightning-weights.rktd")

  (define-trainer Fixed (backbone head case)
    (define-init (c)
      (set! backbone (Sequential (Linear 2 2) (BatchNorm1d 2)))
      (set! head (Linear 2 1))
      (set! case c)
      (match-define (list weight bias _ _) (parameters backbone))
      (match-define (list head-weight head-bias) (parameters head))
      (with-no-grad
        (copy! weight (tensor '((0.5 -0.25) (0.75 1.0))))
        (copy! bias (tensor '(0.125 -0.5)))
        (copy! head-weight (tensor '((1.0 -0.5))))
        (copy! head-bias (tensor '(0.25)))))
    (define-optimizers
      (define trained
        (if (hash-ref case 'head-only) (parameters head) (trainable-parameters run)))
      (define opt
        (match (hash-ref case 'optimizer)
          ["adam" (adam trained #:lr 0.1 #:eps (hash-ref case 'eps))]
          ["sgd" (sgd trained #:lr 0.1)]))
      (match (hash-ref case 'step)
        [#f opt]
        [(list size gamma) (values opt (step-lr opt #:step-size size #:gamma gamma))]))
    (define-training-step (x y) (~> x backbone head (mse-loss y))))

  (define (made case)
    (define tr (Fixed case))
    (for ([(name p) (in-dict (named-parameters tr))])
      (requires-grad! p (not (member name (hash-ref case 'frozen)))))
    tr)

  (define (fixed-loader batches size)
    (define counted (reshape (arange (* 2 size batches)) (* size batches) 2))
    (define xs (~> (* counted counted) (+ 1.0) sin))
    (dataloader (tensor-dataset xs (- (narrow xs 1 0 1) (* 2.0 (narrow xs 1 1 1))))
                #:batch-size size))

  (define (callback-of case)
    (define options
      (for/list ([(k v) (in-hash (hash-ref case 'options))])
        (cons (string->keyword (symbol->string k)) v)))
    (apply-keywords backbone-finetuning
                    (match (hash-ref case 'factors)
                      [#f options]
                      [factors (cons (cons '#:lambda-func (lambda (epoch) (list-ref factors epoch)))
                                     options)])))

  (define names
    '("backbone.0.weight" "backbone.0.bias" "backbone.1.weight" "backbone.1.bias"
                          "backbone.1.running-mean" "backbone.1.running-var" "head.weight"
                          "head.bias"))

  (define (final-weights tr)
    (define state (make-immutable-hash (state-dict tr)))
    (for/list ([name (in-list names)]) (~> state (hash-ref name) flatten tensor->list)))

  (define (expected-row case row)
    (match-define (list epoch rates groups trainable previous) row)
    (define joined? (>= epoch (hash-ref (hash-ref case 'options) 'unfreeze-backbone-at-epoch)))
    (list epoch rates groups trainable (and joined? previous)))

  (for ([(name case) (in-hash (hash-ref (file->value fixture-path) 'finetuning))])
    (test-case (format "B2: the groups, rates and weights of ~a are Lightning's" name)
      (define finetuning (callback-of case))
      (define rows '())
      (define (note! row r)
        (define previous (hash-ref (callback-state finetuning r) "previous_backbone_lr"))
        (set! rows (cons (append row (list (trainable-names (run-trainer r)) previous)) rows)))
      (define tr (made case))
      (for ([_ (in-range (hash-ref case 'fits))])
        (void (fit tr (fixed-loader 3 (hash-ref case 'batch-rows)) #:logger #f
                   #:max-epochs (hash-ref case 'epochs)
                   #:callbacks (list finetuning (noting-groups note!)))))
      (check-within (reverse rows)
                    (for/list ([row (in-list (hash-ref case 'rows))]) (expected-row case row))
                    1e-12)
      (check-equal? (trainable-names tr) (hash-ref case 'trainable))
      (check-within (final-weights tr) (hash-ref case 'final) 1e-5)
      (check-equal? (callback-state-key finetuning) (hash-ref case 'state-key)))))
