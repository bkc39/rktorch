#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           rackunit
           (only-in "../data/loader.rkt" tensor-dataset)
           (only-in "../main.rkt" * ones zeros)
           (only-in "../nn.rkt"
                    Buffer Linear mse-loss named-children parameters sgd state-dict)
           "../train.rkt"
           (only-in "private/trainer-kit.rkt" toy-loader))

  (define-trainer (Calling procedure)
    (define-field weight (Buffer (ones 1)))
    (define-forward (x . more) (apply procedure x more)))

  (define (halving t) (/ 1.0 (add1 t)))
  (define two-values (Calling (lambda (z _x y) (values z y))))

  (test-case "a layer given as a procedure that a callback calls directly is its child"
    (for ([(cb names)
           (in-dict
            (list (cons (hparam-scheduler 'gain (Calling halving)) '("curve"))
                  (cons (param-group-scheduler 'lr (Calling halving)) '("curve"))
                  (cons (update-monitor #:block-of (Calling values)) '("block-of"))
                  (cons (throughput-monitor #:batch-size-fn (Calling (lambda (_x _y) 1))
                                            #:length-fn (Calling (lambda (_x _y) 1)))
                        '("batch-size-fn" "length-fn"))))])
      (check-equal? (map car (named-children cb)) names)
      (check-equal? (map car (state-dict cb))
                    (for/list ([name (in-list names)]) (string-append name ".weight")))))

  (test-case "a layer given as any other procedure is accepted and not registered"
    (for ([cb (in-list
               (list (ema-weight-averaging #:decay (Calling (lambda (_n) 0.5)))
                     (backbone-finetuning #:backbone (Calling (lambda (_tr) #f))
                                          #:lambda-func (Calling halving))
                     (probe-evaluator (tensor-dataset (zeros 4 2) (zeros 4))
                                      #:forward (Calling (lambda (_tr x) x)))))])
      (check-equal? (named-children cb) '()))
    (check-equal? (map car (named-children (ssl-online-evaluator 2 #:classes 2 #:features two-values
                                                                 #:val-features two-values)))
                  '("head")))

  (define-trainer (Scaled gain)
    (define-field gain)
    (define-field net (Linear 2 1))
    (define-hparams gain)
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (* gain (mse-loss (net x) y))))

  (test-case "a layer schedules a trainer's hyperparameter"
    (define scaled (Scaled 8.0))
    (void (fit scaled (toy-loader 4) #:max-epochs 1 #:logger #f
               #:callbacks (list (hparam-scheduler 'gain (Calling halving)))))
    (check-equal? (hparam scaled 'gain) 0.5)))
