#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../foreign/raw/collector.rkt" collect-and-wait!)
           (only-in "../main.rkt" @ ones transpose)
           (only-in "../nn.rkt" Linear Parameter Sequential mse-loss parameters sgd)
           "../train.rkt")

  (define (cpu-bytes)
    (check-true (collect-and-wait!) "collection drained")
    (cond [(assoc (cpu-device) (native-memory-use)) => cdr]
          [else 0]))

  (define width 256)
  (define weight-bytes (* 4 width width))
  (define bias-bytes (* 4 width))
  (define model-bytes (* 2 (+ weight-bytes bias-bytes)))

  (define-trainer Wide (net)
    (define-init () (set! net (Sequential (Linear width width) (Linear width width))))
    (define-optimizers (sgd (parameters net) #:lr 0.01))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (void)))

  (define data (dataloader (tensor-dataset (ones 4 width) (ones 4 width)) #:batch-size 2))

  (define-trainer Square (one two)
    (define-init ()
      (define base (ones width width))
      (set! one (Parameter base))
      (set! two (Parameter (transpose base 0 1))))
    (define-optimizers (sgd (list one two) #:lr 0.01))
    (define-training-step (x y) (mse-loss (~> x (@ one) (@ two)) y))
    (define-validation-step (_x _y) (void)))

  (define (held callbacks #:trainer [make Wide])
    (define seen (make-hasheq))
    (define ((note where) . _) (hash-set! seen where (cpu-bytes)))
    (define r
      (fit (make) data #:val data #:max-epochs 1 #:logger #f
           #:callbacks (append callbacks
                               (list (lambda-callback #:on-train-start (note 'start)
                                                      #:on-before-optimizer-step (note 'step)
                                                      #:on-validation-start (note 'validation)
                                                      #:on-train-epoch-end (note 'epoch-end)
                                                      #:on-fit-end (note 'end))))))
    (values seen r))

  (define (near? extra expected)
    (<= expected extra (+ expected 1024)))

  (define (averaging-extra make)
    (define-values (plain _plain-run) (held '() #:trainer make))
    (define-values (averaged _run) (held (list (ema-weight-averaging)) #:trainer make))
    (lambda (where) (- (hash-ref averaged where) (hash-ref plain where))))

  (test-case "E15: one copy of the model, and in validation one of its largest tensor"
    (define extra (averaging-extra Wide))
    (check near? (extra 'start) 0)
    (check near? (extra 'step) model-bytes)
    (check near? (extra 'validation) (+ model-bytes weight-bytes))
    (check near? (extra 'epoch-end) model-bytes)
    (check near? (extra 'end) model-bytes))

  (test-case "E15: tensors over one storage are kept, and in validation held, one by one"
    (define extra (averaging-extra Square))
    (check near? (extra 'step) (* 2 weight-bytes))
    (check near? (extra 'validation) (* 4 weight-bytes))
    (check near? (extra 'end) (* 2 weight-bytes)))

  (test-case "E15: native memory returns to its baseline with the callback and the run"
    (define (round) (let-values ([(_seen _run) (held (list (ema-weight-averaging)))]) (void)))
    (round)
    (define baseline (cpu-bytes))
    (for ([_ (in-range 3)]) (round))
    (check-equal? (cpu-bytes) baseline)))
