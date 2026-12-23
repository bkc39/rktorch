#lang racket/base

(require (only-in racket/match match-define)
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt" * + - detach make-generator manual-seed! randn)
         (only-in "../../nn.rkt" Linear adamw mse-loss parameters step-lr)
         "../../train.rkt"
         (only-in "trainer-kit.rkt" call-with-quiet-stderr))

(provide fit-scripted
         good
         Scripted
         scripted-loader
         spike
         spike-entry
         step-parameters)

(define good 1.0)
(define spike 50.0)

(define-trainer Scripted (net script)
  (define-init (given) (set! net (Linear 2 1)) (set! script given))
  (define-optimizers
    (define opt (adamw (parameters net) #:lr 0.1))
    (values opt (scheduler-config (step-lr opt #:step-size 1 #:gamma 0.5) #:interval 'step)))
  (define-training-step (x y)
    (define loss
      (~> script (list-ref (run-epoch run)) (list-ref (run-batch-index run))))
    (define fitted (mse-loss (net x) y))
    (and loss (~> fitted (- (detach fitted)) (+ loss))))
  (define-validation-step (x y) (mse-loss (net x) y)))

(define (scripted-loader batches)
  (define g (make-generator 7))
  (dataloader (tensor-dataset (randn (* 2 batches) 2 #:generator g)
                              (randn (* 2 batches) 1 #:generator g))
              #:batch-size 2))

(define (fit-scripted script callbacks
                      #:accumulate [a 1]
                      #:seed [seed 0]
                      #:trainer [trainer Scripted]
                      #:logger [logger #f]
                      #:val [val #f]
                      #:val-check-interval [interval #f]
                      #:ckpt-path [ckpt-path #f])
  (manual-seed! seed)
  (match-define (cons first-epoch _) script)
  (define tr (trainer script))
  (define r
    (call-with-quiet-stderr
     (lambda ()
       (fit tr (~> first-epoch length scripted-loader)
            #:val val #:val-check-interval interval #:num-sanity-val-steps 0
            #:max-epochs (length script) #:accumulate-grad-batches a #:logger logger
            #:log-every-n-steps 1 #:callbacks callbacks #:ckpt-path ckpt-path))))
  (values tr r))

(define (step-parameters snapshot taken)
  (lambda-callback #:state-key "step parameters"
                   #:on-train-batch-end
                   (lambda (r . _)
                     (when (run-stepped? r)
                       (set-box! taken (cons (snapshot r) (unbox taken)))))))

(define (spike-entry path)
  (hash-ref (read-checkpoint path) "spike"))
