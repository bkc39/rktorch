#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" lerp! make-generator manual-seed! randn tensor with-no-grad)
           (only-in "../nn.rkt" Dropout Linear Sequential mse-loss parameters sgd state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" step-saving-callback)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at))

  (define (follow! average net averaged step)
    (when (> step averaged)
      (with-no-grad
        (for ([a (in-list (parameters average))]
              [p (in-list (parameters net))])
          (lerp! a p (tensor 0.1)))))
    step)

  (define-trainer Averaged (net average averaged)
    (define-init ()
      (set! net (Sequential (Linear 2 4) (Dropout #:p 0.5) (Linear 4 1)))
      (set! average (Sequential (Linear 2 4) (Linear 4 1)))
      (set! averaged 0))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-train-start) (set! averaged (run-global-step run)))
    (define-hook (on-train-batch-end _loss _extra . _batch)
      (set! averaged (follow! average net averaged (run-global-step run))))
    (define-hook (on-save-checkpoint _tree)
      (set! averaged (follow! average net averaged (run-global-step run)))))

  (define (weights #:seed [seed 0] #:accumulate [accumulate 1] #:callbacks [callbacks '()]
                   #:ckpt-path [path #f])
    (manual-seed! seed)
    (define source (make-generator 3))
    (define tr (Averaged))
    (define loader
      (dataloader (tensor-dataset (randn 16 2 #:generator source) (randn 16 1 #:generator source))
                  #:batch-size 2 #:shuffle? #t))
    (call-with-quiet-stderr
     (lambda ()
       (fit tr loader #:max-epochs 2 #:logger #f #:accumulate-grad-batches accumulate
            #:callbacks callbacks #:ckpt-path path)))
    (~> tr state-dict comparable))

  (test-case "#654: an average kept after each step resumes exactly from a step's save"
    (with-temporary-directory (dir #:template "average-~a")
      (for* ([accumulate (in-list '(1 2))]
             [step (in-list '(1 3))])
        (define path (build-path dir (format "~a-~a.ckpt" accumulate step)))
        (define straight (weights #:accumulate accumulate))
        (check-equal? (weights #:accumulate accumulate
                               #:callbacks (list (step-saving-callback path step)))
                      straight "saving changes nothing")
        (check-equal? (weights #:seed 12345 #:accumulate accumulate #:ckpt-path path) straight
                      (format "accumulating ~a, step ~a" accumulate step)))))

  (test-case "#654: an average kept after each step resumes exactly from an exception"
    (with-temporary-directory (dir #:template "average-~a")
      (for* ([accumulate (in-list '(1 2))]
             [hook (in-list '(#:on-before-backward #:on-train-batch-end))])
        (define callbacks
          (list (on-exception-checkpoint #:dirpath dir) (failing-at 1 3 #:hook hook)))
        (check-exn #rx"planned failure"
                   (lambda () (weights #:accumulate accumulate #:callbacks callbacks)))
        (check-equal? (weights #:seed 12345 #:accumulate accumulate
                               #:ckpt-path (build-path dir "on_exception.ckpt"))
                      (weights #:accumulate accumulate)
                      (format "accumulating ~a, ~a" accumulate hook))))))
