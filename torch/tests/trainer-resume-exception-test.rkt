#lang racket/base

(module+ test
  (require (only-in racket/list range take-right)
           rackunit
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in "../main.rkt" manual-seed! ones zeros)
           (only-in "../nn.rkt" Linear lambda-lr mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" check-malformed-refused removed Small)
           (only-in "private/trainer-kit.rkt"
                    call-with-quiet-stderr collecting-logger collecting-steps toy-loader))

  (define batch-size 2)
  (define batches 5)
  (define epochs 2)
  (define samples (* batches batch-size))

  (define (planned-failure!) (error 'planned "failure"))

  (define (loader-failing-at batch)
    (define fetched 0)
    (dataloader (tensor-dataset (zeros samples 2) (ones samples 1)) #:batch-size batch-size
                #:collate (lambda (batch-samples)
                            (when (= fetched batch)
                              (planned-failure!))
                            (set! fetched (add1 fetched))
                            (default-collate batch-samples))))

  (define (batch-end-failure batch)
    (lambda-callback #:on-train-batch-end (lambda (r . _)
                                            (when (= (run-batch-index r) batch)
                                              (planned-failure!)))))

  (define validation-failure
    (lambda-callback #:on-validation-batch-start (lambda _ (planned-failure!))))

  (define-trainer Scheduled (net interval failing-tick)
    (define-init (i tick)
      (set! net (Linear 2 1))
      (set! interval i)
      (set! failing-tick tick))
    (define-optimizers
      (define opt (sgd (parameters net) #:lr 0.1))
      (define (factor tick)
        (when (eqv? tick failing-tick)
          (planned-failure!))
        1.0)
      (values opt (scheduler-config (lambda-lr opt factor) #:interval interval)))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (void)))

  (define ((recording-first-epoch! trained) r . _)
    (when (zero? (run-epoch r))
      (set-box! trained (append (unbox trained) (list (run-batch-index r))))))

  (define (check-failure where
                         #:resumes-at first-batches
                         #:failing-fetch [failing-fetch #f]
                         #:callbacks [callbacks '()]
                         #:trainer [make-trainer (lambda (_fails?) (Small))]
                         #:val-check-interval [interval #f])
    (for ([accumulate (in-list '(1 2))] [first-batch (in-list first-batches)])
      (define (fit-on loader trainer callbacks #:ckpt-path [ckpt-path #f])
        (call-with-quiet-stderr
         (lambda ()
           (fit trainer loader #:val (toy-loader batch-size) #:max-epochs epochs #:logger #f
                #:num-sanity-val-steps 0 #:val-check-interval interval
                #:accumulate-grad-batches accumulate #:callbacks callbacks
                #:ckpt-path ckpt-path))))
      (test-case (format "a failure in ~a, ~a-batch windows: the resume starts at batch ~a"
                         where accumulate first-batch)
        (with-temporary-directory (dir #:template "failure-~a")
          (check-exn #rx"planned: failure"
                     (lambda ()
                       (fit-on (if failing-fetch
                                   (loader-failing-at failing-fetch)
                                   (toy-loader samples))
                               (make-trainer #t)
                               (append callbacks
                                       (list (on-exception-checkpoint #:dirpath dir))))))
          (define trained (box '()))
          (define resumed
            (fit-on (toy-loader samples)
                    (make-trainer #f)
                    (list (lambda-callback
                           #:on-train-batch-start (recording-first-epoch! trained)))
                    #:ckpt-path (build-path dir "on_exception.ckpt")))
          (check-equal? (unbox trained) (range first-batch batches))
          (check-equal? (run-global-step resumed) (* epochs (ceiling (/ batches accumulate)))
                        "each window steps once")))))

  (check-failure "batch 0's fetch" #:failing-fetch 0 #:resumes-at '(0 0))
  (check-failure "batch 1's fetch" #:failing-fetch 1 #:resumes-at '(1 0))
  (check-failure "batch 2's fetch" #:failing-fetch 2 #:resumes-at '(2 2))
  (check-failure "batch 2's fetch, after a validation" #:failing-fetch 2 #:val-check-interval 2
                 #:resumes-at '(2 2))
  (check-failure "batch 3's fetch" #:failing-fetch 3 #:resumes-at '(3 2))
  (check-failure "the 'step scheduler after its second step" #:resumes-at '(2 4)
                 #:trainer (lambda (fails?) (Scheduled 'step (and fails? 2))))
  (check-failure "the 'epoch scheduler" #:resumes-at (list batches batches)
                 #:trainer (lambda (fails?) (Scheduled 'epoch (and fails? 1))))
  (check-failure "on-train-batch-end of batch 0" #:callbacks (list (batch-end-failure 0))
                 #:resumes-at '(1 0))
  (check-failure "on-train-batch-end of batch 1" #:callbacks (list (batch-end-failure 1))
                 #:resumes-at '(2 2))
  (check-failure "on-train-batch-end of the last batch"
                 #:callbacks (list (batch-end-failure (sub1 batches)))
                 #:resumes-at (list batches batches))
  (check-failure "the validation after batch 1" #:callbacks (list validation-failure)
                 #:val-check-interval 2 #:resumes-at '(2 2))
  (check-failure "the validation at the epoch's end" #:callbacks (list validation-failure)
                 #:resumes-at (list batches batches))

  (define-trainer Logging (net)
    (define-init () (manual-seed! 0) (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (when (= (run-global-step run) 1)
        (log! 'second-step 1.0))
      (mse-loss (net x) y))
    (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

  (define (logged-rows callbacks #:ckpt-path [ckpt-path #f])
    (define rows (collecting-logger))
    (define (run!)
      (fit (Logging) (toy-loader samples) #:val (toy-loader (* 2 batch-size)) #:max-epochs epochs
           #:num-sanity-val-steps 0 #:val-check-interval 2 #:logger rows #:log-every-n-steps 1
           #:callbacks callbacks #:ckpt-path ckpt-path))
    (call-with-quiet-stderr run!)
    (collecting-steps rows))

  (for ([failure (in-list
                  (list (batch-end-failure 1)
                        (lambda-callback #:on-validation-batch-start
                                         (lambda (r . _)
                                           (when (= (run-batch-index r) 1)
                                             (planned-failure!))))))]
        [where (in-list '("on-train-batch-end" "the validation loop's second batch"))])
    (test-case (format "after a failure in ~a the resumed fit logs what the straight fit does" where)
      (with-temporary-directory (dir #:template "failure-rows-~a")
        (check-exn #rx"planned: failure"
                   (lambda ()
                     (logged-rows (list failure (on-exception-checkpoint #:dirpath dir)))))
        (define resumed (logged-rows '() #:ckpt-path (build-path dir "on_exception.ckpt")))
        (check-equal? resumed (take-right (logged-rows '()) (length resumed))))))

  (check-malformed-refused (list (list '("loops" "fit_loop" "window_finished") removed)
                                 (list '("loops" "fit_loop" "window_finished") 1))
                           (lambda () (toy-loader 8))
                           #:template "malformed-window-~a" #:law "LO-13"))
