#lang racket/base

(module+ test
  (require (only-in racket/list range remove-duplicates take-right)
           rackunit
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in "../main.rkt" manual-seed! ones zeros)
           (only-in "../nn.rkt" Linear lambda-lr mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" check-malformed-refused removed Small)
           (only-in "private/trainer-kit.rkt"
                    call-with-quiet-stderr collecting-logger collecting-steps step-each! toy-loader))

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

  (define ((fail-at-batch batch) r . _)
    (when (= (run-batch-index r) batch)
      (planned-failure!)))

  (define (batch-end-failure batch)
    (lambda-callback #:on-train-batch-end (fail-at-batch batch)))

  (define validation-failure
    (lambda-callback #:on-validation-batch-start (fail-at-batch 0)))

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

  (define-trainer Manual (net after-step)
    #:automatic-optimization? #f
    (define-init (proc) (set! net (Linear 2 1)) (set! after-step proc))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
      (after-step run)
      #f)
    (define-validation-step (_x _y) (void)))

  (define ((recording-first-epoch! trained) r . _)
    (when (zero? (run-epoch r))
      (set-box! trained (append (unbox trained) (list (run-batch-index r))))))

  (define (check-failure where
                         #:resumes-at first-batches
                         #:failing-fetch [failing-fetch #f]
                         #:callbacks [callbacks '()]
                         #:trainer [make-trainer (lambda (_fails?) (Small))]
                         #:val-check-interval [interval #f]
                         #:repeated-steps [repeated 0])
    (for ([accumulate (in-naturals 1)] [first-batch (in-list first-batches)])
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
          (check-equal? (run-global-step resumed)
                        (+ repeated (* epochs (ceiling (/ batches accumulate)))))))))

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

  (check-failure "a manual trainer's on-train-batch-end" #:callbacks (list (batch-end-failure 1))
                 #:trainer (lambda (_fails?) (Manual void))
                 #:resumes-at '(2))
  (check-failure "a manual training step that has stepped"
                 #:trainer (lambda (fails?) (Manual (if fails? (fail-at-batch 1) void)))
                 #:resumes-at '(1)
                 #:repeated-steps 1)

  (define-trainer Logging (net in-validation)
    (define-init (proc)
      (manual-seed! 0)
      (set! net (Linear 2 1))
      (set! in-validation proc))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (when (= (run-global-step run) 1)
        (log! 'second-step 1.0))
      (mse-loss (net x) y))
    (define-validation-step (x y)
      (in-validation run)
      (log! 'val-loss (mse-loss (net x) y) #:on-step? #t #:on-epoch? #t)))

  (define (call-with-split-fit proc
                               #:callbacks [callbacks '()]
                               #:in-validation [in-validation void]
                               #:val-check-interval [interval 2]
                               #:accumulate [accumulate 1])
    (define (fit! rows callbacks #:in-validation [in-validation void] #:ckpt-path [ckpt-path #f])
      (call-with-quiet-stderr
       (lambda ()
         (fit (Logging in-validation) (toy-loader samples) #:val (toy-loader (* 3 batch-size))
              #:max-epochs epochs #:num-sanity-val-steps 0 #:val-check-interval interval
              #:accumulate-grad-batches accumulate #:logger rows #:log-every-n-steps 1
              #:callbacks callbacks #:ckpt-path ckpt-path))))
    (with-temporary-directory (dir #:template "failure-rows-~a")
      (define failed (collecting-logger))
      (check-exn #rx"planned: failure"
                 (lambda ()
                   (fit! failed
                         (append callbacks (list (on-exception-checkpoint #:dirpath dir)))
                         #:in-validation in-validation)))
      (define resumed (collecting-logger))
      (fit! resumed '() #:ckpt-path (build-path dir "on_exception.ckpt"))
      (define straight (collecting-logger))
      (fit! straight '())
      (apply proc (map collecting-steps (list failed resumed straight)))))

  (test-case "after a failure in on-train-batch-end the resumed fit logs what the straight fit does"
    (call-with-split-fit #:callbacks (list (batch-end-failure 1))
                         (lambda (_failed resumed straight)
                           (check-equal? resumed (take-right straight (length resumed))))))

  (define (check-validation-repeated where
                                     #:callbacks [callbacks '()]
                                     #:in-validation [in-validation void])
    (for ([interval (in-list '(2 #f))])
      (test-case (format "a validation that fails in ~a runs again, checked every ~a batches" where
                         (or interval "epoch's"))
        (call-with-split-fit
         #:callbacks callbacks #:in-validation in-validation #:val-check-interval interval
         (lambda (failed resumed straight)
           (check-equal? (remove-duplicates (append failed resumed)) straight))))))

  (check-validation-repeated "its first step" #:in-validation (fail-at-batch 0))
  (check-validation-repeated "its last step" #:in-validation (fail-at-batch 2))
  (check-validation-repeated
   "on-validation-batch-end"
   #:callbacks (list (lambda-callback #:on-validation-batch-end (fail-at-batch 1))))
  (check-validation-repeated
   "on-validation-epoch-end"
   #:callbacks (list (lambda-callback #:on-validation-epoch-end (lambda _ (planned-failure!)))))

  (test-case "a validation that fails in on-validation-end does not run again"
    (call-with-split-fit
     #:callbacks (list (lambda-callback #:on-validation-end (lambda _ (planned-failure!))))
     (lambda (failed resumed straight)
       (check-equal? (append failed resumed) straight))))

  (for ([callback (in-list (list (lambda-callback #:on-validation-end (lambda _ (planned-failure!)))
                                 (lambda-callback #:on-train-batch-start (fail-at-batch 2))))]
        [where (in-list '("on-validation-end" "the batch after it"))])
    (test-case (format "a validation inside a window repeats its rows after a failure in ~a" where)
      (call-with-split-fit
       #:callbacks (list callback) #:accumulate 3
       (lambda (failed resumed straight)
         (check-equal? (remove-duplicates (append failed resumed)) straight)))))

  (check-malformed-refused (list (list '("loops" "fit_loop" "resumes_as") removed)
                                 (list '("loops" "fit_loop" "resumes_as") "fit-end"))
                           (lambda () (toy-loader 8))
                           #:template "malformed-window-~a" #:law "LO-13" #:phase "exception"))
