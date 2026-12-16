#lang racket/base

(module+ test
  (require (only-in racket/list range)
           (only-in racket/match match-define)
           rackunit
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in "../main.rkt" ones zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" check-malformed-refused removed Small)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr toy-loader))

  (define (planned!) (error 'planned "failure"))

  (define (loader-failing-at n)
    (define fetched 0)
    (dataloader (tensor-dataset (zeros 10 2) (ones 10 1)) #:batch-size 2
                #:collate (lambda (samples)
                            (when (= fetched n)
                              (planned!))
                            (set! fetched (add1 fetched))
                            (default-collate samples))))

  (define (batch-end-failure i)
    (lambda-callback #:on-train-batch-end (lambda (r . _)
                                            (when (= (run-batch-index r) i)
                                              (planned!)))))

  (define (validation-failure)
    (lambda-callback #:on-validation-batch-start (lambda _ (planned!))))

  (define (fit-small loader callbacks #:accumulate accumulate #:interval interval
                     #:ckpt-path [ckpt-path #f])
    (call-with-quiet-stderr
     (lambda ()
       (fit (Small) loader #:val (toy-loader 2) #:max-epochs 2 #:logger #f
            #:num-sanity-val-steps 0 #:val-check-interval interval
            #:accumulate-grad-batches accumulate #:callbacks callbacks #:ckpt-path ckpt-path))))

  (define (failed-then-resumed dir loader callbacks accumulate interval)
    (check-exn #rx"planned: failure"
               (lambda ()
                 (fit-small loader
                            (append callbacks (list (on-exception-checkpoint #:dirpath dir)))
                            #:accumulate accumulate #:interval interval)))
    (define trained '())
    (define r
      (fit-small (toy-loader 10)
                 (list (lambda-callback #:on-train-batch-start
                                        (lambda (r . _)
                                          (when (zero? (run-epoch r))
                                            (set! trained (cons (run-batch-index r) trained))))))
                 #:accumulate accumulate #:interval interval
                 #:ckpt-path (build-path dir "on_exception.ckpt")))
    (list (reverse trained) (run-global-step r)))

  (define failures
    `(("the first batch's fetch" ,(lambda () (loader-failing-at 0)) ,list #f (0 0))
      ("batch 1's fetch" ,(lambda () (loader-failing-at 1)) ,list #f (1 0))
      ("batch 2's fetch" ,(lambda () (loader-failing-at 2)) ,list #f (2 2))
      ("batch 2's fetch, after a validation" ,(lambda () (loader-failing-at 2)) ,list 2 (2 2))
      ("batch 3's fetch" ,(lambda () (loader-failing-at 3)) ,list #f (3 2))
      ("on-train-batch-end of batch 0" ,(lambda () (toy-loader 10))
                                       ,(lambda () (list (batch-end-failure 0))) #f (1 0))
      ("on-train-batch-end of batch 1" ,(lambda () (toy-loader 10))
                                       ,(lambda () (list (batch-end-failure 1))) #f (2 2))
      ("on-train-batch-end of the last batch" ,(lambda () (toy-loader 10))
                                              ,(lambda () (list (batch-end-failure 4))) #f (5 5))
      ("the validation after batch 1" ,(lambda () (toy-loader 10))
                                      ,(lambda () (list (validation-failure))) 2 (2 2))
      ("the validation at the epoch's end" ,(lambda () (toy-loader 10))
                                           ,(lambda () (list (validation-failure))) #f (5 5))))

  (for* ([failure (in-list failures)] [accumulate (in-list '(1 2))])
    (match-define (list name make-loader make-callbacks interval resumes-at) failure)
    (test-case (format "a failure in ~a, ~a-batch windows: no window steps twice" name accumulate)
      (with-temporary-directory (dir #:template "failure-~a")
        (check-equal? (failed-then-resumed dir (make-loader) (make-callbacks) accumulate interval)
                      (list (range (list-ref resumes-at (sub1 accumulate)) 5)
                            (* 2 (ceiling (/ 5 accumulate))))))))

  (check-malformed-refused (list (list '("loops" "fit_loop" "window_finished") removed)
                                 (list '("loops" "fit_loop" "window_finished") 1))
                           (lambda () (toy-loader 8))
                           #:template "malformed-window-~a" #:law "LO-13"))
