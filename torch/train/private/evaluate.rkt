#lang racket/base

(require (only-in racket/match match-define)
         (only-in (submod "../../data/loader.rkt" private) with-traversal)
         (only-in "../../foreign.rkt" with-no-grad)
         (only-in "../../nn/mode.rkt" call-with-eval-mode)
         (only-in "averaging.rkt" swap-average-out!)
         (only-in "book.rkt" epoch-end-reached!)
         (only-in "dispatch.rkt"
                  call-hooks call-trainer forget-batch-size! logged-attempt note-batch-size!
                  publish-epoch! publish-steps! transfer)
         (only-in "hooks.rkt" loop-hook-names)
         (only-in "precision.rkt" call-in-precision)
         (only-in "state.rkt"
                  resume-as! run-batches-stepped run-book run-current-stage run-device
                  run-eval-batches run-resumes-as run-trainer set-run-batch-index!
                  set-run-current-stage! set-run-eval-batches! with-unbroken-change))

(provide evaluate)

(define stage-loops
  #hasheq((sanity-check . validation) (validate . validation) (test . test) (predict . predict)))

(define (eval-batch! r i stage step batch-start batch-end values-in)
  (note-batch-size! r values-in)
  (apply call-hooks r batch-start values-in)
  (define out (call-in-precision r (lambda () (apply call-trainer r step values-in))))
  (apply call-hooks r batch-end out values-in)
  (forget-batch-size! r)
  (unless (eq? stage 'sanity-check)
    (publish-steps! r 'eval (+ (run-eval-batches r) i)))
  out)

(define (eval-batches! r loader count stage step batch-start batch-end #:keep-outputs? keep?)
  (define (run-batch! i batch)
    (set-run-batch-index! r i)
    (eval-batch! r i stage step batch-start batch-end (transfer r (run-device r) (batch i))))
  (with-traversal ([_ batch] loader)
    (if keep?
        (for/list ([i (in-range count)])
          (run-batch! i batch))
        (for ([i (in-range count)])
          (run-batch! i batch)))))

(define (note-loop-finished! r stage count)
  (with-unbroken-change loop-finishing r
    (unless (eq? stage 'sanity-check)
      (set-run-eval-batches! r (+ (run-eval-batches r) count)))
    (when (equal? (run-resumes-as r) "batch-end")
      (resume-as! r "validation-end"))))

(define (evaluate r loader count stage #:keep-outputs? [keep? #f])
  (match-define (list start epoch-start batch-start step batch-end epoch-end end)
    (loop-hook-names (hash-ref stage-loops stage)))
  (define outer (run-current-stage r))
  (dynamic-wind
   (lambda () (set-run-current-stage! r stage))
   (lambda ()
     (call-with-eval-mode
      (run-trainer r)
      (lambda ()
        (with-no-grad
          (call-hooks r start)
          (call-hooks r epoch-start)
          (define outputs
            (eval-batches! r loader count stage step batch-start batch-end #:keep-outputs? keep?))
          (set-run-batch-index! r #f)
          (epoch-end-reached! (run-book r) 'eval)
          (call-hooks r epoch-end)
          (publish-epoch! r 'eval (run-batches-stepped r))
          (note-loop-finished! r stage count)
          (call-hooks r end)
          outputs))))
   (lambda ()
     (set-run-current-stage! r outer)
     (logged-attempt 'swap-average-out! (lambda () (swap-average-out! r))))))
