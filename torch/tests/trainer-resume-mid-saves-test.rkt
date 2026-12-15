#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../data/dataset.rkt" gen:dataset)
           (only-in "../data/loader.rkt" dataloader)
           (only-in "../main.rkt" ones zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names Small)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args training-world world world-callbacks)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings toy-loader))

  (define (step-saver dir)
    (model-checkpoint #:dirpath dir #:every-n-train-steps 3 #:save-top-k -1 #:save-last #t))

  (define (quietly thunk)
    (parameterize ([current-error-port (open-output-nowhere)])
      (thunk)))

  (define (fit-saving! dir accumulate #:max-steps [max-steps #f] #:ckpt-path [ckpt-path #f])
    (quietly
     (lambda ()
       (fit (Small) (toy-loader 16) #:max-epochs 1 #:max-steps max-steps #:logger #f
            #:accumulate-grad-batches accumulate #:ckpt-path ckpt-path
            #:callbacks (list (step-saver dir)))))
    (sort (directory-names dir) string<?))

  (for ([accumulate (in-list '(2 3))])
    (test-case (format (string-append "model-checkpoint resumed inside an epoch with ~a-batch"
                                      " windows does not save again at the step it saved at")
                       accumulate)
      (with-temporary-directory (root #:template "step-saved-~a")
        (define straight (fit-saving! (build-path root "straight") accumulate))
        (define split (build-path root "split"))
        (fit-saving! split accumulate #:max-steps 3)
        (define from (build-path split "epoch=0-step=3.ckpt"))
        (define last (build-path split "last.ckpt"))
        (define-values (from-bytes last-bytes) (values (file->bytes from) (file->bytes last)))
        (check-equal? (fit-saving! split accumulate #:ckpt-path from) straight)
        (check-equal? (file->bytes from) from-bytes "the file resumed from")
        (when (= accumulate 3)
          (check-equal? (file->bytes last) last-bytes "last.ckpt, with no later step to save")))))

  (define (last-saving-checkpoint #:every-n-train-steps [n #f])
    (lambda (dir)
      (model-checkpoint #:dirpath dir #:every-n-train-steps n #:save-top-k -1 #:save-last #t)))

  (test-case "a resume from the first step file of a #:save-last checkpoint overwrites last.ckpt"
    (check-resume (lambda (_dir) (training-world)) #:split-step 3 #:total 2
                  #:fit-args fixture-fit-args #:saver (last-saving-checkpoint #:every-n-train-steps 3)))

  (test-case "a resume from the first epoch file of a #:save-last checkpoint overwrites last.ckpt"
    (check-resume (lambda (_dir) (training-world)) #:split '(1) #:total 2
                  #:fit-args fixture-fit-args #:saver (last-saving-checkpoint)))

  (test-case "a resume from a step file whose last.ckpt was never written writes it"
    (with-temporary-directory (root #:template "unwritten-last-~a")
      (define (fit! dir #:max-steps [max-steps #f] #:ckpt-path [ckpt-path #f])
        (quietly
         (lambda ()
           (fit (Small) (toy-loader 16) #:max-epochs 2 #:max-steps max-steps #:logger #f
                #:accumulate-grad-batches 2 #:ckpt-path ckpt-path
                #:callbacks (list ((last-saving-checkpoint #:every-n-train-steps 3) dir)))))
        (sort (directory-names dir) string<?))
      (define straight (fit! (build-path root "straight")))
      (define split (build-path root "split"))
      (fit! split #:max-steps 3)
      (delete-file (build-path split "last.ckpt"))
      (check-equal? (fit! split #:ckpt-path (build-path split "epoch=0-step=3.ckpt")) straight)))

  (define (deferring-world dir)
    (define w (training-world))
    (struct-copy world w
                 [callbacks (append (world-callbacks w)
                                    (list (model-checkpoint #:dirpath dir #:monitor 'val-loss
                                                            #:every-n-train-steps 3
                                                            #:save-top-k -1)))]))

  (test-case "a step save waiting for validation end survives a split before the validation"
    (check-resume deferring-world #:split-step 3 #:total 2
                  #:fit-args '((#:val-check-interval . 4) (#:num-sanity-val-steps . 0))))

  (struct flaky (armed)
    #:methods gen:dataset
    [(define (dataset-length _d) 10)
     (define (dataset-ref d _i)
       (when (unbox (flaky-armed d))
         (set-box! (flaky-armed d) #f)
         (error 'dataset "transient read failure"))
       (values (zeros 2) (ones 1)))])

  (test-case "a failure while replaying the epoch leaves the file being resumed from untouched"
    (with-temporary-directory (dir #:template "replay-failure-~a")
      (define armed (box #f))
      (define (loader) (dataloader (flaky armed) #:batch-size 2))
      (define failing
        (lambda-callback #:on-train-batch-start
                         (lambda (r . _)
                           (when (equal? (list (run-epoch r) (run-batch-index r)) '(0 3))
                             (error 'fit "planned failure")))))
      (define (fit-from! ckpt-path callbacks)
        (quietly
         (lambda ()
           (fit (Small) (loader) #:max-epochs 2 #:logger #f #:accumulate-grad-batches 2
                #:ckpt-path ckpt-path
                #:callbacks (append callbacks (list (on-exception-checkpoint #:dirpath dir)))))))
      (check-exn #rx"planned failure" (lambda () (fit-from! #f (list failing))))
      (define path (build-path dir "on_exception.ckpt"))
      (define saved (file->bytes path))
      (set-box! armed #t)
      (define-values (_r warnings)
        (call-with-logged-warnings
         (lambda ()
           (check-exn #rx"transient read failure" (lambda () (fit-from! path '()))))))
      (check-false (unbox armed) "the dataset raised during the replay")
      (check-equal? (file->bytes path) saved)
      (check-match warnings (list _ ... (regexp #rx"failed before .* was fully restored") _ ...))
      (define starts (box '()))
      (fit-from! path (list (lambda-callback
                             #:on-train-batch-start
                             (lambda (r . _)
                               (set-box! starts (cons (run-batch-index r) (unbox starts)))))))
      (check-equal? (reverse (unbox starts)) '(2 3 4 0 1 2 3 4)))))
