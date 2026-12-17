#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args fixture-world training-world))

  (test-case "T3-L3: a split at step 3, mid-epoch, equals straight"
    (check-resume fixture-world #:split-step 3 #:total 4 #:fit-args fixture-fit-args))

  (test-case "T3-L3: a split at a validation-end save equals straight"
    (check-resume fixture-world #:split '(2) #:total 4
                  #:fit-args (cons '(#:check-val-every-n-epoch . 2) fixture-fit-args)))

  (define (unmonitored-world _dir) (training-world))

  (test-case "T3-L3: a batch-end save at a batch where validation is due equals straight"
    (check-resume unmonitored-world #:split-step 2 #:total 2
                  #:fit-args (cons '(#:val-check-interval . 4) fixture-fit-args)))

  (match-define (cons (cons '#:accumulate-grad-batches _) unaccumulated-fit-args) fixture-fit-args)

  (for ([accumulate (in-list '(2 3))] [step (in-list '(4 3))])
    (test-case (format "T3-L3: a save at the epoch's last batch, ~a-batch windows, equals straight"
                       accumulate)
      (check-resume unmonitored-world #:split-step step #:total 2
                    #:fit-args (cons (cons '#:accumulate-grad-batches accumulate)
                                     unaccumulated-fit-args)))))
