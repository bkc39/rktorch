#lang racket/base

(module+ test
  (require (only-in "../main.rkt" device)
           (only-in "private/exception-kit.rkt"
                    check-exact config failing-after-draw failing-in-validation)
           (only-in "private/resume-harness.rkt" check-resume fixture-fit-args fixture-world
                    training-world)
           (only-in "private/switches.rkt" bounded-switches-test))

  (define (on-cuda . more)
    (append more (list (cons '#:device (device 'cuda))) fixture-fit-args))

  (define (generator-world dir)
    (fixture-world dir #:generator? #t))

  (bounded-switches-test "T3-L1g: the resume law on CUDA, with deterministic algorithms"
    #:seconds 540 #:on-cuda
    (check-resume generator-world #:split '(2) #:total 4 #:fit-args (on-cuda)))

  (bounded-switches-test "T3-L1g: a split mid-epoch in epoch 2 on CUDA equals straight"
    #:seconds 540 #:on-cuda
    (check-resume (lambda (_dir) (training-world #:generator? #t)) #:split-step 6 #:total 3
                  #:fit-args (on-cuda)))

  (bounded-switches-test "T3-L1g: a split mid-epoch under 16-mixed restores the grad scaler"
    #:seconds 540 #:on-cuda
    (check-resume generator-world #:split-step 3 #:total 4
                  #:fit-args (on-cuda '(#:precision . 16-mixed))))

  (for ([a (in-list '(1 2))])
    (bounded-switches-test
        (format "#668: a failure after the forward pass on CUDA, accumulating ~a" a)
      #:seconds 540 #:on-cuda
      (check-exact (config #:accumulate a #:device (device 'cuda)) "training"
                   (failing-after-draw 1 3)))
    (bounded-switches-test
        (format "#668: a failure in the validation loop at a window's end on CUDA, accumulating ~a" a)
      #:seconds 540 #:on-cuda
      (check-exact (config #:accumulate a #:val-check-interval 4 #:device (device 'cuda))
                   "validating"
                   (failing-in-validation 1)))))
