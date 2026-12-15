#lang racket/base

(module+ test
  (require rackunit
           syntax/parse/define
           (only-in "../main.rkt" cuda-available? device use-deterministic-algorithms!)
           (only-in "private/resume-harness.rkt" check-resume fixture-fit-args fixture-world
                    training-world)
           (only-in "private/switches.rkt" within/switches-restored))

  (define (on-cuda . more)
    (append more (list (cons '#:device (device 'cuda))) fixture-fit-args))

  (define (generator-world dir)
    (fixture-world dir #:generator? #t))

  (define-syntax-parse-rule (cuda-test-case name:expr body:expr ...+)
    (test-case name
      (cond
        [(not (cuda-available?)) (displayln "skipped: no CUDA device")]
        [else
         (within/switches-restored
          540
          (lambda ()
            (use-deterministic-algorithms! #t)
            body ...))])))

  (cuda-test-case "T3-L1g: the resume law on CUDA, with deterministic algorithms"
    (check-resume generator-world #:split '(2) #:total 4 #:fit-args (on-cuda)))

  (cuda-test-case "T3-L1g: a split mid-epoch in epoch 1 on CUDA equals straight"
    (check-resume (lambda (_dir) (training-world #:generator? #t)) #:split-step 6 #:total 3
                  #:fit-args (on-cuda)))

  (cuda-test-case "T3-L1g: a split mid-epoch under 16-mixed restores the grad scaler"
    (check-resume generator-world #:split-step 3 #:total 4
                  #:fit-args (on-cuda '(#:precision . 16-mixed)))))
