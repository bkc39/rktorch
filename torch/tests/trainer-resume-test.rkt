#lang racket/base

(module+ test
  (require rackunit
           "../train.rkt"
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args fixture-world training-world world
                    world-callbacks))

  (test-case "T3-L1: 2 epochs, resume, 2 more equals 4 straight"
    (check-resume fixture-world #:split '(2) #:total 4 #:fit-args fixture-fit-args))

  (test-case "T3-L2: 1+1+1+1 resumes equal 4 straight"
    (check-resume fixture-world #:split '(1 2 3) #:total 4 #:fit-args fixture-fit-args))

  (define epoch-loss-logger
    (lambda-callback #:on-train-batch-end
                     (lambda (r loss _extra . _batch)
                       (run-log! r 'epoch-loss loss #:on-step? #f #:on-epoch? #t))))

  (define ((train-epoch-monitor-world steps) dir)
    (define w (training-world dir))
    (struct-copy world w
                 [callbacks (append (world-callbacks w)
                                    (list epoch-loss-logger
                                          (model-checkpoint
                                           #:dirpath dir #:monitor 'epoch-loss #:save-top-k 2
                                           #:filename "{epoch}-{step}-{epoch-loss:.4f}"
                                           #:every-n-train-steps steps)))]))

  (define (best-saver dir)
    (model-checkpoint #:dirpath dir #:filename "split-{epoch}-{step}" #:monitor 'train-loss))

  (test-case "T3-L1: a resumed fit keeps the file it resumed from when it leaves the top k"
    (check-resume fixture-world #:split '(1) #:total 4 #:fit-args fixture-fit-args
                  #:saver best-saver #:keeps-resumed-from? #t))

  (test-case "T3-L1: a model-checkpoint monitoring a train-epoch metric resumes exactly"
    (for ([steps (list #f 3)])
      (check-resume (train-epoch-monitor-world steps) #:split '(2) #:total 4
                    #:fit-args fixture-fit-args))))
