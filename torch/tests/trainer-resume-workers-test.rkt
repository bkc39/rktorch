#lang racket/base

(module+ test
  (require (only-in racket/list drop)
           (only-in racket/match match-define)
           rackunit
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in (submod "../data/workers.rkt" private) live-worker-count)
           (only-in "../main.rkt" generator-state manual-seed! ones zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt"
                    edit-at fit-resumed mid-epoch-file removed reshaping)
           (only-in "private/comparable.rkt" host-bytes)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args training-world world-callbacks
                    world-fingerprints world-generators world-train world-trainer world-val)
           (only-in "private/trainer-kit.rkt"
                    call-with-quiet-stderr failing-at warnings-matching))

  (match-define (cons (cons '#:accumulate-grad-batches _) unaccumulated-fit-args) fixture-fit-args)

  (define ((workers-world workers generator?) _dir)
    (training-world #:workers workers #:generator? generator?))

  (define splits
    `(("in epoch 0, after batch 5 of 8" 3 2 ,fixture-fit-args)
      ("in epoch 1, after batch 3 of 8" 6 3 ,fixture-fit-args)
      ("in epoch 0, after batch 6 of 8, past the prefetch's closing draw" 7 2
                                                                         ,unaccumulated-fit-args)
      ("in epoch 1, after batch 6 of 8, past the prefetch's closing draw" 15 3
                                                                         ,unaccumulated-fit-args)))

  (for* ([workers (in-list '(1 2))]
         [generator? (in-list '(#f #t))]
         [split (in-list splits)])
    (match-define (list where step total fit-args) split)
    (test-case (format "#631: a split ~a equals straight, #:workers ~a~a" where workers
                       (if generator? ", the loader's own #:generator" ""))
      (check-resume (workers-world workers generator?) #:split-step step #:total total
                    #:fit-args fit-args)
      (check-equal? (live-worker-count #:wait 5) 0 "a worker outlived the fits")))

  (define (loader-state w)
    (map (lambda (g) (host-bytes (generator-state g))) (world-generators w)))

  (define (fit-world! w #:max-steps [max-steps #f] #:callbacks [callbacks '()]
                      #:ckpt-path [ckpt-path #f])
    (call-with-quiet-stderr
     (lambda ()
       (fit (world-trainer w) (world-train w) #:val (world-val w) #:max-epochs 2
            #:max-steps max-steps #:logger #f #:accumulate-grad-batches 2
            #:callbacks (append (world-callbacks w) callbacks) #:ckpt-path ckpt-path))))

  (define (straight-world workers)
    (manual-seed! 0)
    (define w (training-world #:workers workers #:generator? #t))
    (fit-world! w)
    w)

  (test-case "#631: a resume with another #:workers leaves the loader's generator elsewhere"
    (with-temporary-directory (dir #:template "workers-~a")
      (define path (build-path dir "step-3.ckpt"))
      (manual-seed! 0)
      (fit-world! (training-world #:workers 1 #:generator? #t) #:max-steps 3
                  #:callbacks (list (lambda-callback
                                     #:on-train-batch-end
                                     (lambda (r . _)
                                       (when (= (run-global-step r) 3)
                                         (save-checkpoint! r path))))))
      (manual-seed! 12345)
      (define resumed (training-world #:workers 2 #:generator? #t))
      (fit-world! resumed #:ckpt-path path)
      (check-equal? (loader-state (straight-world 1)) (loader-state (straight-world 2)))
      (check-not-equal? (loader-state resumed) (loader-state (straight-world 2)))))

  (define (eight-rows workers #:collate [collate default-collate])
    (dataloader (tensor-dataset (zeros 8 2) (ones 8 1)) #:batch-size 2 #:workers workers
                #:collate collate))

  (define (workers-warnings path loader)
    (define-values (_r warnings) (fit-resumed path loader))
    (warnings-matching #rx"#:workers" warnings))

  (test-case "#631: a resume with another #:workers count warns once that it is not exact"
    (with-temporary-directory (dir #:template "count-~a")
      (for ([saved (in-list '(0 2 1 2))] [live (in-list '(2 0 2 2))])
        (define path (mid-epoch-file dir (format "~a-~a.ckpt" saved live)
                                     #:loader (eight-rows saved)))
        (check-equal? (hash-ref (hash-ref (hash-ref (read-checkpoint path) "loops") "fit_loop")
                                "num_training_workers")
                      saved)
        (check-equal? (workers-warnings path (eight-rows live))
                      (if (= saved live)
                          '()
                          (list (format (string-append
                                         "rktorch-train: fit: the checkpoint ~a was saved with a training loader"
                                         " of #:workers ~a, and this fit's has #:workers ~a; a"
                                         " loader's draws depend on its workers, so the resume is"
                                         " not exact")
                                        path saved live)))
                      (format "#:workers ~a, resumed with ~a" saved live)))))

  (test-case "#631: a file that does not record #:workers resumes, with one warning"
    (with-temporary-directory (dir #:template "unrecorded-~a")
      (define path
        (mid-epoch-file dir "unrecorded.ckpt" #:loader (eight-rows 2)
                        #:edits (list (reshaping "workers"
                                                 (edit-at '("loops" "fit_loop"
                                                            "num_training_workers")
                                                          removed)))))
      (define-values (r warnings) (fit-resumed path (eight-rows 2)))
      (check-equal? (run-global-step r) 4)
      (check-match (warnings-matching #rx"#:workers" warnings)
                   (list (regexp #rx"does not record its training loader's #:workers.*#:workers 2")))))

  (test-case "#631: an on-exception-checkpoint resume with workers trains the straight run's batches"
    (for ([workers (in-list '(1 2))])
      (with-temporary-directory (dir #:template "exception-~a")
        (define straight (straight-world workers))
        (manual-seed! 0)
        (check-exn #rx"planned failure"
                   (lambda ()
                     (fit-world! (training-world #:workers workers #:generator? #t)
                                 #:callbacks (list (failing-at 0 2)
                                                   (on-exception-checkpoint #:dirpath dir)))))
        (manual-seed! 12345)
        (define resumed (training-world #:workers workers #:generator? #t))
        (define r (fit-world! resumed #:ckpt-path (build-path dir "on_exception.ckpt")))
        (check-equal? (reverse (unbox (world-fingerprints resumed)))
                      (drop (reverse (unbox (world-fingerprints straight))) 2))
        (check-equal? (loader-state resumed) (loader-state straight))
        (check-equal? (run-global-step r) 8)
        (check-equal? (live-worker-count #:wait 5) 0))))

  (test-case "#631: a batch that raises during the replay leaves no worker running"
    (with-temporary-directory (dir #:template "replay-~a")
      (define path (mid-epoch-file dir "mid.ckpt" #:step 2 #:loader (eight-rows 2)))
      (define fetched 0)
      (define (failing-collate samples)
        (set! fetched (add1 fetched))
        (when (= fetched 2)
          (error 'collate "planned failure in the replay"))
        (default-collate samples))
      (check-exn #rx"planned failure in the replay"
                 (lambda () (fit-resumed path (eight-rows 2 #:collate failing-collate))))
      (check-equal? (live-worker-count #:wait 5) 0))))
