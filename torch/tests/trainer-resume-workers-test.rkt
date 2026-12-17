#lang racket/base

(module+ test
  (require (only-in racket/list drop)
           (only-in racket/match == match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in (submod "../data/workers.rkt" private) live-worker-count)
           (only-in "../main.rkt" + generator-state manual-seed! ones rand-like zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/saved-tree.rkt" fit-loop)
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
    (list (list "in epoch 0, after batch 5 of 8" 3 2 fixture-fit-args)
          (list "in epoch 1, after batch 3 of 8" 6 3 fixture-fit-args)
          (list "in epoch 0, after batch 6 of 8, past the prefetch's closing draw" 7 2
                unaccumulated-fit-args)
          (list "in epoch 1, after batch 6 of 8, past the prefetch's closing draw" 15 3
                unaccumulated-fit-args)))

  (for* ([workers (in-list '(1 2))]
         [generator? (in-list '(#f #t))]
         [split (in-list splits)])
    (match-define (list where step total fit-args) split)
    (test-case (format "#631: a split ~a equals straight, #:workers ~a~a" where workers
                       (if generator? ", the loader's own #:generator" ""))
      (check-resume (workers-world workers generator?) #:split-step step #:total total
                    #:fit-args fit-args)
      (check-equal? (live-worker-count #:wait 5) 0 "a worker outlived the fits")))

  (define (jittering-collate samples)
    (define-values (x y index) (default-collate samples))
    (values (+ x (rand-like x)) y index))

  (for ([workers (in-list '(1 2))])
    (test-case (format "#631: a #:collate that draws draws the same again, #:workers ~a" workers)
      (check-resume (lambda (_dir) (training-world #:workers workers #:collate jittering-collate))
                    #:split-step 3 #:total 2 #:fit-args fixture-fit-args)))

  (define (loader-state w)
    (map (lambda (g) (host-bytes (generator-state g))) (world-generators w)))

  (define (seeded-world seed workers)
    (manual-seed! seed)
    (training-world #:workers workers #:generator? #t))

  (define (fit-world! w #:max-steps [max-steps #f] #:callbacks [callbacks '()]
                      #:ckpt-path [ckpt-path #f])
    (call-with-quiet-stderr
     (lambda ()
       (fit (world-trainer w) (world-train w) #:val (world-val w) #:max-epochs 2
            #:max-steps max-steps #:logger #f #:accumulate-grad-batches 2
            #:callbacks (append (world-callbacks w) callbacks) #:ckpt-path ckpt-path))))

  (define (straight-world workers)
    (define w (seeded-world 0 workers))
    (fit-world! w)
    w)

  (test-case "#631: a resume with another #:workers leaves the loader's generator elsewhere"
    (with-temporary-directory (dir #:template "workers-~a")
      (define path (build-path dir "step-3.ckpt"))
      (fit-world! (seeded-world 0 1) #:max-steps 3
                  #:callbacks (list (lambda-callback
                                     #:on-train-batch-end
                                     (lambda (r . _)
                                       (when (= (run-global-step r) 3)
                                         (save-checkpoint! r path))))))
      (define resumed (seeded-world 12345 2))
      (fit-world! resumed #:ckpt-path path)
      (check-equal? (loader-state (straight-world 1)) (loader-state (straight-world 2)))
      (check-not-equal? (loader-state resumed) (loader-state (straight-world 2)))))

  (define (eight-rows workers [prefetch 2] #:collate [collate default-collate])
    (define rows (tensor-dataset (zeros 8 2) (ones 8 1)))
    (if (zero? workers)
        (dataloader rows #:batch-size 2 #:collate collate)
        (dataloader rows #:batch-size 2 #:workers workers #:prefetch prefetch #:collate collate)))

  (define pool-cases
    (list (list '(0 2) '(2 2) "#:workers 0, not #:workers 2 and #:prefetch 2")
          (list '(2 2) '(0 2) "#:workers 2 and #:prefetch 2, not #:workers 0")
          (list '(1 2) '(2 2) "#:workers 1 and #:prefetch 2, not #:workers 2 and #:prefetch 2")
          (list '(1 2) '(1 4) "#:workers 1 and #:prefetch 2, not #:workers 1 and #:prefetch 4")
          (list '(2 2) '(2 1) "#:workers 2 and #:prefetch 2, not #:workers 2 and #:prefetch 1")
          (list '(2 2) '(2 2) #f)
          (list '(0 2) '(0 2) #f)))

  (test-case "#631: another #:workers or #:prefetch warns once that the resume may not be exact"
    (with-temporary-directory (dir #:template "pool-~a")
      (for ([pool-case (in-list pool-cases)] [i (in-naturals)])
        (match-define (list (and saved (list workers prefetch)) live expected) pool-case)
        (define path (mid-epoch-file dir (format "case-~a.ckpt" i)
                                     #:loader (apply eight-rows saved)))
        (define-values (_r warnings) (fit-resumed path (apply eight-rows live)))
        (with-check-info (['saved saved] ['resumed live])
          (check-match (~> (read-checkpoint path) fit-loop (hash-ref "training_loader"))
                       (hash-table ("workers" (== workers)) ("prefetch" (== prefetch))))
          (if expected
              (check-match (warnings-matching #rx"#:workers" warnings)
                           (list (and (regexp (regexp-quote (path->string path)))
                                      (regexp (regexp-quote expected))
                                      (regexp #rx"so the resume may not be exact$"))))
              (check-equal? (warnings-matching #rx"#:workers" warnings) '()))))))

  (test-case "#631: a file that does not record its loader's #:workers resumes, with one warning"
    (with-temporary-directory (dir #:template "unrecorded-~a")
      (define unrecorded
        (reshaping "pool" (edit-at '("loops" "fit_loop" "training_loader") removed)))
      (define path
        (mid-epoch-file dir "unrecorded.ckpt" #:loader (eight-rows 2) #:edits (list unrecorded)))
      (define-values (r warnings) (fit-resumed path (eight-rows 2)))
      (check-equal? (run-global-step r) 4)
      (check-match (warnings-matching #rx"#:workers" warnings)
                   (list (regexp #rx"does not record .* were #:workers 2 and #:prefetch 2$")))))

  (test-case "#631: an on-exception checkpoint at batch 2 of 8, short of the epoch's end, is exact"
    (for ([workers (in-list '(1 2))])
      (with-temporary-directory (dir #:template "exception-~a")
        (define straight (straight-world workers))
        (check-exn #rx"planned failure"
                   (lambda ()
                     (fit-world! (seeded-world 0 workers)
                                 #:callbacks (list (failing-at 0 2)
                                                   (on-exception-checkpoint #:dirpath dir)))))
        (define resumed (seeded-world 12345 workers))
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
