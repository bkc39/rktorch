#lang racket/base

(module+ test
  (require (only-in racket/list remove-duplicates)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../nn.rkt" BatchNorm1d LayerNorm)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt"
                    Averaged batches-per-epoch fitted outcome raising-at saving seeded weights-of)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/exception-kit.rkt" breaking-at)
           (only-in "private/race-harness.rkt" with-race-hook)
           (only-in "private/trainer-kit.rkt" failing-at))

  (define (averaging #:every [every 1])
    (ema-weight-averaging #:decay (lambda (step) (/ (add1 step) (+ step 10.0)))
                          #:update-every-n-steps every #:update-starting-at-step 2))

  (define (averaged-fit callbacks #:epochs [epochs 3] #:accumulate [a 1] #:interval [interval #f]
                        #:every [every 1] #:seed [seed 0] #:ckpt-path [path #f]
                        #:norm [norm BatchNorm1d])
    (fitted (seeded (lambda () (Averaged #:norm norm)) #:seed seed)
            (callbacks (averaging #:every every))
            #:epochs epochs #:accumulate a #:interval interval #:seed seed #:ckpt-path path))

  (define (check-same resumed straight what)
    (for ([(key value) (in-hash (outcome straight))])
      (check-equal? (hash-ref resumed key) value (format "~a: ~a" what key))))

  (define (check-resumes what path #:accumulate [a 1] #:interval [interval #f] #:every [every 1]
                          #:norm [norm BatchNorm1d])
    (define (go path seed)
      (averaged-fit list #:accumulate a #:interval interval #:every every #:seed seed
                    #:ckpt-path path #:norm norm))
    (check-same (outcome (go path 777)) (go #f 0) what))

  (define shapes '((1 #f 1) (1 2 1) (4 2 1) (4 #f 1) (1 #f 3) (3 3 2)))

  (define ((before saver) average)
    (list saver average))
  (define ((after saver) average)
    (list average saver))

  (define (window-end? batch a)
    (or (not batch) (= batch (sub1 batches-per-epoch)) (~> (add1 batch) (modulo a) zero?)))

  (for ([shape (in-list shapes)])
    (match-define (list a interval every) shape)
    (define what (format "accumulating ~a, validating every ~a, averaging every ~a"
                         a interval every))
    (define norm (if (= a 1) BatchNorm1d LayerNorm))
    (test-case (format "E6: a fit resumed from a save in a hook, ~a" what)
      (for* ([hook+batch (in-list `((#:on-train-epoch-end #f) (#:on-train-batch-end 0)
                                    (#:on-train-batch-end 1) (#:on-train-batch-end 3)
                                    (#:on-train-batch-end 5) (#:on-validation-end #f)))]
             [beside (in-list (list before after))]
             #:when (window-end? (cadr hook+batch) a))
        (with-temporary-directory (dir #:template "averaged-~a")
          (define path (build-path dir "saved.ckpt"))
          (match-define (list hook batch) hook+batch)
          (define saver (saving hook path #:batch batch))
          (~> (beside saver)
              (averaged-fit #:accumulate a #:interval interval #:every every #:norm norm)
              void)
          (check-resumes (format "~a ~a, ~a, ~a" hook batch (object-name beside) what) path
                         #:accumulate a #:interval interval #:every every #:norm norm))))
    (test-case (format "E6: a fit resumed from a save on an exception, ~a" what)
      (for* ([hook+batch (in-list '((#:on-before-backward 2) (#:on-train-batch-end 1)
                                    (#:on-train-batch-end 5) (#:on-before-optimizer-step 5)
                                    (#:on-validation-start 5) (#:on-validation-batch-end 0)
                                    (#:on-validation-end #f)))]
             [beside (in-list (list before after))])
        (with-temporary-directory (dir #:template "averaged-~a")
          (match-define (list hook batch) hook+batch)
          (define failing (failing-at 1 batch #:hook hook))
          (define keep (on-exception-checkpoint #:dirpath dir))
          (define path (build-path dir "on_exception.ckpt"))
          (define (fit-and-fail)
            (averaged-fit (lambda (average) (append ((beside failing) average) (list keep)))
                          #:accumulate a #:interval interval #:every every #:norm LayerNorm))
          (define where (format "failing in ~a ~a, ~a, ~a" hook batch (object-name beside) what))
          (check-exn #rx"planned failure" fit-and-fail where)
          (check-resumes where path #:accumulate a #:interval interval #:every every
                         #:norm LayerNorm)))))

  (test-case "E6: a fit continued from the file of a finished one"
    (for ([a (in-list '(1 4))])
      (with-temporary-directory (dir #:template "averaged-~a")
        (define path (build-path dir "saved.ckpt"))
        (save-checkpoint! (averaged-fit list #:epochs 2 #:accumulate a) path)
        (check-resumes (format "accumulating ~a" a) path #:accumulate a))))

  (test-case "a finished fit resumed from its file ends on the average again"
    (for ([a (in-list '(1 4))])
      (with-temporary-directory (dir #:template "averaged-~a")
        (define path (build-path dir "saved.ckpt"))
        (define finished (averaged-fit list #:accumulate a))
        (save-checkpoint! finished path)
        (define at-fit-end #f)
        (define (ended r) (set! at-fit-end (~> r run-trainer weights-of)))
        (define again
          (~> (lambda-callback #:on-fit-end ended)
              after
              (averaged-fit #:accumulate a #:seed 777 #:ckpt-path path)))
        (check-same (outcome again) finished (format "accumulating ~a" a))
        (check-equal? at-fit-end (~> finished run-trainer weights-of)))))

  (test-case "E6: model-checkpoint's own saves resume, the last one and the best"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define saver (model-checkpoint #:dirpath dir #:monitor 'val-loss #:save-last #t
                                      #:save-top-k -1))
      (~> (after saver) (averaged-fit #:epochs 2 #:interval 2) void)
      (define paths (for/list ([p (in-directory dir)]) p))
      (check-true (> (length paths) 2))
      (for ([path (in-list paths)])
        (check-resumes (path->string path) path #:interval 2))))

  (test-case "E6: a checkpoint without an average starts one, from the saved step"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define path (build-path dir "saved.ckpt"))
      (void (fitted (seeded Averaged) (list (saving '#:on-train-epoch-end path #:at 0))))
      (define average (ema-weight-averaging #:decay 0.5))
      (define r (fitted (seeded Averaged) (list average) #:ckpt-path path))
      (check-equal? (ema-weight-averaging-n-averaged average) (* 2 batches-per-epoch))
      (check-equal? (hash-ref (outcome r) "current_model_state")
                    (~> (seeded Averaged) (fitted '()) run-trainer weights-of))))

  (test-case "E6: a fit without the callback goes on from the average"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define path (build-path dir "saved.ckpt"))
      (~> (saving '#:on-train-epoch-end path) after averaged-fit void)
      (define loaded #f)
      (define (note r . _)
        (set! loaded (or loaded (~> r run-trainer weights-of))))
      (void (fitted (seeded Averaged) (list (lambda-callback #:on-train-start note))
                    #:ckpt-path path))
      (check-equal? loaded (~> path read-checkpoint (hash-ref "state_dict") comparable))))

  (define tensors-swapped 9)

  (define (check-after-break point occurrence #:hook hook #:batch batch #:interval [interval #f])
    (define what (format "break ~a of ~a" occurrence point))
    (with-temporary-directory (dir #:template "averaged-~a")
      (define-values (break-here! arming) (breaking-at point occurrence 1 batch #:hook hook))
      (define tr (seeded Averaged))
      (define broken?
        (with-race-hook break-here!
          (with-handlers ([exn:break? (lambda (_e) #t)])
            (fitted tr (list (averaging) arming (on-exception-checkpoint #:dirpath dir))
                    #:interval interval)
            #f)))
      (check-true broken? what)
      (define path (build-path dir "on_exception.ckpt"))
      (check-equal? (weights-of tr)
                    (~> path read-checkpoint (hash-ref "current_model_state") comparable)
                    what)
      (check-resumes what path #:interval interval)))

  (test-case "a break inside the swap: the training weights are back and the fit resumes exactly"
    (for ([interval (in-list '(#f 2))] [batch (in-list '(5 1))])
      (for ([occurrence (in-list (list 0 1 8 9 17))])
        (check-after-break 'weight-swapped occurrence #:hook '#:on-train-batch-end
                           #:batch batch #:interval interval))
      (for ([occurrence (in-range 5)])
        (check-after-break 'weight-swapping occurrence #:hook '#:on-train-batch-end
                           #:batch batch #:interval interval))))

  (test-case "a break inside an update of the average is neither lost nor counted twice"
    (for* ([occurrence (in-range 3)]
           [batch (in-list '(1 2 5))])
      (check-after-break 'weight-averaging occurrence #:hook '#:on-before-optimizer-step
                         #:batch batch)))

  (test-case "a raise at any tensor of a swap, in, out or the last, leaves both sets of weights"
    (define straight (outcome (averaged-fit list #:epochs 2)))
    (define raw (hash-ref straight "current_model_state"))
    (with-temporary-directory (dir #:template "averaged-~a")
      (for* ([point (in-list '(weight-swapped weight-kept))]
             [occurrence (in-range (* 3 tensors-swapped))])
        (define path (build-path dir (format "~a-~a.ckpt" point occurrence)))
        (define saver (lambda-callback #:on-exception (lambda (r _e) (save-checkpoint! r path))))
        (define-values (raise-here! arming) (raising-at point occurrence))
        (define tr (seeded Averaged))
        (with-check-info (['point point] ['occurrence occurrence])
          (with-race-hook raise-here!
            (check-exn #rx"planned failure in the swap"
                       (lambda () (fitted tr (list saver (averaging) arming) #:epochs 2))))
          (check-equal? (weights-of tr) raw)
          (define saved (read-checkpoint path))
          (for ([key (in-list '("state_dict" "current_model_state"))])
            (check-equal? (comparable (hash-ref saved key)) (hash-ref straight key) key))))))

  (test-case "breaks stay enabled while validation runs on the average"
    (define enabled '())
    (define (note . _) (set! enabled (cons (break-enabled) enabled)))
    (~> (lambda-callback #:on-validation-batch-end note #:on-validation-end note)
        after
        averaged-fit
        void)
    (check-equal? (remove-duplicates enabled) '(#t))))
