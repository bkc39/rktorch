#lang racket/base

(module+ test
  (require (only-in racket/list remove-duplicates)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" ones tensor->list zeros)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt"
                    check-malformed-refused check-refused-before-any-hook fit-resumed
                    mid-epoch-file removed Small step-saving-callback)
           (only-in "private/resume-harness.rkt"
                    check-resume every-epoch-saver fixture-fit-args fixture-world world
                    world-callbacks)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr failing-at toy-loader
                    warnings-matching))

  (match-define (cons (cons '#:accumulate-grad-batches _) unaccumulated-fit-args) fixture-fit-args)

  (define ((with-callback make-world cb-of) dir)
    (define w (make-world dir))
    (struct-copy world w [callbacks (cons (cb-of w) (world-callbacks w))]))

  (test-case "LO-13: an accumulation factor set in on-train-epoch-start survives the split"
    (check-resume (with-callback fixture-world
                                 (lambda (_w) (gradient-accumulation-scheduler (hasheqv 0 2 1 3))))
                  #:split-step 3 #:total 3 #:fit-args unaccumulated-fit-args))

  (test-case "LO-13: a save inside a resumed epoch carries that epoch's start"
    (check-resume fixture-world #:split-step '(1 3) #:total 2 #:fit-args fixture-fit-args))

  (test-case "LO-13: a validation-end save in the middle of the epoch equals straight"
    (check-resume fixture-world #:split-step 2 #:total 2 #:saver every-epoch-saver
                  #:fit-args (cons '(#:val-check-interval . 4) fixture-fit-args)))

  (test-case "T3-L24, LO-13: 'last resumes a model-checkpoint step file mid-epoch"
    (check-resume fixture-world #:split-step 3 #:total 2 #:fit-args fixture-fit-args
                  #:saver (lambda (dir)
                            (model-checkpoint #:dirpath dir #:filename "split-{epoch}-{step}"
                                              #:every-n-train-steps 3 #:save-top-k -1
                                              #:save-last #t))
                  #:resume-path (lambda (_saver _r _dir) 'last)))

  (define (batch-starts)
    (define seen (box '()))
    (values seen
            (lambda-callback #:on-train-batch-start
                             (lambda (r . _)
                               (set-box! seen (cons (list (run-epoch r) (run-batch-index r))
                                                    (unbox seen)))))))

  (test-case "an exception file resumes at the first batch of the failed window"
    (with-temporary-directory (dir #:template "exception-~a")
      (check-exn #rx"planned failure"
                 (lambda ()
                   (fit (Small) (toy-loader 10) #:max-epochs 2 #:logger #f
                        #:accumulate-grad-batches 2
                        #:callbacks (list (failing-at 0 3)
                                          (on-exception-checkpoint #:dirpath dir)))))
      (define path (build-path dir "on_exception.ckpt"))
      (check-equal? (~> (read-checkpoint path) (hash-ref "loops") (hash-ref "fit_loop")
                        (hash-ref "batch_index"))
                    3)
      (define-values (seen recorder) (batch-starts))
      (fit-resumed path (toy-loader 10) #:callbacks (list recorder))
      (check-equal? (reverse (unbox seen)) '((0 2) (0 3) (0 4) (1 0) (1 1) (1 2) (1 3) (1 4)))))

  (test-case "an exception file saved outside a training batch is refused before any hook"
    (with-temporary-directory (dir #:template "outside-~a")
      (define failing (lambda-callback #:on-train-epoch-end (lambda (_r) (error 'fit "planned"))))
      (check-exn #rx"planned"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                        #:callbacks (list failing (on-exception-checkpoint #:dirpath dir)))))
      (check-refused-before-any-hook #rx"outside a training batch"
                                     (build-path dir "on_exception.ckpt")
                                     (toy-loader 4) "an exception file from on-train-epoch-end")))

  (test-case "the saved accumulation factor holds for the resumed epoch only"
    (with-temporary-directory (dir #:template "factor-~a")
      (define path (mid-epoch-file dir "factor.ckpt"))
      (define factors (box '()))
      (fit-resumed path (toy-loader 8) #:accumulate 3
                   #:callbacks (list (lambda-callback
                                      #:on-train-batch-start
                                      (lambda (r . _)
                                        (define seen
                                          (list (run-epoch r) (run-accumulate-grad-batches r)))
                                        (set-box! factors (cons seen (unbox factors)))))))
      (check-equal? (remove-duplicates (reverse (unbox factors))) '((0 2) (1 3)))))

  (test-case "a mid-epoch file is refused before any hook when the epoch has another batch count"
    (with-temporary-directory (dir #:template "count-~a")
      (define path (mid-epoch-file dir "count.ckpt"))
      (check-refused-before-any-hook #rx"another number of training batches.*saved batches: 4"
                                     path (toy-loader 6) "a shorter loader")
      (check-refused-before-any-hook #rx"another number of training batches"
                                     path
                                     (dataloader (tensor-dataset (zeros 16 2) (ones 16 1))
                                                 #:batch-size 2)
                                     "a longer loader")))

  (define malformed-mid-epoch-entries
    (list (list '("loops" "fit_loop" "batch_index") 4)
          (list '("loops" "fit_loop" "batch_index") "1")
          (list '("loops" "fit_loop" "epoch_start_rng") removed)
          (list '("loops" "fit_loop" "epoch_start_rng") 1)
          (list '("loops" "fit_loop" "epoch_start_rng" "cpu") (zeros 3))
          (list '("loops" "fit_loop" "epoch_start_rng" "racket") '(0 0 0 0 0 0))
          (list '("loops" "fit_loop" "accumulate_grad_batches") 0)
          (list '("loops" "fit_loop" "num_training_batches") removed)
          (list '("loops" "fit_loop" "training_loader") #f)
          (list '("loops" "fit_loop" "training_loader") 2)
          (list '("loops" "fit_loop" "training_loader" "workers") -1)
          (list '("loops" "fit_loop" "training_loader" "workers") "2")
          (list '("loops" "fit_loop" "training_loader" "prefetch") removed)
          (list '("loops" "fit_loop" "training_loader" "prefetch") 0)
          (list '("loops" "fit_loop" "skip_window") removed)
          (list '("loops" "fit_loop" "skip_window") 1)
          (list '("loops" "fit_loop" "stepped") removed)
          (list '("loops" "fit_loop" "stepped") "yes")))

  (check-malformed-refused malformed-mid-epoch-entries (lambda () (toy-loader 8))
                           #:template "malformed-mid-~a" #:law "LO-13")

  (define (accumulation-warnings warnings)
    (warnings-matching #rx"inside a gradient-accumulation window" warnings))

  (test-case "a save inside an accumulation window warns at resume; one at its end does not"
    (with-temporary-directory (dir #:template "window-~a")
      (define inside (build-path dir "inside.ckpt"))
      (void (fit (Small) (toy-loader 8) #:max-epochs 1 #:logger #f #:accumulate-grad-batches 2
                 #:callbacks (list (lambda-callback
                                    #:on-train-batch-end
                                    (lambda (r . _)
                                      (when (= (run-batch-index r) 2)
                                        (save-checkpoint! r inside)))))))
      (define window-end (mid-epoch-file dir "end.ckpt"))
      (define-values (_r warnings) (fit-resumed inside (toy-loader 8)))
      (check-match (accumulation-warnings warnings) (list (regexp #rx"after batch 2")))
      (define-values (_r* quiet) (fit-resumed window-end (toy-loader 8)))
      (check-equal? (accumulation-warnings quiet) '())))

  (define skipped-batch 2)

  (define (skip-first-epoch-step)
    (lambda-callback #:on-train-batch-start
                     (lambda (r . _)
                       (when (and (zero? (run-epoch r)) (= (run-batch-index r) skipped-batch))
                         (skip-step! r)))))

  (define (batch-end-saver path)
    (lambda-callback #:on-train-batch-end
                     (lambda (r . _)
                       (when (and (zero? (run-epoch r)) (= (run-batch-index r) skipped-batch))
                         (save-checkpoint! r path)))))

  (define (validation-end-saver path)
    (define loops (box 0))
    (lambda-callback #:on-validation-end
                     (lambda (r)
                       (when (= (unbox loops) skipped-batch)
                         (save-checkpoint! r path))
                       (set-box! loops (add1 (unbox loops))))))

  (for ([saver (in-list (list batch-end-saver validation-end-saver))]
        [where (in-list '("batch" "validation"))])
    (test-case (format "a skip-step! before a ~a-end save still drops the resumed window's step" where)
      (with-temporary-directory (dir #:template "skipped-~a")
        (define path (build-path dir "skipped.ckpt"))
        (define (fit-small callbacks #:ckpt-path [ckpt-path #f])
          (call-with-logged-warnings
           (lambda ()
             (define r
               (fit (Small) (toy-loader 8) #:val (toy-loader 4) #:max-epochs 2 #:logger #f
                    #:accumulate-grad-batches 2 #:val-check-interval 1 #:num-sanity-val-steps 0
                    #:callbacks callbacks #:ckpt-path ckpt-path))
             (cons (run-global-step r) (map tensor->list (parameters (run-trainer r)))))))
        (define-values (straight _) (fit-small (list (skip-first-epoch-step) (saver path))))
        (define-values (resumed warnings) (fit-small '() #:ckpt-path path))
        (check-equal? resumed straight)
        (check-match (accumulation-warnings warnings)
                     (list (regexp #rx"takes no step.*a hook that reads gradients"))))))

  (define-trainer (Manual)
    #:automatic-optimization? #f
    (define-field* [net (Linear 2 1)]
                   [opt #f])
    (define-optimizers
      (set! opt (sgd (parameters net) #:lr 0.1))
      opt)
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (manual-zero-grads! run opt)
      (manual-backward! run loss)
      (when (= (run-batch-index run) 1)
        (manual-step! run opt))
      loss)
    (define-validation-step (x y) (mse-loss (net x) y)))

  (test-case "run-stepped? reads the same in the validation after a batch-end save, by hand too"
    (with-temporary-directory (dir #:template "manual-stepped-~a")
      (define path (build-path dir "manual.ckpt"))
      (define (stepped-at-validation callbacks #:ckpt-path [ckpt-path #f])
        (define seen (box '()))
        (define recorder
          (lambda-callback #:on-validation-start
                           (lambda (r) (set-box! seen (cons (run-stepped? r) (unbox seen))))))
        (void (fit (Manual) (toy-loader 8) #:val (toy-loader 2) #:max-epochs 1 #:logger #f
                   #:val-check-interval 2 #:num-sanity-val-steps 0
                   #:callbacks (cons recorder callbacks) #:ckpt-path ckpt-path))
        (reverse (unbox seen)))
      (define saver
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-batch-index r) 1)
                             (save-checkpoint! r path)))))
      (check-equal? (stepped-at-validation (list saver)) '(#t #f))
      (check-equal? (stepped-at-validation '() #:ckpt-path path) '(#t #f))))

  (define-trainer (LateLogger)
    (define-field net (Linear 2 1))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-train-batch-end _loss _extra . _batch)
      (log! 'late 1.0 #:on-step? #f #:on-epoch? #t)))

  (define (stale-batch-end-warnings dir name trainer callbacks)
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (call-with-quiet-stderr
          (lambda ()
            (fit trainer (toy-loader 8) #:max-epochs 1 #:logger #f
                 #:callbacks (append callbacks
                                     (list (step-saving-callback (build-path dir name) 1)))))))))
    (warnings-matching #rx"logged in on-train-batch-end" warnings))

  (test-case "a batch-end save warns in the saving run when a later value is logged in that hook"
    (with-temporary-directory (dir #:template "late-~a")
      (check-match (stale-batch-end-warnings dir "trainer.ckpt" (LateLogger) '())
                   (list (regexp (string-append "the trainer logged in on-train-batch-end after a"
                                                " checkpoint was saved earlier in this hook"
                                                ".*training-step"))))
      (define save-then-log
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-global-step r) 2)
                             (save-checkpoint! r (build-path dir "own.ckpt"))
                             (run-log! r 'own 1.0)))))
      (check-match (stale-batch-end-warnings dir "own-quiet.ckpt" (Small) (list save-then-log))
                   (list (regexp (string-append "lambda-callback callback logged.*after saving"
                                                ".*log before saving"))))
      (check-equal? (stale-batch-end-warnings dir "quiet.ckpt" (Small) '()) '()))))
