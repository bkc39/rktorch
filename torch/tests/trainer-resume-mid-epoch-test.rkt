#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           (only-in racket/string string-contains? string-join)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" generator-state ones set-generator-state! zeros)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" edit-at removed reshaping Small)
           (only-in "private/resume-harness.rkt"
                    check-resume every-epoch-saver fixture-fit-args fixture-world training-world
                    world world-callbacks world-generators)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings toy-loader)
           (only-in "private/wedge.rkt" call-with-process-deadline))

  (define split-fit-args (cdr fixture-fit-args))

  (define (with-callback make-world cb-of)
    (lambda (dir)
      (define w (make-world dir))
      (struct-copy world w [callbacks (cons (cb-of w) (world-callbacks w))])))

  (test-case "LO-13: an accumulation factor set in on-train-epoch-start survives the split"
    (check-resume (with-callback fixture-world
                                 (lambda (_w) (gradient-accumulation-scheduler (hasheqv 0 2 1 3))))
                  #:split-step 3 #:total 3 #:fit-args split-fit-args))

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

  (define (loader-generator-keeper g)
    (define kept #f)
    (define (keep! _r) (set! kept (generator-state g)))
    (lambda-callback #:state-key "loader-generator"
                     #:on-train-epoch-start keep!
                     #:on-train-epoch-end keep!
                     #:state-dict (lambda (_r) kept)
                     #:load-state! (lambda (_r state)
                                     (set! kept state)
                                     (set-generator-state! g state))))

  (define (generator-world keeper?)
    (define (make-world _dir) (training-world #:generator? #t))
    (if keeper?
        (with-callback make-world (lambda (w) (loader-generator-keeper (car (world-generators w)))))
        make-world))

  (define (generator-warnings thunk)
    (define-values (_ warnings)
      (call-with-logged-warnings
       (lambda () (parameterize ([current-error-port (open-output-nowhere)]) (thunk)))))
    (filter (lambda (w) (regexp-match? #rx"own #:generator" w)) warnings))

  (test-case "a loader's own #:generator: the keeper recipe resumes a split in epoch 1 exactly"
    (check-match (generator-warnings
                  (lambda ()
                    (check-resume (generator-world #t) #:split-step 6 #:total 3
                                  #:fit-args fixture-fit-args)))
                 (list _ ...+)))

  (test-case "a loader's own #:generator: the keeper recipe resumes an epoch-end split exactly"
    (check-equal? (generator-warnings
                   (lambda ()
                     (check-resume (generator-world #t) #:split '(2) #:total 3
                                   #:fit-args fixture-fit-args)))
                  '()))

  (define (step-saver path step)
    (lambda-callback #:on-train-batch-end
                     (lambda (r . _)
                       (when (and (= (run-global-step r) step) (not (file-exists? path)))
                         (save-checkpoint! r path)))))

  (define (batch-starts)
    (define seen (box '()))
    (values seen
            (lambda-callback #:on-train-batch-start
                             (lambda (r . _)
                               (set-box! seen (cons (list (run-epoch r) (run-batch-index r))
                                                    (unbox seen)))))))

  (define (resumed path loader #:accumulate [accumulate 2] #:callbacks [callbacks '()])
    (call-with-logged-warnings
     (lambda ()
       (parameterize ([current-error-port (open-output-nowhere)])
         (fit (Small) loader #:max-epochs 2 #:logger #f #:ckpt-path path
              #:accumulate-grad-batches accumulate #:callbacks callbacks)))))

  (test-case "an exception file resumes at the first batch of the failed window"
    (with-temporary-directory (dir #:template "exception-~a")
      (define failing
        (lambda-callback #:on-train-batch-start
                         (lambda (r . _)
                           (when (equal? (list (run-epoch r) (run-batch-index r)) '(0 3))
                             (error 'fit "planned failure")))))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (fit (Small) (toy-loader 10) #:max-epochs 2 #:logger #f
                        #:accumulate-grad-batches 2
                        #:callbacks (list failing (on-exception-checkpoint #:dirpath dir)))))
      (define path (build-path dir "on_exception.ckpt"))
      (check-equal? (hash-ref (hash-ref (hash-ref (read-checkpoint path) "loops") "fit_loop")
                              "batch_index")
                    3)
      (define-values (seen recorder) (batch-starts))
      (resumed path (toy-loader 10) #:callbacks (list recorder))
      (check-equal? (reverse (unbox seen)) '((0 2) (0 3) (0 4) (1 0) (1 1) (1 2) (1 3) (1 4)))))

  (test-case "an exception file saved outside a training batch is refused before any hook"
    (with-temporary-directory (dir #:template "outside-~a")
      (define failing (lambda-callback #:on-train-epoch-end (lambda (_r) (error 'fit "planned"))))
      (check-exn #rx"planned"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                        #:callbacks (list failing (on-exception-checkpoint #:dirpath dir)))))
      (define path (build-path dir "on_exception.ckpt"))
      (define seen (box '()))
      (check-exn (lambda (e)
                   (and (regexp-match? #rx"outside a training batch" (exn-message e))
                        (string-contains? (exn-message e) (path->string path))))
                 (lambda ()
                   (resumed path (toy-loader 4)
                            #:callbacks (list (lambda-callback
                                               #:setup (lambda (_r _s) (set-box! seen '(setup))))))))
      (check-equal? (unbox seen) '())))

  (define (mid-epoch-file dir name #:step [step 1] #:edits [edits '()] #:loader [loader (toy-loader 8)])
    (define path (build-path dir name))
    (void (fit (Small) loader #:max-epochs 1 #:logger #f #:accumulate-grad-batches 2
               #:callbacks (append edits (list (step-saver path step)))))
    path)

  (define (refused-before-any-hook rx path loader what)
    (define seen (box '()))
    (check-exn (lambda (e)
                 (and (regexp-match? rx (exn-message e))
                      (string-contains? (exn-message e) (path->string path))))
               (lambda ()
                 (resumed path loader
                          #:callbacks (list (lambda-callback
                                             #:setup (lambda (_r _s) (set-box! seen '(setup)))))))
               what)
    (check-equal? (unbox seen) '() (format "~a: no hook ran" what)))

  (test-case "a mid-epoch file is refused before any hook when the epoch has another batch count"
    (with-temporary-directory (dir #:template "count-~a")
      (define path (mid-epoch-file dir "count.ckpt"))
      (refused-before-any-hook #rx"another number of training batches.*saved batches: 4"
                               path (toy-loader 6) "a shorter loader")
      (refused-before-any-hook #rx"another number of training batches"
                               path
                               (dataloader (tensor-dataset (zeros 16 2) (ones 16 1)) #:batch-size 2)
                               "a longer loader")))

  (define malformed-mid-epoch-entries
    (list (list '("loops" "fit_loop" "batch_index") 4)
          (list '("loops" "fit_loop" "batch_index") "1")
          (list '("loops" "fit_loop" "epoch_start_rng") removed)
          (list '("loops" "fit_loop" "epoch_start_rng") 1)
          (list '("loops" "fit_loop" "epoch_start_rng" "cpu") (zeros 3))
          (list '("loops" "fit_loop" "epoch_start_rng" "racket") '(0 0 0 0 0 0))
          (list '("loops" "fit_loop" "accumulate_grad_batches") 0)
          (list '("loops" "fit_loop" "num_training_batches") removed)))

  (with-temporary-directory (dir #:template "malformed-mid-~a")
    (for ([malformed (in-list malformed-mid-epoch-entries)] [i (in-naturals)])
      (match-define (list keys v) malformed)
      (define key (string-join keys "."))
      (test-case (format "LO-13: ~a as ~e is refused before any hook, naming the path and the key"
                         key v)
        (call-with-process-deadline
         60
         #:what (format "refusing a malformed ~a" key)
         (lambda ()
           (define path (mid-epoch-file dir (format "~a.ckpt" i)
                                        #:edits (list (reshaping i (edit-at keys v)))))
           (refused-before-any-hook (regexp (string-append "cannot be resumed.*key: \""
                                                           (regexp-quote key)))
                                    path (toy-loader 8) key)
           (check-pred exact-nonnegative-integer? (random 10)
                       "the Racket PRNG still answers after the refusals"))))))

  (define (accumulation-warnings warnings)
    (filter (lambda (w) (regexp-match? #rx"inside a gradient-accumulation window" w)) warnings))

  (test-case "a save inside an accumulation window warns at resume; one at the window's end does not"
    (with-temporary-directory (dir #:template "window-~a")
      (define inside (build-path dir "inside.ckpt"))
      (void (fit (Small) (toy-loader 8) #:max-epochs 1 #:logger #f #:accumulate-grad-batches 2
                 #:callbacks (list (lambda-callback
                                    #:on-train-batch-end
                                    (lambda (r . _)
                                      (when (= (run-batch-index r) 2)
                                        (save-checkpoint! r inside)))))))
      (define window-end (mid-epoch-file dir "end.ckpt"))
      (define-values (_r warnings) (resumed inside (toy-loader 8)))
      (check-match (accumulation-warnings warnings) (list (regexp #rx"after batch 2")))
      (define-values (_r* quiet) (resumed window-end (toy-loader 8)))
      (check-equal? (accumulation-warnings quiet) '())))

  (define-trainer LateLogger (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-train-batch-end _loss _extra . _batch)
      (log! 'late 1.0 #:on-step? #f #:on-epoch? #t)))

  (define (stale-batch-end-warnings dir name trainer callbacks)
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (parameterize ([current-error-port (open-output-nowhere)])
           (fit trainer (toy-loader 8) #:max-epochs 1 #:logger #f
                #:callbacks (append callbacks (list (step-saver (build-path dir name) 1))))))))
    (filter (lambda (w) (regexp-match? #rx"logged in on-train-batch-end" w)) warnings))

  (test-case "a batch-end save warns in the saving run when a later value is logged in that hook"
    (with-temporary-directory (dir #:template "late-~a")
      (check-match (stale-batch-end-warnings dir "trainer.ckpt" (LateLogger) '())
                   (list (regexp #rx"the trainer logged in on-train-batch-end after a checkpoint was saved earlier in this hook.*training-step")))
      (define save-then-log
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-global-step r) 2)
                             (save-checkpoint! r (build-path dir "own.ckpt"))
                             (run-log! r 'own 1.0)))))
      (check-match (stale-batch-end-warnings dir "own-quiet.ckpt" (Small) (list save-then-log))
                   (list (regexp #rx"lambda-callback callback logged.*after saving.*log before saving")))
      (check-equal? (stale-batch-end-warnings dir "quiet.ckpt" (Small) '()) '()))))
