#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt"
                    * copy! cuda-available? current-generator make-generator ones tensor->list)
           (only-in "../nn.rkt" Linear mse-loss parameters save-state! sgd step-lr)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" call-with-live-run saving-callback Small)
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings toy-loader))

  (define (saved-with dir callbacks #:name [name "e.ckpt"] #:weights-only? [weights-only? #f])
    (define path (build-path dir name))
    (void (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f
               #:callbacks (append callbacks
                                   (list (saving-callback (lambda (_r) path)
                                                          #:weights-only? weights-only?)))))
    path)

  (define (keeper key state seen)
    (lambda-callback #:state-key key
                     #:state-dict (lambda (_r) state)
                     #:load-state! (lambda (_r st) (set-box! seen st))))

  (define (resume-capturing trainer path callbacks)
    (define err (open-output-string))
    (define-values (_run warnings)
      (call-with-logged-warnings
       (lambda ()
         (parameterize ([current-error-port err])
           (fit trainer (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path
                #:callbacks callbacks)))))
    (values warnings (get-output-string err)))

  (test-case "T3-L17: a callback's state arrives equal? and immutable"
    (with-temporary-directory (dir #:template "protocol-~a")
      (define state (make-hash (list (list "a" 1 2.5 'x) (cons "b" (make-hasheq '((k . "v")))))))
      (define path (saved-with dir (list (keeper "keep" state (box #f)))))
      (define seen (box #f))
      (define-values (_warnings _err)
        (resume-capturing (Small) path (list (keeper "keep" state seen))))
      (check-equal? (unbox seen) (hash "a" (list 1 2.5 'x) "b" (hasheq 'k "v")))
      (check-true (immutable? (unbox seen)))
      (check-true (immutable? (hash-ref (unbox seen) "b")))))

  (test-case "T3-L17: an orphan entry warns, a callback without an entry loads nothing"
    (with-temporary-directory (dir #:template "orphan-~a")
      (define path (saved-with dir (list (keeper "keep" (hash) (box #f))
                                         (keeper "gone" (hash "n" 1) (box #f)))))
      (define fresh (box 'untouched))
      (define-values (warnings err)
        (resume-capturing (Small) path (list (keeper "keep" (hash) (box #f))
                                             (keeper "fresh" (hash) fresh))))
      (check-equal? (unbox fresh) 'untouched)
      (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"\"gone\"|gone" w)) "the log")
      (check-regexp-match #rx"gone" err)
      (check-false (for/or ([w (in-list warnings)]) (regexp-match? #rx"fresh" w)))))

  (test-case "T3-L17: no state-dict hook, no entry; a state-dict that is no value raises"
    (with-temporary-directory (dir #:template "entries-~a")
      (define path (saved-with dir (list (lambda-callback #:state-key "silent"))))
      (check-false (hash-has-key? (hash-ref (read-checkpoint path) "callbacks") "silent"))
      (check-exn (lambda (e) (and (exn:fail:contract? e) (regexp-match? #rx"bad" (exn-message e))))
                 (lambda ()
                   (call-with-live-run
                    #:callbacks (list (lambda-callback #:state-key "bad"
                                                       #:state-dict (lambda (_r) (lambda () 1))))
                    (lambda (r) (save-checkpoint! r (build-path dir "bad.ckpt"))))))
      (check-false (file-exists? (build-path dir "bad.ckpt")))))

  (define-trainer Extra (net head)
    (define-init () (set! net (Linear 2 1)) (set! head (Linear 1 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define-trainer Missing (other)
    (define-init () (set! other (Linear 2 1)))
    (define-optimizers (sgd (parameters other) #:lr 0.1))
    (define-training-step (x y) (mse-loss (other x) y)))

  (define-trainer Wide (net)
    (define-init () (set! net (Linear 2 3)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "T3-L18: a trainer of another shape raises after on-exception and teardown"
    (with-temporary-directory (dir #:template "shape-~a")
      (define path (saved-with dir '()))
      (for ([make (list Extra Missing Wide)] [rx (list #rx"head" #rx"net|other" #rx"shape|size")])
        (define tr (make))
        (define before (layer-bytes tr))
        (define seen (box '()))
        (define ((note! name) _r . _)
          (set-box! seen (cons name (unbox seen))))
        (check-exn rx (lambda ()
                        (fit tr (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path
                             #:callbacks (list (lambda-callback #:on-exception (note! 'on-exception)
                                                                #:teardown (note! 'teardown))))))
        (check-equal? (reverse (unbox seen)) '(on-exception teardown) (format "~a" rx))
        (check-equal? (layer-bytes tr) before (format "~a: parameters" rx)))))

  (define-trainer Rescaling (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-load-checkpoint ckpt)
      (define weight (hash-ref (hash-ref ckpt "state_dict") "net.weight"))
      (copy! weight (* 3.0 (ones 1 2)))))

  (test-case "§1.7 row 1: a resume loads the parameters as on-load-checkpoint left them"
    (with-temporary-directory (dir #:template "rescaled-~a")
      (define path (saved-with dir '()))
      (define weight (box #f))
      (define (note! r)
        (set-box! weight (~> r run-trainer parameters car tensor->list)))
      (void (fit (Rescaling) (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path
                 #:callbacks (list (lambda-callback #:on-train-start note!))))
      (check-equal? (unbox weight) '(3.0 3.0))))

  (define-trainer Pair (net)
    #:automatic-optimization? #f
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (values (sgd (parameters net) #:lr 0.1) (sgd (parameters net) #:lr 0.1)))
    (define-training-step (x y)
      (for ([opt (in-list (run-optimizers run))])
        (manual-zero-grads! run opt)
        (manual-backward! run (mse-loss (net x) y))
        (manual-step! run opt))
      #f))

  (define-trainer Scheduled (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers
      (define opt (sgd (parameters net) #:lr 0.1))
      (values opt (step-lr opt #:step-size 1)))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "T3-L19: optimizer and scheduler counts, and a weights-only file"
    (with-temporary-directory (dir #:template "counts-~a")
      (define pair-path (build-path dir "pair.ckpt"))
      (void (fit (Pair) (toy-loader 4) #:max-epochs 1 #:logger #f
                 #:callbacks (list (saving-callback (lambda (_r) pair-path)))))
      (check-exn #rx"optimizer.*2.*1|optimizer.*1.*2"
                 (lambda () (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                                 #:ckpt-path pair-path)))
      (define path (saved-with dir '()))
      (check-exn #rx"scheduler.*0.*1|scheduler.*1.*0"
                 (lambda () (fit (Scheduled) (toy-loader 4) #:max-epochs 2 #:logger #f
                                 #:ckpt-path path)))
      (define weights (saved-with dir '() #:name "weights.ckpt" #:weights-only? #t))
      (check-exn #rx"contains only the model"
                 (lambda () (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                                 #:ckpt-path weights)))))

  (test-case "T3-L20: fit with a file that is not a version-1 checkpoint runs no hook"
    (with-temporary-directory (dir #:template "refused-fit-~a")
      (define state-file (build-path dir "state.safetensors"))
      (save-state! (Linear 2 1) state-file)
      (define good (saved-with dir '()))
      (define v2 (build-path dir "v2.ckpt"))
      (call-with-output-file v2
        (lambda (o) (write-bytes (regexp-replace #rx#"(\"version\" *: *)\"1\"" (file->bytes good)
                                                 #"\\1\"2\"")
                                 o)))
      (for ([path (list state-file v2 (build-path dir "absent.ckpt"))])
        (define seen (box '()))
        (check-exn exn:fail?
                   (lambda ()
                     (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:ckpt-path path
                          #:callbacks (list (lambda-callback
                                             #:setup (lambda (_r _stage)
                                                       (set-box! seen '(setup))))))))
        (check-equal? (unbox seen) '() (format "~a" path)))))

  (define (resume-from path)
    (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path))

  (test-case "D40: a checkpoint saved in on-train-batch-start is written, and fit refuses it"
    (with-temporary-directory (dir #:template "odd-hook-~a")
      (define path (build-path dir "odd.ckpt"))
      (void (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-batch-start
                                    (lambda (r . _)
                                      (when (= (run-global-step r) 1)
                                        (save-checkpoint! r path)))))))
      (check-true (file-exists? path))
      (check-not-exn (lambda () (read-checkpoint path)))
      (define started (box #f))
      (check-exn #rx"cannot be resumed"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path
                        #:callbacks (list (lambda-callback
                                           #:on-train-start (lambda (_r) (set-box! started #t)))))))
      (check-false (unbox started) "no training ran")))

  (test-case "a mid-epoch checkpoint is refused at fit entry until mid-epoch resume lands"
    (with-temporary-directory (dir #:template "mid-epoch-~a")
      (define batch-end (build-path dir "batch-end.ckpt"))
      (define validation-end (build-path dir "validation-end.ckpt"))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 1 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-batch-end
                                    (lambda (r . _)
                                      (when (= (run-global-step r) 1)
                                        (save-checkpoint! r batch-end)))
                                    #:on-validation-end
                                    (lambda (r) (save-checkpoint! r validation-end))))))
      (for ([mid (in-list (list (cons batch-end #rx"batch-end")
                                (cons validation-end #rx"validation-end")))])
        (match-define (cons path phase) mid)
        (define seen (box '()))
        (check-exn (lambda (e)
                     (define message (exn-message e))
                     (and (exn:fail:unsupported? e)
                          (regexp-match? phase message)
                          (regexp-match? #rx"mid-epoch.*not implemented" message)))
                   (lambda ()
                     (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f #:ckpt-path path
                          #:callbacks (list (lambda-callback
                                             #:setup (lambda (_r _stage)
                                                       (set-box! seen '(setup))))))))
        (check-equal? (unbox seen) '() (format "~a" path)))))

  (test-case "a checkpoint saved after the fit resumes at the epoch it ended on"
    (with-temporary-directory (dir #:template "fit-end-~a")
      (define path (build-path dir "end.ckpt"))
      (void (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-end (lambda (r) (save-checkpoint! r path))))))
      (define epochs (box '()))
      (define r
        (fit (Small) (toy-loader 4) #:max-epochs 3 #:logger #f #:ckpt-path path
             #:callbacks (list (lambda-callback
                                #:on-train-epoch-start
                                (lambda (r)
                                  (set-box! epochs (cons (run-epoch r) (unbox epochs))))))))
      (check-equal? (unbox epochs) '(2))
      (check-equal? (run-global-step r) 6)))

  (define-trainer Unparameterized (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "a saved hyperparameter the trainer does not define warns and is skipped"
    (with-temporary-directory (dir #:template "hparams-~a")
      (define path (saved-with dir '()))
      (define-values (warnings err) (resume-capturing (Unparameterized) path '()))
      (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"hyperparameter lr" w)))
      (check-regexp-match #rx"hyperparameter lr" err)))

  (test-case (string-append "§1.7 row 16: a checkpoint taken under a current-generator resumes only"
                            " under one on its device")
    (with-temporary-directory (dir #:template "generator-~a")
      (define path
        (parameterize ([current-generator (make-generator 13)])
          (saved-with dir '())))
      (check-exn #rx"current-generator"
                 (lambda () (resume-from path))
                 "none")
      (check-not-exn (lambda ()
                       (parameterize ([current-generator (make-generator 1)]) (resume-from path))))
      (when (cuda-available?)
        (check-exn #rx"current-generator"
                   (lambda ()
                     (parameterize ([current-generator (make-generator 1 #:device 'cuda)])
                       (resume-from path)))
                   "one on another device")))))
