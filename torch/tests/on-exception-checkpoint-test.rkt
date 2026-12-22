#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../foreign/raw/fault.rkt"
                    native-fault-policy note-native-fault!)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/trainer-kit.rkt"
                    call-with-fault-latch-reset call-with-logged-warnings toy-loader))

  (define-trainer Failing (net at-raise how)
    (define-init (h [b (box #f)]) (set! net (Linear 2 1)) (set! at-raise b) (set! how h))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (when (and how (= (run-epoch run) 1) (= (run-batch-index run) 1))
        (set-box! at-raise (for/hash ([e (in-list (state-dict net))])
                             (values (string-append "net." (car e)) (host-bytes (cdr e)))))
        (how))
      (mse-loss (net x) y)))

  (define (fit-failing tr dir)
    (fit tr (toy-loader 6) #:max-epochs 3 #:logger #f
         #:callbacks (list (on-exception-checkpoint #:dirpath dir))))

  (define (file-in dir) (build-path dir "on_exception.ckpt"))

  (test-case "T3-L28 (a): a failure leaves the parameters at the raise, and re-raises"
    (with-temporary-directory (dir #:template "on-exception-~a")
      (define at-raise (box #f))
      (define tr (Failing (lambda () (error 'training-step "planned failure")) at-raise))
      (check-exn #rx"planned failure" (lambda () (fit-failing tr dir)))
      (check-equal? (comparable (hash-ref (read-checkpoint (file-in dir)) "state_dict"))
                    (unbox at-raise))))

  (test-case "T3-L28 (b): a fit that finishes removes a stale file"
    (with-temporary-directory (dir #:template "stale-~a")
      (call-with-output-file (file-in dir) (lambda (o) (write-bytes #"stale" o)))
      (void (fit-failing (Failing #f) dir))
      (check-false (file-exists? (file-in dir)))))

  (test-case "T3-L28 (c): after a native fault nothing is written and the original raise survives"
    (unless (eq? native-fault-policy 'raise)
      (displayln "skipped: RKTORCH_ON_NATIVE_FAULT=exit"))
    (when (eq? native-fault-policy 'raise)
      (with-temporary-directory (dir #:template "latched-~a")
        (call-with-output-file (file-in dir) (lambda (o) (write-bytes #"earlier" o)))
        (define tr (Failing (lambda ()
                              (note-native-fault! "a planned fault")
                              (error 'training-step "original failure"))))
        (define-values (_result warnings)
          (call-with-logged-warnings
           (lambda ()
             (call-with-fault-latch-reset
              (lambda ()
                (parameterize ([current-error-port (open-output-nowhere)])
                  (check-exn #rx"original failure" (lambda () (fit-failing tr dir)))))))))
        (check-equal? (file->bytes (file-in dir)) #"earlier")
        (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"disabled|native" w))))))

  (test-case "T3-L28 (d): a break gives a file"
    (with-temporary-directory (dir #:template "break-~a")
      (define tr (Failing (lambda () (break-thread (current-thread)) (sleep 0))))
      (check-true (with-handlers ([exn:break? (lambda (_) #t)]) (fit-failing tr dir) #f))
      (check-true (file-exists? (file-in dir)))))

  (define-trainer Plain (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-test-step (x y) (mse-loss (net x) y))
    (define-predict-step (x y) (net x)))

  (define-trainer Deeper (net extra)
    (define-init () (set! net (Linear 2 1)) (set! extra (Linear 1 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (extra (net x)) y))
    (define-test-step (x y) (mse-loss (extra (net x)) y))
    (define-predict-step (x y) (extra (net x))))

  (define failing-at-start
    (lambda-callback #:on-fit-start (lambda (_r) (error 'on-fit-start "planned failure"))))

  (define (resuming-fit trainer path . callbacks)
    (fit trainer (toy-loader 4) #:max-epochs 3 #:logger #f #:ckpt-path path
         #:callbacks callbacks))

  (define (saved-last dir)
    (define path (build-path dir "last.ckpt"))
    (void (fit (Plain) (toy-loader 4) #:max-epochs 1 #:logger #f
               #:callbacks (list (model-checkpoint #:dirpath dir #:save-last #t))))
    path)

  (test-case "T3-L28 (e): a failure before the checkpoint is restored leaves that file as it was"
    (for ([resume
           (in-list
            (list (lambda (path cb) (resuming-fit (Deeper) path cb))
                  (lambda (path cb) (resuming-fit (Plain) path failing-at-start cb))
                  (lambda (path cb)
                    (test (Deeper) (toy-loader 4) #:logger #f #:ckpt-path path
                          #:callbacks (list cb)))
                  (lambda (path cb)
                    (predict (Deeper) (toy-loader 4) #:ckpt-path path #:callbacks (list cb)))))])
      (with-temporary-directory (dir #:template "restoring-~a")
        (define path (saved-last dir))
        (define saved (file->bytes path))
        (define-values (_result warnings)
          (call-with-logged-warnings
           (lambda ()
             (parameterize ([current-error-port (open-output-nowhere)])
               (check-exn exn:fail?
                          (lambda ()
                            (resume path (on-exception-checkpoint #:dirpath dir
                                                                  #:filename "last"))))))))
        (check-equal? (file->bytes path) saved)
        (check-match warnings
                     (list _ ... (regexp #rx"failed before .*last.ckpt was fully restored"))))))

  (test-case "T3-L28 (f): a failure after the checkpoint is restored writes the file"
    (with-temporary-directory (dir #:template "restored-~a")
      (define path (saved-last dir))
      (define failing
        (lambda-callback #:on-train-batch-end (lambda _ (error 'fit "planned failure"))))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (resuming-fit (Plain) path failing (on-exception-checkpoint #:dirpath dir))))
      (check-equal? (hash-ref (read-checkpoint (file-in dir)) "global_step") 3)))

  (test-case "a fit that ends well deletes the file an earlier failed fit left"
    (with-temporary-directory (dir #:template "stale-instance-~a")
      (define on-exception (on-exception-checkpoint #:dirpath dir))
      (define (fit-with how)
        (fit (Failing how) (toy-loader 6) #:max-epochs 3 #:logger #f
             #:callbacks (list on-exception)))
      (check-exn #rx"planned failure"
                 (lambda () (fit-with (lambda () (error 'training-step "planned failure")))))
      (check-true (file-exists? (file-in dir)) "the failed fit saved")
      (void (fit-with #f))
      (check-false (file-exists? (file-in dir)) "the next fit with the same instance deleted it"))))
