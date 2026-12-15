#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names Small)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings collecting-finalized collecting-logger recorder
                    Recorded scenario scenario-events toy-loader))

  (define (resumed-from mc epochs path #:more [more '()])
    (define step (box #f))
    (define start (box #f))
    (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs epochs #:logger #f
               #:ckpt-path path
               #:callbacks (append (list (lambda-callback
                                          #:on-load-checkpoint
                                          (lambda (_r ckpt)
                                            (set-box! step (hash-ref ckpt "global_step")))
                                          #:on-train-start
                                          (lambda (r) (set-box! start (run-epoch r))))
                                         mc)
                                   more)))
    (list (unbox step) (unbox start)))

  (test-case "T3-L24: 'best resumes from the model-checkpoint's best path"
    (with-temporary-directory (dir #:template "best-~a")
      (define mc (model-checkpoint #:dirpath dir #:monitor 'val-loss))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 3 #:logger #f
                 #:callbacks (list mc)))
      (define best (read-checkpoint (model-checkpoint-best-model-path mc)))
      (check-equal? (car (resumed-from mc 4 'best)) (hash-ref best "global_step"))))

  (test-case "T3-L24: 'best with no model-checkpoint, or two, raises"
    (with-temporary-directory (dir #:template "best-count-~a")
      (check-exn #rx"model-checkpoint"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:ckpt-path 'best)))
      (check-exn #rx"model-checkpoint"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:ckpt-path 'best
                        #:callbacks (list (model-checkpoint #:dirpath (build-path dir "a"))
                                          (model-checkpoint #:dirpath (build-path dir "b")
                                                            #:monitor 'val-loss)))))))

  (test-case "T3-L24: 'last resumes from the last file, and with none warns and starts over"
    (with-temporary-directory (dir #:template "last-~a")
      (define mc (model-checkpoint #:dirpath dir #:save-last #t))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
                 #:callbacks (list mc)))
      (check-equal? (resumed-from mc 3 'last) '(4 2))
      (define empty (build-path dir "empty"))
      (define-values (seen warnings)
        (call-with-logged-warnings
         (lambda ()
           (parameterize ([current-error-port (open-output-nowhere)])
             (resumed-from (model-checkpoint #:dirpath empty) 1 'last)))))
      (check-equal? seen '(#f 0) "no checkpoint loaded, training from epoch 0")
      (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"last" w)))))

  (test-case "T3-L24: 'last takes the newest of the last files and the on-exception file"
    (with-temporary-directory (dir #:template "last-newest-~a")
      (define mc (model-checkpoint #:dirpath dir #:save-last #t))
      (define on-exception (on-exception-checkpoint #:dirpath dir))
      (void (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:callbacks (list mc)))
      (define failing
        (lambda-callback #:on-train-batch-end (lambda (r . _)
                                                (when (= 2 (run-global-step r))
                                                  (error 'fit "planned failure")))))
      (check-exn #rx"planned failure"
                 (lambda () (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                                 #:callbacks (list failing on-exception))))
      (define saved (file->bytes (build-path dir "on_exception.ckpt")))
      (define sc (scenario))
      (define logger (collecting-logger))
      (check-exn #rx"mid-epoch [(]exception[)] checkpoint"
                 (lambda () (fit (Small) (toy-loader 4) #:max-epochs 3 #:logger logger
                                 #:ckpt-path 'last
                                 #:callbacks (list (recorder sc) mc on-exception)))
                 "the exception file is newer than last.ckpt")
      (check-equal? (file->bytes (build-path dir "on_exception.ckpt")) saved
                    "the refused resume leaves the exception file as it was")
      (check-equal? (scenario-events sc) '() "a refused alias runs no hook")
      (check-equal? (collecting-finalized logger) '())))

  (define (write-empty-safetensors path)
    (define header #"{}")
    (call-with-output-file path
      (lambda (out)
        (write-bytes (integer->integer-bytes (bytes-length header) 8 #f #f) out)
        (write-bytes header out))))

  (define (refused-before-any-hook entry dir callbacks alias rx)
    (define sc (scenario))
    (define before (directory-names dir))
    (check-exn rx (lambda ()
                    (entry (Recorded (scenario)) (toy-loader 4) alias
                           (cons (recorder sc) callbacks))))
    (check-equal? (scenario-events sc) '() (format "~s runs no hook" alias))
    (check-equal? (directory-names dir) before (format "~s writes no file" alias)))

  (define (fit-entry tr loader alias cbs)
    (fit tr loader #:max-epochs 1 #:logger #f #:ckpt-path alias #:callbacks cbs))

  (define entries
    (list fit-entry
          (lambda (tr loader alias cbs)
            (test tr loader #:logger #f #:ckpt-path alias #:callbacks cbs))
          (lambda (tr loader alias cbs)
            (predict tr loader #:ckpt-path alias #:callbacks cbs))))

  (test-case "T3-L20/D32: an alias the entry refuses reaches no hook, under fit, test and predict"
    (for ([entry (in-list entries)])
      (with-temporary-directory (dir #:template "alias-refused-~a")
        (define on-exception (on-exception-checkpoint #:dirpath dir))
        (refused-before-any-hook entry dir (list on-exception) 'best
                                 #rx"no model-checkpoint callback is configured")
        (write-empty-safetensors (build-path dir "last.ckpt"))
        (refused-before-any-hook entry dir
                                 (list (model-checkpoint #:dirpath dir) on-exception) 'last
                                 #rx"not a rktorch checkpoint"))))

  (test-case "T3-L20: an alias whose file resumes past #:max-epochs reaches no hook"
    (with-temporary-directory (dir #:template "alias-epochs-~a")
      (define mc (model-checkpoint #:dirpath dir #:save-last #t))
      (void (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f #:callbacks (list mc)))
      (refused-before-any-hook fit-entry dir (list mc) 'last #rx"past #:max-epochs 1")))

  (test-case "L-C9: #:fast-dev-run installs no checkpoint callback, so 'best and 'last are refused"
    (with-temporary-directory (dir #:template "fast-alias-~a")
      (define mc (model-checkpoint #:dirpath dir #:save-last #t))
      (void (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:callbacks (list mc)))
      (for ([alias (in-list '(best last))])
        (check-exn #rx"#:fast-dev-run installs no checkpoint callback"
                   (lambda () (fit (Small) (toy-loader 4) #:fast-dev-run #t #:logger #f
                                   #:ckpt-path alias #:callbacks (list mc)))
                   (format "~s" alias)))))

  (test-case "model-checkpoint keeps the file a fit resumed from"
    (with-temporary-directory (dir #:template "kept-~a")
      (define (latest) (model-checkpoint #:dirpath dir))
      (define before (latest))
      (void (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f #:callbacks (list before)))
      (define from (model-checkpoint-best-model-path before))
      (void (fit (Small) (toy-loader 4) #:max-epochs 4 #:logger #f #:ckpt-path from
                 #:callbacks (list (latest))))
      (check-true (file-exists? from))
      (check-equal? (directory-names dir) '("epoch=1-step=4.ckpt" "epoch=3-step=8.ckpt")))))
