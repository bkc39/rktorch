#lang racket/base

(module+ test
  (require (only-in racket/contract/base -> or/c)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/checkpoint-kit.rkt" directory-names Small)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr recorder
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
                                                (when (= 1 (run-global-step r))
                                                  (error 'fit "planned failure")))))
      (check-exn #rx"planned failure"
                 (lambda () (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                                 #:callbacks (list failing on-exception))))
      (define sc (scenario))
      (void (fit (Small) (toy-loader 4) #:max-epochs 3 #:logger #f #:ckpt-path 'last
                 #:callbacks (list (recorder sc) mc on-exception)))
      (check-equal? (for/first ([e (in-list (scenario-events sc))]
                                #:when (eq? (cadr e) 'on-train-batch-start))
                      (match-define (list _ _ epoch step batch _) e)
                      (list epoch step batch))
                    '(0 1 1)
                    "the exception file is newer than last.ckpt: epoch 0, after the failed batch")))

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
      (check-equal? (directory-names dir) '("epoch=1-step=4.ckpt" "epoch=3-step=8.ckpt"))))

  (define-callback epoch-saver (dir newest)
    #:contract (-> path-string? epoch-saver?)
    #:kind checkpoint
    (define-init (d) (set! dir d) (set! newest #f))
    (define-hook (on-train-epoch-end)
      (set! newest (build-path dir (format "epoch=~a.ckpt" (run-epoch run))))
      (save-checkpoint! run newest))
    (define-last-checkpoints
      (if (directory-exists? dir) (directory-list dir #:build? #t) '()))
    (define-reader (newest) #:contract (or/c #f path?) newest))

  (define-callback last-offer (paths)
    #:kind checkpoint
    (define-init (ps) (set! paths ps))
    (define-last-checkpoints paths))

  (define-callback best-offer (path)
    #:kind checkpoint
    (define-init (p) (set! path p))
    (define-best-checkpoint path))

  (define-callback bad-last ()
    #:kind checkpoint
    (define-last-checkpoints 'nope))

  (define-callback bad-best ()
    #:kind checkpoint
    (define-best-checkpoint 3))

  (define (saved-every-epoch dir epochs)
    (define mc (model-checkpoint #:dirpath dir #:save-top-k -1 #:save-last #t))
    (void (fit (Small) (toy-loader 4) #:max-epochs epochs #:logger #f #:callbacks (list mc))))

  (test-case "L1: 'last finds the files a user's callback offers"
    (with-temporary-directory (dir #:template "user-last-~a")
      (define saver (epoch-saver dir))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
                 #:callbacks (list saver)))
      (check-equal? (epoch-saver-newest saver) (build-path dir "epoch=1.ckpt"))
      (check-equal? (resumed-from (epoch-saver dir) 3 'last) '(4 2))))

  (test-case "L2: the newest offered file wins across callbacks"
    (with-temporary-directory (dir #:template "newest-across-~a")
      (saved-every-epoch dir 2)
      (define user (build-path dir "user.ckpt"))
      (copy-file (build-path dir "epoch=0-step=2.ckpt") user)
      (define (resumed-with user-age)
        (file-or-directory-modify-seconds user (+ (current-seconds) user-age))
        (resumed-from (model-checkpoint #:dirpath dir #:save-top-k 0) 3 'last
                      #:more (list (last-offer (list user)))))
      (check-equal? (resumed-with 100) '(2 1) "the user's file is newer than last.ckpt")
      (check-equal? (resumed-with -100) '(4 2) "last.ckpt is newer than the user's file")))

  (test-case "of two offered files equally new, the first by path wins"
    (with-temporary-directory (dir #:template "tie-~a")
      (saved-every-epoch dir 2)
      (define epoch-0-copy (build-path dir "a.ckpt"))
      (define epoch-1-copy (build-path dir "b.ckpt"))
      (copy-file (build-path dir "epoch=0-step=2.ckpt") epoch-0-copy)
      (copy-file (build-path dir "epoch=1-step=4.ckpt") epoch-1-copy)
      (define now (current-seconds))
      (file-or-directory-modify-seconds epoch-0-copy now)
      (file-or-directory-modify-seconds epoch-1-copy now)
      (check-equal? (resumed-from (last-offer (list epoch-1-copy epoch-0-copy)) 3 'last) '(2 1))))

  (test-case "'last finds an offered file whose name is not UTF-8"
    (with-temporary-directory (dir #:template "bytes-~a")
      (saved-every-epoch dir 2)
      (define offered (build-path dir (bytes->path (bytes-append #"epoch" (bytes #o377) #".ckpt"))))
      (define named?
        (with-handlers ([exn:fail:filesystem? (lambda (_) #f)])
          (copy-file (build-path dir "epoch=0-step=2.ckpt") offered)
          #t))
      (when named?
        (check-equal? (resumed-from (last-offer (list offered)) 3 'last) '(2 1)))))

  (test-case "L3: an offered file that does not exist is ignored"
    (with-temporary-directory (dir #:template "never-~a")
      (define-values (seen warnings)
        (call-with-logged-warnings
         (lambda ()
           (call-with-quiet-stderr
            (lambda () (resumed-from (last-offer (list (build-path dir "never.ckpt"))) 1 'last))))))
      (check-equal? seen '(#f 0))
      (check-true (for/or ([w (in-list warnings)])
                    (regexp-match? #rx"there is no last checkpoint available" w)))))

  (define blames-this-module? (blames-caller? "trainer-ckpt-alias-test"))

  (test-case "L4: an offer outside its contract blames the module defining the callback"
    (for ([entry (in-list entries)])
      (with-temporary-directory (dir #:template "bad-offer-~a")
        (refused-before-any-hook entry dir (list (bad-last)) 'last blames-this-module?)
        (refused-before-any-hook entry dir (list (bad-best)) 'best blames-this-module?))))

  (test-case "L5: 'best loads a user's offer, and refuses none, several or #f"
    (with-temporary-directory (dir #:template "user-best-~a")
      (saved-every-epoch dir 2)
      (define offered (build-path dir "epoch=0-step=2.ckpt"))
      (check-equal? (car (resumed-from (best-offer offered) 3 'best))
                    (hash-ref (read-checkpoint offered) "global_step"))
      (check-exn (lambda (e)
                   (and (regexp-match? #rx"ambiguous" (exn-message e))
                        (regexp-match? #rx"model-checkpoint" (exn-message e))
                        (regexp-match? #rx"best-offer" (exn-message e))))
                 (lambda ()
                   (resumed-from (best-offer offered) 3 'best
                                 #:more (list (model-checkpoint #:dirpath dir)))))
      (check-exn #rx"#:ckpt-path 'best is set, but the best-offer callback has not saved"
                 (lambda () (resumed-from (best-offer #f) 3 'best)))
      (check-exn #rx"'best is set, but no model-checkpoint"
                 (lambda () (resumed-from (last-offer '()) 3 'best))))))
