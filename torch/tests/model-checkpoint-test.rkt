#lang racket/base

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/flonum flsingle)
           (only-in racket/path file-name-from-path)
           (only-in racket/port open-output-nowhere)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt" tensor)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-hook callback-state-key)
           (only-in "private/checkpoint-kit.rkt" directory-names fit-draws Small)
           (only-in "private/trainer-kit.rkt" apply-keywords call-with-logged-warnings toy-loader))

  (define-runtime-path fixture-path "lightning-checkpoint.rktd")
  (define-runtime-path format-module "../train/private/format.rkt")
  (define current-write-fault (dynamic-require format-module 'current-write-fault))

  (define scores '(0.5 0.3 0.4 +nan.0 0.2 0.6))

  (define-trainer Scripted (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y)
      (log! 'val-loss (tensor (list-ref scores (run-epoch run)) #:dtype 'float32))))

  (define (name-of p) (and p (not (equal? p "")) (path->string (file-name-from-path p))))

  (define (listing dir)
    (for/hash ([f (in-list (directory-list dir))]
               #:unless (regexp-match? #rx"^[.]" (path->string f)))
      (values (path->string f) (file-or-directory-identity (build-path dir f)))))

  (define (changes before after)
    (append (for/list ([(f id) (in-hash after)] #:unless (equal? (hash-ref before f #f) id))
              (list 'save f))
            (for/list ([f (in-list (sort (hash-keys before) string<?))]
                       #:unless (hash-has-key? after f))
              (list 'delete f))))

  (define (watching dir events)
    (define seen (listing dir))
    (define (look!)
      (define now (listing dir))
      (set-box! events (append (unbox events) (changes seen now)))
      (set! seen now))
    (values look! (lambda-callback #:teardown (lambda (_r _stage) (look!)))))

  (define (replay root name kws #:existing [existing '()] #:accumulate [accumulate 1]
                  #:val-check-interval [interval #f])
    (define dir (build-path root name))
    (make-directory dir)
    (for ([f (in-list existing)]) (call-with-output-file (build-path dir f) void))
    (define mc (apply-keywords model-checkpoint (cons (cons '#:dirpath dir) kws)))
    (define events (box '()))
    (define-values (look! at-teardown) (watching dir events))
    (parameterize ([current-write-fault look!])
      (void (fit (Scripted) (toy-loader 6) #:val (toy-loader 2) #:max-epochs (length scores)
                 #:num-sanity-val-steps 0 #:accumulate-grad-batches accumulate
                 #:val-check-interval interval #:logger #f
                 #:callbacks (list at-teardown mc))))
    (define state ((callback-hook mc 'state-dict) mc #f))
    (append (unbox events)
            (list (cons 'best-k (sort (for/list ([(p v) (in-hash
                                                         (model-checkpoint-best-k-models mc))])
                                        (cons (name-of p) v))
                                      string<? #:key car))
                  (list 'best (name-of (model-checkpoint-best-model-path mc))
                        (model-checkpoint-best-model-score mc))
                  (list 'kth (name-of (hash-ref state "kth_best_model_path" #f))
                        (hash-ref state "kth_value"))
                  (cons 'last (name-of (model-checkpoint-last-model-path mc)))
                  (cons 'state-key (callback-state-key mc)))))

  (define cases
    `((no-monitor () ())
      (min-top-2 ((#:monitor . val-loss) (#:save-top-k . 2) (#:filename . "{epoch}-{val-loss:.2f}"))
                 ())
      (max-top-all ((#:monitor . val-loss) (#:save-top-k . -1) (#:mode . max)) ())
      (save-last ((#:monitor . val-loss) (#:save-last . #t)) ())
      (pre-existing () ((#:existing . ("epoch=0-step=3.ckpt"))))
      (unformatted ((#:monitor . val-loss) (#:filename . "{epoch}-{val-loss}")) ())
      (every-2-steps ((#:every-n-train-steps . 2) (#:save-top-k . -1)) ((#:accumulate . 2)))
      (max-step-top-2 ((#:monitor . step) (#:mode . max) (#:save-top-k . 2)) ())
      (between-validations ((#:monitor . val-loss) (#:every-n-train-steps . 3) (#:save-top-k . -1))
                           ((#:val-check-interval . 2)))
      (last-only ((#:save-last . #t) (#:save-top-k . 0)) ())
      (min-top-1 ((#:monitor . val-loss)) ())
      (named-last ((#:filename . "last") (#:save-last . #t)) ())
      (named-last-top-2 ((#:monitor . val-loss) (#:filename . "last") (#:save-last . #t)
                         (#:save-top-k . 2))
                        ())
      (repeated-name-top-3 ((#:monitor . val-loss) (#:filename . "{val-loss:.0f}")
                            (#:save-top-k . 3) (#:enable-version-counter? . #f))
                           ())))

  (test-case "T3-L25: model-checkpoint replays Lightning's ModelCheckpoint on a scripted val-loss"
    (define fixture (hash-ref (file->value fixture-path) 'cases))
    (with-temporary-directory (root #:template "replay-~a")
      (for ([c (in-list cases)])
        (match-define (list name kws replay-kws) c)
        (check-equal? (apply-keywords replay replay-kws root (symbol->string name) kws)
                      (hash-ref fixture name)
                      (symbol->string name)))))

  (define (faulted-fit root name n kws #:val-check-interval [interval #f])
    (define dir (build-path root name))
    (make-directory dir)
    (define mc (apply-keywords model-checkpoint (cons (cons '#:dirpath dir) kws)))
    (define writes 0)
    (check-exn #rx"disk: full"
               (lambda ()
                 (parameterize ([current-write-fault
                                 (lambda ()
                                   (set! writes (add1 writes))
                                   (when (= writes n) (error 'write "disk: full")))])
                   (fit (Scripted) (toy-loader 6) #:val (toy-loader 2) #:max-epochs 3
                        #:val-check-interval interval #:num-sanity-val-steps 0 #:logger #f
                        #:callbacks (list mc))))
               (format "~a: write ~a raises" name n))
    mc)

  (define (bookkeeping mc)
    (define state ((callback-hook mc 'state-dict) mc #f))
    (list (name-of (model-checkpoint-best-model-path mc)) (model-checkpoint-best-model-score mc)
          (for/list ([p (in-list (hash-ref state "best_k_models_order"))])
            (cons (name-of p) (hash-ref (model-checkpoint-best-k-models mc) p)))
          (name-of (model-checkpoint-last-model-path mc))
          (name-of (hash-ref state "kth_best_model_path")) (hash-ref state "kth_value")
          (hash-ref state "current_score")))

  (test-case "a top-k save that raises leaves model-checkpoint's bookkeeping as before it"
    (with-temporary-directory (root #:template "save-fault-~a")
      (define monitored (faulted-fit root "monitored" 2 '((#:monitor . val-loss))))
      (check-equal? (bookkeeping monitored)
                    '("epoch=0-step=3.ckpt" 0.5 (("epoch=0-step=3.ckpt" . 0.5)) #f
                      "epoch=0-step=3.ckpt" 0.5 0.5))
      (check-true (file-exists? (model-checkpoint-best-model-path monitored)))
      (define loaded (box #f))
      (void (fit (Scripted) (toy-loader 6) #:val (toy-loader 2) #:max-epochs 2
                 #:num-sanity-val-steps 0 #:logger #f #:ckpt-path 'best
                 #:callbacks (list (lambda-callback
                                    #:on-load-checkpoint
                                    (lambda (_r ckpt) (set-box! loaded (hash-ref ckpt "global_step"))))
                                   monitored)))
      (check-equal? (unbox loaded) 3 "'best resolves to the file that exists")))

  (test-case "an unmonitored save that raises leaves the best path as before it"
    (with-temporary-directory (root #:template "save-fault-~a")
      (check-equal? (bookkeeping (faulted-fit root "unmonitored" 2 '()))
                    '("epoch=0-step=3.ckpt" #f () #f #f +inf.0 #f))))

  (test-case "a last save that raises leaves the last path as before it"
    (with-temporary-directory (root #:template "save-fault-~a")
      (check-equal? (bookkeeping (faulted-fit root "last" 1 '((#:save-top-k . 0)
                                                              (#:save-last . #t))))
                    '(#f #f () #f #f +inf.0 #f))
      (check-equal? (bookkeeping (faulted-fit root "last-after-top" 2 '((#:save-last . #t))))
                    '("epoch=0-step=3.ckpt" #f () #f #f +inf.0 #f))))

  (test-case "a waiting save whose last write raises keeps the top-k save it made"
    (with-temporary-directory (root #:template "save-fault-~a")
      (define mc (faulted-fit root "waiting" 4 '((#:monitor . val-loss) (#:every-n-train-steps . 3)
                                                 (#:save-last . #t))
                              #:val-check-interval 3))
      (define state ((callback-hook mc 'state-dict) mc #f))
      (define score (flsingle 0.3))
      (check-equal? (bookkeeping mc)
                    `("epoch=1-step=6.ckpt" ,score (("epoch=1-step=6.ckpt" . ,score)) "last.ckpt"
                      "epoch=1-step=6.ckpt" ,score ,score))
      (check-true (file-exists? (model-checkpoint-best-model-path mc)))
      (check-equal? (hash-ref state "last_global_step_saved") 6)
      (check-true (hash-ref state "defer_save_until_validation"))))

  (define (fit-small tr mc #:epochs [epochs 2] #:ckpt-path [path #f] #:val? [val? #t]
                     #:more [more '()])
    (apply-keywords fit
                    (append (list (cons '#:max-epochs epochs) (cons '#:logger #f)
                                  (cons '#:ckpt-path path) (list '#:callbacks mc))
                            (if val? (list (cons '#:val (toy-loader 2))) '())
                            more)
                    tr (toy-loader 4)))

  (define (monitoring dir)
    (model-checkpoint #:dirpath dir #:monitor 'val-loss #:save-top-k 2 #:save-last #t))

  (define (restorable mc)
    (define state ((callback-hook mc 'state-dict) mc #f))
    (list (model-checkpoint-best-model-path mc) (model-checkpoint-best-model-score mc)
          (model-checkpoint-best-k-models mc) (model-checkpoint-last-model-path mc)
          (hash-ref state "kth_best_model_path" #f) (hash-ref state "kth_value" #f)))

  (define (warnings-of thunk)
    (define-values (_result warnings)
      (call-with-logged-warnings
       (lambda () (parameterize ([current-error-port (open-output-nowhere)]) (thunk)))))
    warnings)

  (test-case "T3-L26: the same dirpath restores fully, another restores only the best path"
    (with-temporary-directory (root #:template "mc-restore-~a")
      (define dir (build-path root "a"))
      (define mc (monitoring dir))
      (void (fit-small (Small) mc))
      (define path (model-checkpoint-last-model-path mc))
      (define same (monitoring dir))
      (void (fit-small (Small) same #:ckpt-path path))
      (check-equal? (restorable same) (restorable mc))
      (define other (monitoring (build-path root "b")))
      (define warnings (warnings-of (lambda () (fit-small (Small) other #:ckpt-path path))))
      (check-equal? (model-checkpoint-best-model-path other) (model-checkpoint-best-model-path mc))
      (check-equal? (model-checkpoint-best-k-models other) (hash))
      (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"dirpath" w)))))

  (define (saved-at dir hook-epochs #:val? [val? #t] #:more [more '()])
    (define seen (box '()))
    (define ((note! where) r)
      (set-box! seen (cons (list where (run-epoch r) (length (directory-list dir))) (unbox seen))))
    (define mc (model-checkpoint #:dirpath dir #:save-top-k -1))
    (make-directory dir)
    (apply-keywords fit
                    (append (list (cons '#:max-epochs hook-epochs) (cons '#:logger #f)
                                  (list '#:callbacks
                                        (lambda-callback
                                         #:on-train-epoch-end (note! 'epoch-end)
                                         #:on-train-epoch-start (note! 'epoch-start))
                                        mc))
                            (if val? (list (cons '#:val (toy-loader 2))) '())
                            more)
                    (Small) (toy-loader 4))
    (reverse (unbox seen)))

  (test-case "T3-L27: where model-checkpoint saves"
    (with-temporary-directory (root #:template "mc-points-~a")
      (check-equal? (saved-at (build-path root "every") 2)
                    '((epoch-start 0 0) (epoch-end 0 0) (epoch-start 1 1) (epoch-end 1 1))
                    "validation every epoch: at on-train-epoch-end")
      (check-equal? (saved-at (build-path root "second") 2
                              #:more '((#:check-val-every-n-epoch . 2)))
                    '((epoch-start 0 0) (epoch-end 0 0) (epoch-start 1 0) (epoch-end 1 1))
                    "validation every second epoch: at on-validation-end")
      (check-equal? (saved-at (build-path root "none") 2 #:val? #f)
                    '((epoch-start 0 0) (epoch-end 0 0) (epoch-start 1 1) (epoch-end 1 1))
                    "no validation: at the epoch end")))

  (test-case "T3-L27: one save per global step, none under #:fast-dev-run"
    (with-temporary-directory (root #:template "mc-once-~a")
      (define dir (build-path root "once"))
      (define mc (model-checkpoint #:dirpath dir #:save-top-k -1 #:save-on-train-epoch-end #f))
      (void (fit (Small) (toy-loader 8) #:val (toy-loader 2) #:max-epochs 1 #:logger #f
                 #:val-check-interval 1 #:accumulate-grad-batches 2 #:callbacks (list mc)))
      (check-equal? (length (directory-list dir)) 2 "4 validations, 2 global steps")
      (check-false (for/or ([f (in-list (directory-list dir))])
                     (regexp-match? #rx"-v[0-9]" (path->string f))))
      (define fast (build-path root "fast"))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
                 #:fast-dev-run 2 #:callbacks (list (model-checkpoint #:dirpath fast))))
      (check-true (or (not (directory-exists? fast)) (null? (directory-list fast))))))

  (test-case "T3-L6: model-checkpoint leaves the parameters and every random stream as they were"
    (with-temporary-directory (root #:template "mc-pure-~a")
      (define plain (fit-draws '()))
      (define saved (fit-draws (list (model-checkpoint #:dirpath root #:save-top-k -1))))
      (check-not-equal? (hash-ref plain 'cpu-rng) (hash-ref plain 'seeded-rng)
                        "the fit draws from the default stream")
      (check-equal? saved plain)
      (check-equal? (length (filter (lambda (f) (regexp-match? #rx"[.]ckpt$" (path->string f)))
                                    (directory-list root)))
                    3)))

  (test-case (string-append "model-checkpoint: a missing #:monitor key warns while no validation"
                            " has run, then raises")
    (with-temporary-directory (root #:template "mc-absent-~a")
      (define (absent-monitor name)
        (model-checkpoint #:dirpath (build-path root name) #:monitor 'absent))
      (define-values (_run warnings)
        (call-with-logged-warnings
         (lambda ()
           (parameterize ([current-error-port (open-output-nowhere)])
             (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                  #:callbacks (list (absent-monitor "no-val")))))))
      (check-true (for/or ([w (in-list warnings)]) (regexp-match? #rx"absent" w))
                  "without a validation loop it warns")
      (check-exn #rx"absent"
                 (lambda ()
                   (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
                        #:callbacks (list (absent-monitor "val"))))
                 "after a validation loop it raises, naming the key")))

  (test-case "model-checkpoint: a step save whose monitor is missing waits for on-validation-end"
    (with-temporary-directory (dir #:template "mc-deferred-~a")
      (define mc (model-checkpoint #:dirpath dir #:monitor 'val-loss #:save-top-k -1
                                   #:every-n-train-steps 1 #:filename "{step}"))
      (parameterize ([current-error-port (open-output-nowhere)])
        (void (fit (Small) (toy-loader 8) #:val (toy-loader 2) #:max-epochs 1 #:logger #f
                   #:num-sanity-val-steps 0 #:val-check-interval 2 #:callbacks (list mc))))
      (check-equal? (directory-names dir)
                    '("step=2.ckpt" "step=3.ckpt" "step=4.ckpt"))))

  (test-case "model-checkpoint: #:verbose? reports each save on the 'rktorch-train topic"
    (with-temporary-directory (dir #:template "mc-verbose-~a")
      (define receiver (make-log-receiver (current-logger) 'info 'rktorch-train))
      (void (fit (Small) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
                 #:callbacks (list (model-checkpoint #:dirpath dir #:monitor 'val-loss
                                                     #:verbose? #t))))
      (define messages
        (for/list ([event (in-producer (lambda () (sync/timeout 0 receiver)) #f)])
          (vector-ref event 1)))
      (check-true (for/or ([m (in-list messages)])
                    (regexp-match? #rx"Epoch 0, global step 2: val-loss reached" m))))))
