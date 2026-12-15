#lang racket/base

(require (only-in racket/list drop first second take)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/port open-output-nowhere)
         rackunit
         (only-in torch ~> cpu-device cuda-available? cuda-device use-deterministic-algorithms!)
         (only-in torch/private/util with-temporary-directory)
         (only-in torch/scribblings/examples/20-fashion-mnist fashion-recipe)
         (only-in torch/tests/private/python-env tol)
         (only-in torch/tests/private/switches within/switches-restored)
         (only-in torch/tests/private/trainer-kit call-with-logged-warnings)
         (only-in torch/train lambda-callback model-checkpoint read-checkpoint run-global-step)
         (only-in "fashion-mnist-kit.rkt" state-of traced twin-json)
         (only-in "lightning-trace.rkt"
                  check-close trace-events trace-labels trace-losses trace-lrs trace-recorder
                  trace-rows))

(provide chapter-splits
         check-cuda-resume
         check-resumes
         check-twin-resume
         twin-splits)

(define at-step-12 "at step 12, after batch 8 of 16 in epoch 2")
(define at-epoch-end "at the end of epoch 1")

(define chapter-splits
  `((,at-step-12 ("batch-end" . 12))
    (,at-epoch-end ("epoch-end" . 8))
    ("at step 8, after the last batch of epoch 1" ("batch-end" . 8))
    ("at step 4, after batch 8 of 16 in epoch 1" ("batch-end" . 4))))

(define twin-splits
  (hasheq 'epoch at-epoch-end 'step at-step-12))

(define (checkpointers dir)
  (list (model-checkpoint #:dirpath (build-path dir "epochs") #:filename "{epoch}"
                          #:save-top-k -1)
        (model-checkpoint #:dirpath (build-path dir "steps") #:filename "{step}"
                          #:save-top-k -1 #:every-n-train-steps 4)))

(define (split-key tree)
  (match-define (hash-table ("phase" phase)) (~> tree (hash-ref "loops") (hash-ref "fit_loop")))
  (cons phase (hash-ref tree "global_step")))

(define (cut-marker tr)
  (define cuts (make-hash))
  (define pending #f)
  (define (cut! _r . _)
    (when pending
      (hash-set! cuts pending (length (trace-events tr)))
      (set! pending #f)))
  (values cuts
          (lambda-callback #:on-save-checkpoint (lambda (_r tree) (set! pending (split-key tree)))
                           #:on-validation-start cut!
                           #:on-train-batch-start cut!
                           #:on-train-epoch-end cut!
                           #:on-train-end cut!)))

(define (saved-files dir)
  (for*/hash ([sub (in-list '("epochs" "steps"))]
              [name (in-list (directory-list (build-path dir sub)))])
    (define path (build-path dir sub name))
    (values (split-key (read-checkpoint path)) path)))

(define (value-count v)
  (match v
    [(? real?) 1]
    [(? hash?) (value-count (hash-values v))]
    [(cons a d) (+ (value-count a) (value-count d))]
    [_ 0]))

(define (expected-warning? message)
  (regexp-match? #rx"model-checkpoint: checkpoint directory .* exists and is not empty$" message))

(define (quietly thunk)
  (define-values (outcome warnings)
    (parameterize ([current-error-port (open-output-nowhere)])
      (call-with-logged-warnings (lambda () (with-handlers ([exn:fail? values]) (thunk))))))
  (when (exn:fail? outcome)
    (raise outcome))
  (values outcome warnings))

(define (check-resumes label device precision splits #:straight [straight #f])
  (with-temporary-directory (root #:template "fashion-resume-~a")
    (define tr (trace-recorder))
    (define-values (cuts marker) (cut-marker tr))
    (define-values (saved-run saved-classifier)
      (let-values ([(_tr r classifier _stepping _rows)
                    (traced device precision #:recorder tr
                            #:callbacks (cons marker (checkpointers root)))])
        (values r classifier)))
    (define saved-events (trace-events tr))
    (define saved-state (state-of saved-classifier))
    (when straight
      (match-define (cons straight-tr straight-state) straight)
      (test-case (format "T3-L6: ~a: the saving fit is the straight fit, bit for bit" label)
        (check-equal? saved-events (trace-events straight-tr))
        (check-equal? saved-state straight-state)))
    (define files (saved-files root))
    (for/hash ([split (in-list splits)])
      (match-define (list name key) split)
      (define-values (resumed warnings)
        (quietly
         (lambda ()
           (define-values (resumed-tr r classifier _stepping _rows)
             (traced device precision #:callbacks (checkpointers root)
                     #:ckpt-path (hash-ref files key)))
           (list resumed-tr r classifier))))
      (match-define (list resumed-tr r classifier) resumed)
      (define expected (drop saved-events (hash-ref cuts key)))
      (define events (trace-events resumed-tr))
      (test-case (format "T3-L32 ~a: resumed ~a equals the straight fit, bit for bit" label name)
        (check-equal? (run-global-step r) (run-global-step saved-run) "the global step")
        (check-equal? (state-of classifier) saved-state "parameters and buffers")
        (check-equal? events expected "labels, losses, rates, norms and rows from the split on")
      (check-equal? (filter (lambda (m) (not (expected-warning? m))) warnings) '()
                      "warnings"))
      (printf "[20-fashion-mnist] ~a resumed ~a: ~a events and ~a values compared\n"
              label name (length events) (+ (value-count events) (value-count saved-state)))
      (values name resumed-tr))))

(define (mean xs)
  (/ (apply + xs) (length xs)))

(define (check-twin-resume at ours)
  (define json (twin-json (cpu-device) '32-true 'fixture 2 #:resume-at at))
  (define resumed (hash-ref json 'resumed))
  (define (tail k)
    (define xs (hash-ref json k))
    (drop xs (- (length xs) (length (hash-ref resumed k)))))
  (define without-epoch-mean
    (match-lambda [(list step m) (list step (hash-remove m 'train/loss_epoch))]))
  (define (comparable-rows rows)
    (if (eq? at 'step) (map without-epoch-mean rows) rows))
  (test-case (format "T3-L32 (c): the twin resumed at ~a is its own straight fit, exactly" at)
    (for ([k (in-list '(labels lrs rows))]
          [ours-of (in-list (list trace-labels trace-lrs trace-rows))])
      (check-equal? (length (hash-ref resumed k)) (length (ours-of ours)) (format "~a count" k)))
    (check-equal? (map first (hash-ref resumed 'rows)) (map first (trace-rows ours)) "row steps")
    (for ([k (in-list '(labels losses lrs norms scales))])
      (check-equal? (hash-ref resumed k) (tail k) (symbol->string k)))
    (check-equal? (hash-ref resumed 'state) (hash-ref json 'state) "state")
    (check-equal? (comparable-rows (hash-ref resumed 'rows)) (comparable-rows (tail 'rows)) "rows"))
  (when (eq? at 'step)
    (test-case "T3-L32 (c): Lightning's resumed epoch mean covers only the batches after the split"
      (match-define (list _ epoch-row) (last-row (hash-ref resumed 'rows)))
      (define batch-mean
        (~> resumed (hash-ref 'losses) mean (* (hash-ref fashion-recipe 'accumulate))))
      (check-close "train/loss_epoch" (list (hash-ref epoch-row 'train/loss_epoch)) (list batch-mean)
                   1e-6)))
  (test-case (format "T3-L32 (c): our fit resumed at ~a is the twin's" at)
    (check-close "losses" (trace-losses ours) (hash-ref resumed 'losses) tol)))

(define (last-row rows)
  (for/last ([row (in-list rows)] #:when (hash-has-key? (second row) 'train/loss_epoch))
    row))

(define (check-cuda-resume)
  (cond
    [(not (cuda-available?)) (displayln "[20-fashion-mnist] (c) resumed skipped: no CUDA device")]
    [else
     (within/switches-restored
      900
      (lambda ()
        (use-deterministic-algorithms! #t)
        (void (check-resumes "16-mixed on cuda" (cuda-device) '16-mixed
                             (take chapter-splits 1)))))]))
