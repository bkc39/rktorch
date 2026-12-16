#lang racket/base

(require (only-in racket/list drop filter-not first second take take-right)
         (only-in racket/match match match-define match-lambda)
         rackunit
         (only-in torch ~> cpu-device cuda-device)
         (only-in torch/private/util with-temporary-directory)
         (only-in torch/scribblings/examples/20-fashion-mnist fashion-recipe)
         (only-in torch/tests/private/python-env tol)
         (only-in torch/tests/private/switches call-with-deterministic-cuda)
         (only-in torch/tests/private/trainer-kit call-with-logged-warnings call-with-quiet-stderr)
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

(struct saved-fit (events global-step state cuts files))

(define (saving-fit device precision root)
  (define tr (trace-recorder))
  (define-values (cuts marker) (cut-marker tr))
  (define-values (_tr r classifier _stepping _rows)
    (traced device precision #:recorder tr #:callbacks (cons marker (checkpointers root))))
  (saved-fit (trace-events tr) (run-global-step r) (state-of classifier) cuts (saved-files root)))

(struct resumed (trace run classifier warnings))

(define (resumed-fit device precision root file)
  (define-values (fit warnings)
    (call-with-quiet-stderr
     (lambda ()
       (call-with-logged-warnings
        (lambda ()
          (define-values (tr r classifier _stepping _rows)
            (traced device precision #:callbacks (checkpointers root) #:ckpt-path file))
          (resumed tr r classifier '()))))))
  (struct-copy resumed fit [warnings warnings]))

(define (check-straight label saved events state)
  (test-case (format "T3-L6: ~a: the saving fit is the straight fit, bit for bit" label)
    (check-equal? (saved-fit-events saved) events)
    (check-equal? (saved-fit-state saved) state)))

(define (check-resume-law label name key saved fit)
  (match-define (saved-fit saved-events global-step state cuts _files) saved)
  (match-define (resumed tr r classifier warnings) fit)
  (define events (trace-events tr))
  (test-case (format "T3-L32 ~a: resumed ~a equals the straight fit, bit for bit" label name)
    (check-equal? (run-global-step r) global-step "the global step")
    (check-equal? (state-of classifier) state "parameters and buffers")
    (check-equal? events (drop saved-events (hash-ref cuts key))
                  "labels, losses, rates, norms and rows from the split on")
    (check-equal? (filter-not expected-warning? warnings) '() "warnings"))
  (printf "[20-fashion-mnist] ~a resumed ~a: ~a events and ~a values compared\n"
          label name (length events) (+ (value-count events) (value-count state))))

(define (check-resumes label device precision splits
                       #:straight-trace [straight-trace #f]
                       #:straight-classifier [straight-classifier #f])
  (with-temporary-directory (root #:template "fashion-resume-~a")
    (define saved (saving-fit device precision root))
    (when straight-trace
      (check-straight label saved (trace-events straight-trace) (state-of straight-classifier)))
    (for/hash ([split (in-list splits)])
      (match-define (list name key) split)
      (define fit (resumed-fit device precision root (hash-ref (saved-fit-files saved) key)))
      (check-resume-law label name key saved fit)
      (values name (resumed-trace fit)))))

(define (mean xs)
  (/ (apply + xs) (length xs)))

(define (last-row rows)
  (for/last ([row (in-list rows)] #:when (hash-has-key? (second row) 'train/loss_epoch))
    row))

(define without-epoch-mean
  (match-lambda [(list step m) (list step (hash-remove m 'train/loss_epoch))]))

(define (check-twin-resume at ours)
  (define json (twin-json (cpu-device) '32-true 'fixture 2 #:resume-at at))
  (match-define (hash-table ('resumed resumed)) json)
  (match-define (hash-table ('rows rows) ('losses losses) ('state state)) resumed)
  (define (tail k)
    (take-right (hash-ref json k) (length (hash-ref resumed k))))
  (define (comparable-rows rs)
    (if (eq? at 'step) (map without-epoch-mean rs) rs))
  (test-case (format "T3-L32 (c): the twin resumed at ~a is its own straight fit, exactly" at)
    (for ([(k ours-of) (in-hash (hasheq 'labels trace-labels 'lrs trace-lrs 'rows trace-rows))])
      (check-equal? (length (hash-ref resumed k)) (length (ours-of ours)) (format "~a count" k)))
    (check-equal? (map first rows) (map first (trace-rows ours)) "row steps")
    (for ([k (in-list '(labels losses lrs norms scales))])
      (check-equal? (hash-ref resumed k) (tail k) (symbol->string k)))
    (check-equal? state (hash-ref json 'state) "state")
    (check-equal? (comparable-rows rows) (comparable-rows (tail 'rows)) "rows"))
  (when (eq? at 'step)
    (test-case "T3-L32 (c): Lightning's resumed epoch mean covers only the batches after the split"
      (match-define (list _ epoch-row) (last-row rows))
      (define batch-mean (* (hash-ref fashion-recipe 'accumulate) (mean losses)))
      (check-close "train/loss_epoch" (list (hash-ref epoch-row 'train/loss_epoch)) (list batch-mean)
                   1e-6)))
  (test-case (format "T3-L32 (c): our fit resumed at ~a is the twin's" at)
    (check-close "losses" (trace-losses ours) losses tol)))

(define (check-cuda-resume)
  (call-with-deterministic-cuda
   900
   #:skipped "[20-fashion-mnist] (c) resumed skipped: no CUDA device"
   (lambda ()
     (define device (cuda-device))
     (define-values (tr _r classifier _stepping _rows) (traced device '16-mixed))
     (void (check-resumes "16-mixed on cuda" device '16-mixed (take chapter-splits 1)
                          #:straight-trace tr #:straight-classifier classifier)))))
