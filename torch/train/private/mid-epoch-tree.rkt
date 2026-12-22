#lang racket/base

(require (only-in racket/match match match-define)
         (only-in threading ~>)
         (only-in (submod "../../data/loader.rkt" private) dataloader-prefetch dataloader-workers)
         (only-in "saved-tree.rkt" fit-loop fit-loop-key full-checkpoint? source)
         (only-in "state.rkt"
                  epoch-schedule-train-count run-accumulate run-batches-drawn run-epoch-start-rng
                  run-loaders run-resume-rng run-resumes-as run-schedule run-skip-window?
                  run-stepped? run-window-eval-batches))

(provide (struct-out resume-point)
         check-mid-epoch!
         loader-pool
         saved-resume-point
         saved-rng-keys
         tree-with-epoch-start
         window-end?)

(struct resume-point
  (path phase batch drawn next accumulate batch-count skip-window? stepped? epoch-start rng))

(define exception-resumes-as '("window-start" "batch-end" "validation-end"))

(define (mid-epoch-loop? tree)
  (hash-has-key? (fit-loop tree) "batch_index"))

(define (saved-rng-keys tree)
  (append '(("rng"))
          (if (mid-epoch-loop? tree) (list (fit-loop-key "epoch_start_rng")) '())
          (if (hash-has-key? (fit-loop tree) "resume_rng")
              (list (fit-loop-key "resume_rng"))
              '())))

(define (loader-pool loader)
  (hash "workers" (dataloader-workers loader) "prefetch" (dataloader-prefetch loader)))

(define (window-end? i accumulate batch-count)
  (or (= i (sub1 batch-count)) (~> (add1 i) (modulo accumulate) zero?)))

(define (exception? loop)
  (equal? (hash-ref loop "phase") "exception"))

(define (restarts-window? loop)
  (and (exception? loop) (equal? (hash-ref loop "resumes_as") "window-start")))

(define (with-resumed-phase r loop)
  (define phased (hash-set loop "resumes_as" (run-resumes-as r)))
  (define counted
    (if (restarts-window? phased)
        (hash-set phased "eval_batches" (run-window-eval-batches r))
        phased))
  (match (run-resume-rng r)
    [#f counted]
    [bundle (hash-set counted "resume_rng" bundle)]))

(define (tree-with-epoch-start r tree)
  (cond
    [(mid-epoch-loop? tree)
     (define loop
       (hash-set* (fit-loop tree)
                  "epoch_start_rng" (run-epoch-start-rng r)
                  "accumulate_grad_batches" (run-accumulate r)
                  "num_training_batches" (~> r run-schedule epoch-schedule-train-count)
                  "batches_drawn" (run-batches-drawn r)
                  "training_loader" (~> r run-loaders (hash-ref "train") loader-pool)
                  "skip_window" (run-skip-window? r)
                  "stepped" (run-stepped? r)))
     (hash-set tree "loops"
               (hash "fit_loop" (if (exception? loop) (with-resumed-phase r loop) loop)))]
    [else tree]))

(define (check-mid-epoch! check! path tree phase)
  (when (and (equal? phase "exception") (not (mid-epoch-loop? tree)))
    (raise-arguments-error
     'fit (string-append "the checkpoint was saved on an exception outside a training batch, so"
                         " it holds no batch to resume at")
     "path" path))
  (define i (check! (fit-loop-key "batch_index") exact-nonnegative-integer?))
  (when (full-checkpoint? tree)
    (when (equal? phase "exception")
      (check! (fit-loop-key "resumes_as") (lambda (v) (member v exception-resumes-as))))
    (check! (fit-loop-key "accumulate_grad_batches") exact-positive-integer?)
    (define n (check! (fit-loop-key "num_training_batches") exact-positive-integer?))
    (check! (fit-loop-key "batch_index") (lambda (_) (< i n)))
    (when (hash-has-key? (fit-loop tree) "batches_drawn")
      (define least (if (restarts-window? (fit-loop tree)) i (add1 i)))
      (check! (fit-loop-key "batches_drawn") (lambda (v) (and (exact-integer? v) (<= least v n)))))
    (when (hash-has-key? (fit-loop tree) "training_loader")
      (define pool-key (fit-loop-key "training_loader"))
      (check! pool-key hash?)
      (check! (append pool-key '("workers")) exact-nonnegative-integer?)
      (check! (append pool-key '("prefetch")) exact-positive-integer?))
    (for ([flag (in-list '("skip_window" "stepped"))])
      (check! (fit-loop-key flag)
              (lambda (v) (and (boolean? v) (hash-has-key? (fit-loop tree) flag)))))))

(define (saved-resume-point checkpoint)
  (match-define (source path tree) checkpoint)
  (define loop (fit-loop tree))
  (match loop
    [(hash-table ("phase" saved-at) ("batch_index" i) ("accumulate_grad_batches" a)
                 ("num_training_batches" n) ("skip_window" skip?) ("stepped" stepped?)
                 ("epoch_start_rng" start))
     (define phase (if (exception? loop) (hash-ref loop "resumes_as") saved-at))
     (define restarts? (restarts-window? loop))
     (define resume-rng (hash-ref loop "resume_rng" #f))
     (define batch (if restarts? (- i (modulo i a)) i))
     (define next (if restarts? batch (add1 i)))
     (define drawn (if resume-rng next (hash-ref loop "batches_drawn" (add1 i))))
     (resume-point path phase batch drawn next a n skip? stepped? start
                   (or resume-rng (hash-ref tree "rng")))]
    [_ #f]))
