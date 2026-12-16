#lang racket/base

(require (only-in racket/match match match* match-define)
         (only-in threading ~>)
         (only-in "saved-tree.rkt" fit-loop fit-loop-key source)
         (only-in "state.rkt"
                  epoch-schedule-train-count run-accumulate run-epoch-start-rng run-schedule
                  run-window-finished?))

(provide (struct-out resume-point)
         check-mid-epoch!
         epoch-start-rng-keys
         saved-resume-point
         tree-with-epoch-start
         window-end?)

(struct resume-point (path phase batch next accumulate batch-count epoch-start rng))

(define (mid-epoch-loop? tree)
  (hash-has-key? (fit-loop tree) "batch_index"))

(define (epoch-start-rng-keys tree)
  (if (mid-epoch-loop? tree) (list (fit-loop-key "epoch_start_rng")) '()))

(define (window-end? i accumulate batch-count)
  (or (= i (sub1 batch-count)) (~> (add1 i) (modulo accumulate) zero?)))

(define (tree-with-epoch-start r tree)
  (if (mid-epoch-loop? tree)
      (hash-set tree "loops"
                (hash "fit_loop"
                      (hash-set* (fit-loop tree)
                                 "epoch_start_rng" (run-epoch-start-rng r)
                                 "window_finished" (run-window-finished? r)
                                 "accumulate_grad_batches" (run-accumulate r)
                                 "num_training_batches"
                                 (~> r run-schedule epoch-schedule-train-count))))
      tree))

(define (check-mid-epoch! check! path tree phase)
  (when (and (equal? phase "exception") (not (mid-epoch-loop? tree)))
    (raise-arguments-error
     'fit (string-append "the checkpoint was saved on an exception outside a training batch, so"
                         " it holds no batch to resume at")
     "path" path))
  (define i (check! (fit-loop-key "batch_index") exact-nonnegative-integer?))
  (when (hash-has-key? tree "optimizer_states")
    (check! (fit-loop-key "window_finished")
            (lambda (v) (and (boolean? v) (hash-has-key? (fit-loop tree) "window_finished"))))
    (check! (fit-loop-key "accumulate_grad_batches") exact-positive-integer?)
    (define n (check! (fit-loop-key "num_training_batches") exact-positive-integer?))
    (check! (fit-loop-key "batch_index") (lambda (_) (< i n)))))

(define (saved-resume-point checkpoint)
  (match-define (source path tree) checkpoint)
  (match (fit-loop tree)
    [(hash-table ("phase" phase) ("batch_index" i) ("window_finished" finished?)
                 ("accumulate_grad_batches" a) ("num_training_batches" n)
                 ("epoch_start_rng" start))
     (define-values (reached next)
       (match* (phase finished?)
         [("exception" #t) (values "validation-end" (add1 i))]
         [("exception" #f) (values phase (- i (modulo i a)))]
         [(_ _) (values phase (add1 i))]))
     (resume-point path reached i next a n start (hash-ref tree "rng"))]
    [_ #f]))
