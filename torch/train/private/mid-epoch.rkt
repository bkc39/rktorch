#lang racket/base

(require (only-in racket/match == match match-define)
         (only-in racket/unsafe/ops unsafe-struct*-ref)
         (only-in threading ~>)
         (only-in "book.rkt" read-steps!)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "restore.rkt" restore-rng-bundle! rng-bundle)
         (only-in "saved-tree.rkt" fit-loop fit-loop-key with-path-noted)
         (only-in "state.rkt"
                  epoch-schedule-train-count run-accumulate run-book run-device
                  run-epoch-start-rng run-schedule set-run-accumulate! set-run-epoch-start-rng!))

(provide (struct-out resume-point)
         check-mid-epoch!
         check-mid-epoch-loader!
         drain-steps!
         epoch-start-rng-keys
         note-epoch-start!
         replay-saved-batches!
         restore-epoch-start!
         saved-resume-point
         with-epoch-start)

(struct resume-point (path phase batch next accumulate batch-count epoch-start rng))

(define (loader-generator loader) (unsafe-struct*-ref loader 5))

(define (loader-workers loader) (unsafe-struct*-ref loader 6))

(define (mid-epoch-loop? tree)
  (hash-has-key? (fit-loop tree) "batch_index"))

(define (epoch-start-rng-keys tree)
  (if (mid-epoch-loop? tree) (list (fit-loop-key "epoch_start_rng")) '()))

(define (note-epoch-start! r)
  (set-run-epoch-start-rng! r (rng-bundle (run-device r))))

(define (with-epoch-start r tree)
  (if (mid-epoch-loop? tree)
      (hash-set tree "loops"
                (hash "fit_loop"
                      (hash-set* (fit-loop tree)
                                 "epoch_start_rng" (run-epoch-start-rng r)
                                 "accumulate_grad_batches" (run-accumulate r)
                                 "num_training_batches"
                                 (~> r run-schedule epoch-schedule-train-count))))
      tree))

(define (check-mid-epoch! check! path tree phase)
  (unless (or (mid-epoch-loop? tree) (not (equal? phase "exception")))
    (raise-arguments-error
     'fit (string-append "the checkpoint was saved on an exception outside a training batch, so"
                         " it holds no batch to resume at")
     "path" path))
  (define i (check! (fit-loop-key "batch_index") exact-nonnegative-integer?))
  (when (hash-has-key? tree "optimizer_states")
    (check! (fit-loop-key "accumulate_grad_batches") exact-positive-integer?)
    (define n (check! (fit-loop-key "num_training_batches") exact-positive-integer?))
    (check! (fit-loop-key "batch_index") (lambda (_) (< i n)))))

(define (check-mid-epoch-loader! path tree train train-count)
  (define loop (fit-loop tree))
  (when (mid-epoch-loop? tree)
    (unless (zero? (loader-workers train))
      (raise-arguments-error
       'fit (string-append "a mid-epoch checkpoint resumes by replaying the epoch's batches up to"
                           " the saved one, which a loader with #:workers cannot do yet; resume"
                           " with #:workers 0 or from an epoch-end checkpoint")
       "#:workers" (loader-workers train)
       "path" path))
    (match (hash-ref loop "num_training_batches" #f)
      [(or #f (== train-count =)) (void)]
      [saved
       (raise-arguments-error
        'fit (string-append "the mid-epoch checkpoint was saved with another number of training"
                            " batches per epoch, so its batch cannot be found again")
        "saved batches" saved
        "batches now" train-count
        "path" path)])))

(define (saved-resume-point path tree)
  (match (fit-loop tree)
    [(hash-table ("phase" phase) ("batch_index" i) ("accumulate_grad_batches" a)
                 ("num_training_batches" n) ("epoch_start_rng" start))
     (define next (if (equal? phase "exception") (- i (modulo i a)) (add1 i)))
     (resume-point path phase i next a n start (hash-ref tree "rng"))]
    [_ #f]))

(define (mid-window? point)
  (match-define (resume-point _ phase i _ a n _ _) point)
  (not (or (equal? phase "exception")
           (= i (sub1 n))
           (~> (add1 i) (modulo a) zero?))))

(define (warn-mid-window! point)
  (match-define (resume-point path _ i _ a _ _ _) point)
  (~> (string-append "fit: the checkpoint ~a was saved after batch ~a, inside a"
                     " gradient-accumulation window of ~a batches; the window's gradients are not"
                     " in the file, so it steps on the gradients of its remaining batches and the"
                     " resume is not exact")
      (format path i a)
      warn-train!))

(define (warn-loader-generator! point)
  (~> (string-append "fit: the training loader draws from its own #:generator, whose state at"
                     " the epoch's start the checkpoint ~a does not hold; the resume is exact only"
                     " if a callback restores it")
      (format (resume-point-path point))
      warn-train!))

(define (restore-epoch-start! r point train)
  (set-run-accumulate! r (resume-point-accumulate point))
  (set-run-epoch-start-rng! r (resume-point-epoch-start point))
  (when (mid-window? point)
    (warn-mid-window! point))
  (when (loader-generator train)
    (warn-loader-generator! point))
  (with-path-noted (resume-point-path point)
    (restore-rng-bundle! (resume-point-epoch-start point) (run-device r))))

(define (replay-saved-batches! r point batch)
  (for ([k (in-range (resume-point-next point))])
    (void (batch k)))
  (with-path-noted (resume-point-path point)
    (restore-rng-bundle! (resume-point-rng point) (run-device r))))

(define (drain-steps! r loop _step)
  (~> (run-book r) (read-steps! loop) void))
