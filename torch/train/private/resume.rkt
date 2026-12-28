#lang racket/base

(require (only-in racket/contract contract-first-order-passes?)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in threading ~>)
         (only-in "../../foreign.rkt" cpu-device dtype shape tensor?)
         (only-in "../../foreign/generator.rkt" current-generator generator-device)
         (only-in "../../nn/grad-scaler.rkt" grad-scaler-state/c load-grad-scaler-state!)
         (only-in "../../nn/optim-state.rkt" load-optimizer-state!)
         (only-in "../../nn/scheduler.rkt" load-scheduler-state!)
         (only-in "../../nn/state-dict.rkt" load-tensors!)
         (only-in "../optimization.rkt" set-hparam! trainer-hparams)
         (only-in "book.rkt" restore-book-state! saved-book-checks)
         (only-in "dispatch.rkt" call-callback call-callbacks call-trainer warn-train!)
         (only-in "format.rkt" read-checkpoint-file saved-model-state)
         (only-in "loader-checks.rkt"
                  check-loader-generators! check-mid-epoch-loader! warn-training-loader-pool!)
         (only-in "mid-epoch-tree.rkt" check-mid-epoch! saved-rng-keys)
         (only-in "path-noted.rkt" with-path-noted)
         (only-in "restore.rkt" check-current-generator! generator-accepts? restore-rng-bundle!)
         (only-in "saved-tree.rkt" fit-loop fit-loop-key full-checkpoint? source tree-ref)
         (only-in "state.rkt"
                  run-book run-callbacks run-device run-entry run-grad-scaler run-loaders
                  run-optimizers run-scheduler-configs run-trainer set-run-batches-stepped!
                  set-run-epoch! set-run-eval-batches! set-run-global-step!)
         (only-in "types.rkt" callback-state-key scheduler-config-scheduler)
         (only-in "value.rkt" string-keyed?))

(provide check-resume-plan!
         checkpoint-source
         restore-modules!
         restore-rng!
         restore-training-state!)

(define (checked-ref who path tree keys ok?)
  (define v (tree-ref tree keys))
  (unless (ok? v)
    (raise-arguments-error
     who "the checkpoint's entry is missing or malformed, so it cannot be resumed"
     "key" (string-join keys ".")
     "path" path))
  v)

(define (metrics-table? h)
  (and (string-keyed? h) (andmap real? (hash-values h))))

(define (states? v)
  (and (list? v) (andmap hash? v)))

(define (racket-generator-state? v)
  (and (list? v)
       (with-handlers ([exn:fail? (lambda (_) #f)])
         (~> (list->vector v) vector->pseudo-random-generator pseudo-random-generator?))))

(define ((device-stream-state? type) v)
  (and (tensor? v)
       (eq? (dtype v) 'uint8)
       (if (equal? type "cuda")
           (equal? (shape v) '(16))
           (= 1 (length (shape v))))))

(define rng-streams '("cpu" "current_generator" "loaders" "racket"))

(define (saved-generator? v)
  (match v
    [#f #t]
    [(hash-table ("device" _) ("state" (? tensor?))) #t]
    [_ #f]))

(define (scaler-state? v)
  (contract-first-order-passes? grad-scaler-state/c v))

(define (check-rng! check! keys)
  (define bundle (check! keys hash?))
  (define (check-stream! name ok?) (check! (append keys (list name)) ok?))
  (check-stream! "racket" racket-generator-state?)
  (check-stream! "cpu" (generator-accepts? (cpu-device)))
  (for ([type (in-list (remove* rng-streams (hash-keys bundle)))])
    (check-stream! type (device-stream-state? type)))
  (check-stream! "current_generator"
                 (lambda (v) (and (hash-has-key? bundle "current_generator") (saved-generator? v))))
  bundle)

(define (check-live-generator! check! path keys saved)
  (check-current-generator! saved path)
  (when saved
    (check! (append keys '("current_generator" "state"))
            (~> (current-generator) generator-device generator-accepts?))))

(define (check-book! check!)
  (for ([book-check (in-list saved-book-checks)])
    (match-define (cons keys ok?) book-check)
    (check! (cons "metric_book" keys) ok?)))

(define (check-training-state! check! path tree)
  (when (full-checkpoint? tree)
    (check! '("optimizer_states") states?)
    (check! '("lr_schedulers") states?)
    (for ([keys (in-list (saved-rng-keys tree))])
      (define bundle (check-rng! check! keys))
      (check-live-generator! check! path keys (hash-ref bundle "current_generator"))))
  (when (hash-has-key? tree "metric_book")
    (check-book! check!))
  (when (hash-has-key? tree "MixedPrecision")
    (check! '("MixedPrecision") scaler-state?)))

(define ((tree-checker path tree) keys ok?)
  (checked-ref 'fit path tree keys ok?))

(define (check-resumable! path tree)
  (define check! (tree-checker path tree))
  (check! '("global_step") exact-nonnegative-integer?)
  (check! '("callback_metrics") metrics-table?)
  (for ([key (in-list '("epoch" "batches_that_stepped" "eval_batches"))])
    (check! (fit-loop-key key) exact-nonnegative-integer?))
  (check! (fit-loop-key "epoch_end_logged") boolean?)
  (check-training-state! check! path tree)
  (match (check! (fit-loop-key "phase") string?)
    [(or "epoch-end" "fit-end") (void)]
    [(and phase (or "batch-end" "validation-end" "exception"))
     (check-mid-epoch! check! path tree phase)]
    [phase
     (raise-arguments-error
      'fit (string-append "the checkpoint was saved outside an epoch end, a batch end, a validation"
                          " end, an exception and the fit's end, so it cannot be resumed")
      "phase" phase
      "path" path)]))

(define (resumed-epoch tree)
  (match-define (hash-table ("phase" phase) ("epoch" saved)) (fit-loop tree))
  (if (equal? phase "epoch-end") (add1 saved) saved))

(define (check-resume-plan! ckpt max-epochs train val train-count)
  (match-define (source path tree) ckpt)
  (define epoch (resumed-epoch tree))
  (when (and max-epochs (> epoch max-epochs))
    (raise-arguments-error
     'fit (format "the checkpoint resumes at epoch ~a, past #:max-epochs ~a" epoch max-epochs)
     "path" path))
  (check-mid-epoch-loader! path tree train train-count)
  (check-loader-generators! (tree-checker path tree) path tree (hash "train" train "val" val))
  (warn-training-loader-pool! path tree train))

(define (checkpoint-source who path)
  (define tree (read-checkpoint-file who path))
  (checked-ref who path tree '("trainer_hparams") string-keyed?)
  (when (eq? who 'fit)
    (check-resumable! path tree))
  (source path tree))

(define (warn-orphan-callbacks! r states)
  (define orphans
    (sort (remove* (map callback-state-key (run-callbacks r)) (hash-keys states)) string<?))
  (unless (null? orphans)
    (warn-train! (format (string-append "~a: the checkpoint holds state for callbacks this run"
                                        " does not have, which is ignored: ~s")
                         (run-entry r) orphans))))

(define (restore-callbacks! r tree)
  (match (hash-ref tree "callbacks" #f)
    [#f (void)]
    [states
     (define cbs (run-callbacks r))
     (define resuming? (eq? (run-entry r) 'fit))
     (when resuming?
       (warn-orphan-callbacks! r states))
     (call-callbacks r 'on-load-checkpoint cbs tree)
     (when resuming?
       (for ([cb (in-list cbs)])
         (define key (callback-state-key cb))
         (when (hash-has-key? states key)
           (call-callback r cb 'load-state! (list (hash-ref states key))))))]))

(define (restore-hparams! r tree)
  (define tr (run-trainer r))
  (define fields (trainer-hparams tr))
  (for ([(name v) (in-hash (hash-ref tree "trainer_hparams"))])
    (define field (string->symbol name))
    (if (hash-has-key? fields field)
        (set-hparam! tr field v)
        (warn-train! (format (string-append "~a: the checkpoint's hyperparameter ~a is not a"
                                            " define-hparams field of this trainer, so it is"
                                            " ignored")
                             (run-entry r) field)))))

(define (call-with-hparams-put-back-on-escape tr thunk)
  (define before (trainer-hparams tr))
  (with-handlers ([(lambda (_) #t)
                   (lambda (e)
                     (for ([(field v) (in-hash before)])
                       (set-hparam! tr field v))
                     (raise e))])
    (thunk)))

(define (restore-modules! r ckpt)
  (match-define (source path tree) ckpt)
  (define tr (run-trainer r))
  (call-with-hparams-put-back-on-escape
   tr
   (lambda ()
     (restore-hparams! r tree)
     (call-trainer r 'on-load-checkpoint tree)
     (with-path-noted path (load-tensors! tr (saved-model-state tree)))))
  (restore-callbacks! r tree))

(define (restore-each! path tree key what targets load!)
  (define states
    (hash-ref tree key
              (lambda ()
                (raise-arguments-error
                 'fit (format (string-append "trying to restore ~a state, but the checkpoint"
                                             " contains only the model; it was probably saved"
                                             " with #:weights-only? #t")
                              what)
                 "path" path))))
  (unless (= (length states) (length targets))
    (raise-arguments-error
     'fit (format "~a states: the checkpoint holds ~a and the trainer configures ~a"
                  what (length states) (length targets))
     "path" path))
  (for ([target (in-list targets)] [state (in-list states)])
    (with-path-noted path (load! target state))))

(define (warn-inexact-resume! path)
  (~> (string-append "fit: the checkpoint ~a was saved before or during the trainer's"
                     " on-train-epoch-end; values logged there after the save are not in the"
                     " file, so the resume may not be exact; for an exact resume save from a"
                     " #:kind checkpoint callback listed after every callback that logs in"
                     " on-train-epoch-end")
      (format path)
      warn-train!))

(define (restore-training-state! r ckpt)
  (match-define (source path tree) ckpt)
  (define scaler (run-grad-scaler r))
  (define scaler-state (hash-ref tree "MixedPrecision" #f))
  (when (and scaler scaler-state)
    (with-path-noted path (load-grad-scaler-state! scaler scaler-state)))
  (define loop (fit-loop tree))
  (match-define (hash-table ("phase" phase) ("batches_that_stepped" stepped)
                            ("eval_batches" evals))
    loop)
  (unless (hash-ref loop "epoch_end_logged" #t)
    (warn-inexact-resume! path))
  (set-run-epoch! r (resumed-epoch tree))
  (set-run-global-step! r (hash-ref tree "global_step"))
  (set-run-batches-stepped! r stepped)
  (set-run-eval-batches! r evals)
  (with-path-noted path
    (restore-book-state! (run-book r)
                         (hash-ref tree "callback_metrics")
                         (hash-ref tree "metric_book" #f)
                         #:close-train-epoch? (equal? phase "epoch-end")
                         #:abandon-eval-epoch? (equal? phase "exception")))
  (define tr (run-trainer r))
  (restore-each! path tree "optimizer_states" "optimizer" (run-optimizers r)
                 (lambda (opt state) (load-optimizer-state! opt tr state)))
  (restore-each! path tree "lr_schedulers" "scheduler"
                 (map scheduler-config-scheduler (run-scheduler-configs r))
                 load-scheduler-state!))

(define (restore-rng! r ckpt)
  (match-define (source path tree) ckpt)
  (with-path-noted path
    (restore-rng-bundle! (hash-ref tree "rng") (run-device r) #:loaders (run-loaders r))))
