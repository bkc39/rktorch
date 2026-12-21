#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
         (only-in racket/contract/base ->* ->i and/c hash/c not/c or/c)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match* match-define struct*)
         (only-in racket/math infinite? nan?)
         (only-in racket/path file-name-from-path)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../foreign/raw/fault.rkt" native-faulted)
         (only-in "../private/contract.rkt" supplied-or)
         (only-in "checkpoint.rkt" save-checkpoint!)
         (only-in "private/checkpoint-names.rkt" checkpoint-template? python-repr)
         (only-in "private/checkpoint-paths.rkt"
                  absent candidate complete-directory free-path remove-checkpoint! nonempty)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/state.rkt"
                  epoch-schedule-train-count epoch-schedule-val-count epoch-schedule-val-every
                  epoch-schedule-val-interval run-batch-index run-ckpt-path run-current-stage
                  run-entry run-epoch run-global-step run-restoring? run-schedule run-trainer)
         (only-in "private/top-k.rkt" in-top-k? put ranked without)
         (only-in "private/types.rkt" define-named-contract trainer-automatic?)
         (only-in "run.rkt" run-metrics)
         (only-in "trainer.rkt"
                  define-best-checkpoint define-callback define-hook define-init
                  define-last-checkpoints define-reader define-state-key run))

(define-logger rktorch-train)

(struct settings (dirpath filename monitor verbose? save-last top-k weights-only? mode
                  auto-insert? every-n-steps every-n-epochs on-epoch-end version-counter?))

(struct standing (best-k kth-path kth-value best-score best last current-score))

(struct ledger (standing step-saved deferred? validated? warned)
  #:mutable
  #:constructor-name make-ledger)

(define (fresh-ledger mode)
  (make-ledger (standing '() "" (if (eq? mode 'min) +inf.0 -inf.0) #f "" "" #f) 0 #f #f '()))

(define (best-path l)
  (~> (ledger-standing l) standing-best nonempty))

(define (state-key-of s)
  (string-append "ModelCheckpoint"
                 (python-repr (list (cons "monitor" (settings-monitor s))
                                    (cons "mode" (symbol->string (settings-mode s)))
                                    (cons "every_n_train_steps" (settings-every-n-steps s))
                                    (cons "every_n_epochs" (settings-every-n-epochs s))
                                    (cons "train_time_interval" #f)))))

(define (last-file? path)
  (regexp-match? #rx"^last.*[.]ckpt$" (file-name-from-path path)))

(define (last-files dir)
  (if (directory-exists? dir)
      (filter last-file? (directory-list dir #:build? #t))
      '()))

(define-named-contract save-top-k/c (or/c -1 exact-nonnegative-integer?))

(define-named-contract checkpoint-filename/c checkpoint-template?)

(define (triggered? n)
  (define given (supplied-or n))
  (and given (>= given 1)))

(define-callback model-checkpoint (config ledger)
  #:contract
  (->i (#:dirpath [dirpath path-string?])
       (#:filename [filename (or/c #f checkpoint-filename/c)]
        #:monitor [monitor (or/c #f symbol?)]
        #:verbose? [verbose? boolean?]
        #:save-last [save-last boolean?]
        #:save-top-k [save-top-k save-top-k/c]
        #:save-weights-only? [weights-only? boolean?]
        #:mode [mode (or/c 'min 'max)]
        #:auto-insert-metric-name? [auto-insert? boolean?]
        #:every-n-train-steps [every-n-train-steps (or/c #f exact-nonnegative-integer?)]
        #:every-n-epochs [every-n-epochs (or/c #f exact-nonnegative-integer?)]
        #:save-on-train-epoch-end [on-epoch-end (or/c 'auto boolean?)]
        #:enable-version-counter? [version-counter? boolean?])
       #:pre/name (every-n-train-steps every-n-epochs)
       "#:every-n-train-steps and #:every-n-epochs are mutually exclusive"
       (not (and (triggered? every-n-train-steps) (triggered? every-n-epochs)))
       #:pre/name (monitor save-top-k)
       "without #:monitor, #:save-top-k must be -1, 0 or 1"
       (or (supplied-or monitor) (memv (supplied-or save-top-k 1) '(-1 0 1)))
       [_ model-checkpoint?])
  #:kind checkpoint
  (define-init (#:dirpath dirpath
                #:filename [filename #f]
                #:monitor [monitor #f]
                #:verbose? [verbose? #f]
                #:save-last [save-last #f]
                #:save-top-k [save-top-k 1]
                #:save-weights-only? [weights-only? #f]
                #:mode [mode 'min]
                #:auto-insert-metric-name? [auto-insert? #t]
                #:every-n-train-steps [every-n-train-steps #f]
                #:every-n-epochs [every-n-epochs #f]
                #:save-on-train-epoch-end [on-epoch-end 'auto]
                #:enable-version-counter? [version-counter? #t])
    (define defaults? (not (or every-n-train-steps every-n-epochs)))
    (set! config (settings (complete-directory dirpath) filename monitor verbose? save-last
                           save-top-k weights-only? mode auto-insert?
                           (if defaults? 0 (or every-n-train-steps 0))
                           (if defaults? 1 (or every-n-epochs 0))
                           on-epoch-end version-counter?))
    (set! ledger (fresh-ledger mode)))
  (define-state-key (state-key-of config))
  (define-hook (setup stage) (note-setup! config ledger stage))
  (define-hook (on-train-batch-end loss extra . batch) (train-batch-end! config ledger run))
  (define-hook (on-validation-batch-end out . batch) (note-validation! ledger run))
  (define-hook (on-train-epoch-end) (train-epoch-end! config ledger run))
  (define-hook (on-validation-end) (validation-end! config ledger run))
  (define-hook (on-train-end) (train-end! config ledger run))
  (define-hook (state-dict) (checkpoint-state config ledger))
  (define-hook (load-state! state) (load-checkpoint-state! config ledger state))
  (define-last-checkpoints (last-files (settings-dirpath config)))
  (define-best-checkpoint (best-path ledger))
  (define-reader (best-model-path) #:contract (or/c #f string?) (best-path ledger))
  (define-reader (best-model-score)
    #:contract (or/c #f flonum?)
    (standing-best-score (ledger-standing ledger)))
  (define-reader (best-k-models)
    #:contract (hash/c string? flonum? #:immutable #t)
    (~> (ledger-standing ledger) standing-best-k make-immutable-hash))
  (define-reader (last-model-path)
    #:contract (or/c #f string?)
    (~> (ledger-standing ledger) standing-last nonempty)))

(define (unsavable-reason r)
  (match (native-faulted)
    [#f #:when (run-restoring? r)
        (format "the run failed before ~a was fully restored" (run-ckpt-path r))]
    [#f #f]
    [doing (format "the native library is disabled since it faulted while ~a" doing)]))

(define (save-on-exception! path r)
  (match (unsavable-reason r)
    [#f (save-checkpoint! r path)]
    [reason
     (warn-train! (format "on-exception-checkpoint: ~a, so no checkpoint is written to ~a"
                          reason path))]))

(define-callback on-exception-checkpoint (path failed?)
  #:contract
  (->* (#:dirpath path-string?) (#:filename (and/c string? (not/c ""))) on-exception-checkpoint?)
  #:kind checkpoint
  (define-init (#:dirpath dirpath #:filename [filename "on_exception"])
    (set! path (build-path dirpath (string-append filename ".ckpt"))))
  (define-state-key "OnExceptionCheckpoint")
  (define-hook (setup _stage) (set! failed? #f))
  (define-hook (on-exception _e)
    (set! failed? #t)
    (save-on-exception! path run))
  (define-hook (teardown _stage)
    (when (and (not failed?) (file-exists? path))
      (delete-file path)))
  (define-last-checkpoints (list path)))

(define (checkpoint-file s r template kept #:taken [taken #f])
  (free-path r (settings-dirpath s) template kept
             #:taken taken
             #:auto-insert? (settings-auto-insert? s)
             #:version-counter? (settings-version-counter? s)))

(define (remove-unkept! s r previous current)
  (remove-checkpoint! r (settings-dirpath s) previous current))

(define (call-with-rollback-on-raise undos thunk)
  (with-handlers ([(lambda (_) #t)
                   (lambda (e)
                     (for ([undo (in-list undos)])
                       (undo))
                     (raise e))])
    (thunk)))

(define-syntax-parse-rule (with-rollback-on-raise l:expr ([set:id value:expr] ...)
                            body:expr ...+)
  (let ([target l])
    (call-with-rollback-on-raise (list (let ([v value]) (lambda () (set target v))) ...)
                                 (lambda () body ...))))

(define (save-standing! s l r path next #:step-saved [step (run-global-step r)])
  (with-rollback-on-raise l ([set-ledger-standing! (ledger-standing l)]
                             [set-ledger-step-saved! (ledger-step-saved l)])
    (set-ledger-standing! l next)
    (set-ledger-step-saved! l step)
    (save-checkpoint! r path #:weights-only? (settings-weights-only? s))))

(define (last-path l)
  (standing-last (ledger-standing l)))

(define (next-last-path s l r #:taken [taken #f])
  (if (settings-save-last s)
      (checkpoint-file s r "last" (last-path l) #:taken taken)
      (last-path l)))

(define (standing-with-last l path)
  (struct-copy standing (ledger-standing l) [last path]))

(define (save-last! s l r previous #:step-saved [step (run-global-step r)])
  (when (settings-save-last s)
    (define path (next-last-path s l r))
    (with-rollback-on-raise l ([set-ledger-standing! (standing-with-last l previous)])
      (save-standing! s l r path (standing-with-last l path) #:step-saved step))
    (remove-unkept! s r previous path)))

(define (save-unmonitored! s l r)
  (define previous (standing-best (ledger-standing l)))
  (define path (checkpoint-file s r (settings-filename s) previous))
  (save-standing! s l r path
                  (struct-copy standing (ledger-standing l)
                               [best path]
                               [last (next-last-path s l r #:taken path)]))
  (when (= 1 (settings-top-k s))
    (remove-unkept! s r previous path)))

(define (report! s r message)
  (when (settings-verbose? s)
    (log-rktorch-train-info "Epoch ~a, global step ~a: ~a"
                            (candidate r 'epoch) (candidate r 'step) (message))))

(define (five-places x)
  (if (infinite? x) (python-repr x) (real->decimal-string x 5)))

(define (update-best-and-save! s l r current)
  (define mode (settings-mode s))
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path] [kth-value kth-value]))
    (ledger-standing l))
  (define k (if (= -1 (settings-top-k s)) (add1 (length best-k)) (settings-top-k s)))
  (define evicted (and (positive? k) (= k (length best-k)) kth-path))
  (define score
    (cond
      [(not (nan? current)) (real->double-flonum current)]
      [(eq? mode 'min) +inf.0]
      [else -inf.0]))
  (define path (checkpoint-file s r (settings-filename s) evicted))
  (define entries (put (if evicted (without best-k evicted) best-k) path score))
  (define-values (kth best) (ranked entries #:k k #:mode mode))
  (match-define (cons best-path best-score) best)
  (match-define (cons next-kth-path next-kth-value) (or kth (cons kth-path kth-value)))
  (report! s r (lambda ()
                 (format "~a reached ~a (best ~a), saving model to ~s as top ~a"
                         (settings-monitor s) (five-places score) (five-places best-score)
                         path k)))
  (save-standing! s l r path
                  (standing entries next-kth-path next-kth-value best-score best-path
                            (next-last-path s l r #:taken path) score))
  (when evicted
    (remove-unkept! s r evicted path)))

(define (missing-monitor! s l r)
  (define monitor (settings-monitor s))
  (define logged (~> (run-metrics r) hash-keys (append '(epoch step) _) remove-duplicates
                     (sort symbol<?)))
  (define message
    (format (string-append "model-checkpoint: the #:monitor key ~a is not among the logged metrics"
                           " ~s; did the trainer log! '~a?")
            monitor logged monitor))
  (cond
    [(ledger-validated? l) (raise-arguments-error 'model-checkpoint message)]
    [(member message (ledger-warned l)) (void)]
    [else
     (set-ledger-warned! l (cons message (ledger-warned l)))
     (warn-train! message)]))

(define (top-k-candidate? s l current)
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path]))
    (ledger-standing l))
  (and (not (eq? current absent))
       (in-top-k? best-k current #:k (settings-top-k s) #:mode (settings-mode s) #:kth kth-path)))

(define (save-top-k! s l r)
  (unless (zero? (settings-top-k s))
    (match (settings-monitor s)
      [#f (save-unmonitored! s l r)]
      [monitor
       (define current (candidate r monitor))
       (when (eq? current absent)
         (missing-monitor! s l r))
       (if (top-k-candidate? s l current)
           (update-best-and-save! s l r current)
           (report! s r (lambda ()
                          (format "~a was not in top ~a" monitor (settings-top-k s)))))])))

(define (save-top-k-and-last! s l r)
  (define previous (last-path l))
  (save-top-k! s l r)
  (save-last! s l r previous))

(define (skip? l r)
  (or (~> (run-entry r) (eq? 'fit) not)
      (eq? (run-current-stage r) 'sanity-check)
      (= (ledger-step-saved l) (run-global-step r))))

(define (saves-at-train-epoch-end? s r)
  (match* ((settings-on-epoch-end s) (run-schedule r))
    [((? boolean? b) _) b]
    [('auto #f) #t]
    [('auto p)
     (cond
       [(not (= 1 (epoch-schedule-val-every p))) #f]
       [(zero? (epoch-schedule-val-count p)) #t]
       [else (and (memv (epoch-schedule-val-interval p) '(#f 1 1.0)) #t)])]))

(define (validation-follows? r)
  (match (run-schedule r)
    [#f #f]
    [p (and (= (run-batch-index r) (sub1 (epoch-schedule-train-count p)))
            (positive? (epoch-schedule-val-count p))
            (zero? (modulo (add1 (run-epoch r)) (epoch-schedule-val-every p))))]))

(define (note-setup! s l stage)
  (set-ledger-validated?! l #f)
  (define dir (settings-dirpath s))
  (when (and (eq? stage 'fit) (~> (settings-top-k s) zero? not) (directory-exists? dir)
             (pair? (directory-list dir)))
    (warn-train! (format "model-checkpoint: checkpoint directory ~a exists and is not empty" dir))))

(define (note-validation! l r)
  (unless (eq? (run-current-stage r) 'sanity-check)
    (set-ledger-validated?! l #t)))

(define (train-batch-end! s l r)
  (define n (settings-every-n-steps s))
  (define monitor (settings-monitor s))
  (define automatic? (trainer-automatic? (run-trainer r)))
  (unless (or (< n 1) (~> (run-global-step r) (modulo n) zero? not)
              (and (not automatic?) (skip? l r)))
    (cond
      [(and monitor (eq? absent (candidate r monitor)))
       (set-ledger-deferred?! l #t)]
      [(and monitor automatic? (not (saves-at-train-epoch-end? s r)) (validation-follows? r))
       (set-ledger-deferred?! l #t)]
      [(skip? l r) (void)]
      [else (save-top-k-and-last! s l r)])))

(define (save-for-epoch! s l r)
  (define n (settings-every-n-epochs s))
  (define previous (last-path l))
  (when (and (>= n 1) (~> (run-epoch r) add1 (modulo n) zero?))
    (save-top-k! s l r))
  (when (= (ledger-step-saved l) (run-global-step r))
    (save-last! s l r previous)))

(define (train-epoch-end! s l r)
  (when (and (not (skip? l r)) (saves-at-train-epoch-end? s r))
    (save-for-epoch! s l r)))

(define (validation-end! s l r)
  (when (and (not (skip? l r)) (not (saves-at-train-epoch-end? s r)))
    (cond
      [(ledger-deferred? l)
       (with-rollback-on-raise l ([set-ledger-deferred?! #t])
         (set-ledger-deferred?! l #f)
         (save-top-k-and-last! s l r))]
      [else (save-for-epoch! s l r)])))

(define (train-end! s l r)
  (when (and (settings-save-last s) (zero? (ledger-step-saved l)))
    (save-last! s l r (last-path l) #:step-saved (ledger-step-saved l))))

(define (checkpoint-state s l)
  (match-define (standing best-k kth-path kth-value best-score best last current-score)
    (ledger-standing l))
  (hash "monitor" (and (settings-monitor s) (symbol->string (settings-monitor s)))
        "best_model_score" best-score
        "best_model_path" best
        "current_score" current-score
        "dirpath" (settings-dirpath s)
        "best_k_models" (make-immutable-hash best-k)
        "best_k_models_order" (map car best-k)
        "kth_best_model_path" kth-path
        "kth_value" kth-value
        "last_model_path" last
        "last_global_step_saved" (ledger-step-saved l)
        "defer_save_until_validation" (ledger-deferred? l)))

(define (restored-best-k state best-k)
  (match (hash-ref state "best_k_models" #f)
    [#f best-k]
    [scores
     (map (lambda (p) (cons p (hash-ref scores p)))
          (hash-ref state "best_k_models_order" (lambda () (sort (hash-keys scores) string<?))))]))

(define (load-checkpoint-state! s l state)
  (define dir (settings-dirpath s))
  (define saved-dir (hash-ref state "dirpath" dir))
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path] [kth-value kth-value]
                                   [last last] [current-score current-score]))
    (ledger-standing l))
  (define best (hash-ref state "best_model_path"))
  (set-ledger-deferred?! l (hash-ref state "defer_save_until_validation" #f))
  (when (equal? dir saved-dir)
    (set-ledger-step-saved! l (hash-ref state "last_global_step_saved" (ledger-step-saved l))))
  (set-ledger-standing!
   l
   (cond
     [(equal? dir saved-dir)
      (standing (restored-best-k state best-k)
                (hash-ref state "kth_best_model_path" kth-path)
                (hash-ref state "kth_value" kth-value)
                (hash-ref state "best_model_score")
                best
                (hash-ref state "last_model_path" last)
                (hash-ref state "current_score" current-score))]
     [else
      (~> (string-append "model-checkpoint: the dirpath has changed from ~s to ~s, so"
                         " best_model_score, kth_best_model_path, kth_value, last_model_path,"
                         " best_k_models and last_global_step_saved are not restored; only"
                         " best_model_path and defer_save_until_validation are")
          (format saved-dir dir)
          warn-train!)
      (struct-copy standing (ledger-standing l) [best best])])))

