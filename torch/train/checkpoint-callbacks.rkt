#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
         (only-in racket/contract/base
                  -> ->i any/c contract-out hash/c or/c)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match* match-define struct*)
         (only-in racket/math infinite? nan?)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "checkpoint.rkt" save-checkpoint!)
         (only-in "private/checkpoint-names.rkt" checkpoint-template? python-repr)
         (only-in "private/checkpoint-paths.rkt"
                  absent candidate complete-directory free-path remove-checkpoint! nonempty)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/on-exception-checkpoint.rkt" on-exception-checkpoint)
         (only-in "private/state.rkt"
                  epoch-schedule-train-count epoch-schedule-val-count epoch-schedule-val-every
                  epoch-schedule-val-interval run-batch-index run-current-stage run-entry
                  run-epoch run-global-step run-schedule run-trainer)
         (only-in "private/top-k.rkt" in-top-k? put ranked without)
         (only-in "private/types.rkt"
                  callback-property define-named-contract prop:callback
                  trainer-automatic?)
         (only-in "run.rkt" run-metrics))

(provide on-exception-checkpoint
         (contract-out [model-checkpoint? (-> any/c boolean?)]))

(define-logger rktorch-train)

(struct settings (dirpath filename monitor verbose? save-last top-k weights-only? mode
                  auto-insert? every-n-steps every-n-epochs on-epoch-end version-counter?))

(struct standing (best-k kth-path kth-value best-score best last current-score))

(define (state-key cb)
  (define s (model-checkpoint-settings cb))
  (string-append "ModelCheckpoint"
                 (python-repr (list (cons "monitor" (settings-monitor s))
                                    (cons "mode" (symbol->string (settings-mode s)))
                                    (cons "every_n_train_steps" (settings-every-n-steps s))
                                    (cons "every_n_epochs" (settings-every-n-epochs s))
                                    (cons "train_time_interval" #f)))))

(define (checkpoint-hook _cb name)
  (match name
    ['setup note-setup!]
    ['on-train-batch-end on-train-batch-end]
    ['on-validation-batch-end note-validation!]
    ['on-train-epoch-end on-train-epoch-end]
    ['on-validation-end on-validation-end]
    ['on-train-end on-train-end]
    ['state-dict checkpoint-state]
    ['load-state! load-checkpoint-state!]
    [_ #f]))

(struct model-checkpoint (settings
                          [standing #:mutable]
                          [step-saved #:mutable]
                          [deferred? #:mutable]
                          [validated? #:mutable]
                          [warned #:mutable])
  #:constructor-name make-model-checkpoint
  #:omit-define-syntaxes
  #:property prop:callback
  (callback-property 'checkpoint 'model-checkpoint
                     #:hook-ref checkpoint-hook
                     #:state-key state-key
                     #:last-checkpoints (lambda (cb) (model-checkpoint-last-candidates cb))
                     #:best-checkpoint (lambda (cb) (model-checkpoint-best-model-path cb))))

(define-named-contract save-top-k/c (or/c -1 exact-nonnegative-integer?))

(define-named-contract checkpoint-filename/c checkpoint-template?)

(define (triggered? n)
  (define given (supplied-or n))
  (and given (>= given 1)))

(define/contract-out (model-checkpoint #:dirpath dirpath ;; noqa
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
  (define defaults? (not (or every-n-train-steps every-n-epochs)))
  (make-model-checkpoint
   (settings (complete-directory dirpath) filename monitor verbose? save-last save-top-k
             weights-only? mode auto-insert?
             (if defaults? 0 (or every-n-train-steps 0))
             (if defaults? 1 (or every-n-epochs 0))
             on-epoch-end version-counter?)
   (standing '() "" (if (eq? mode 'min) +inf.0 -inf.0) #f "" "" #f)
   0 #f #f '()))

(define/contract-out (model-checkpoint-best-model-path cb) ;; noqa
  (-> model-checkpoint? (or/c #f string?))
  (~> (model-checkpoint-standing cb) standing-best nonempty))

(define/contract-out (model-checkpoint-best-model-score cb) ;; noqa
  (-> model-checkpoint? (or/c #f flonum?))
  (standing-best-score (model-checkpoint-standing cb)))

(define/contract-out (model-checkpoint-best-k-models cb) ;; noqa
  (-> model-checkpoint? (hash/c string? flonum? #:immutable #t))
  (~> (model-checkpoint-standing cb) standing-best-k make-immutable-hash))

(define/contract-out (model-checkpoint-last-model-path cb) ;; noqa
  (-> model-checkpoint? (or/c #f string?))
  (~> (model-checkpoint-standing cb) standing-last nonempty))

(define (checkpoint-file cb r template kept #:taken [taken #f])
  (define s (model-checkpoint-settings cb))
  (free-path r (settings-dirpath s) template kept
             #:taken taken
             #:auto-insert? (settings-auto-insert? s)
             #:version-counter? (settings-version-counter? s)))

(define (remove-unkept! cb r previous current)
  (remove-checkpoint! r (settings-dirpath (model-checkpoint-settings cb)) previous current))

(define (call-with-rollback-on-raise undos thunk)
  (with-handlers ([(lambda (_) #t)
                   (lambda (e)
                     (for ([undo (in-list undos)])
                       (undo))
                     (raise e))])
    (thunk)))

(define-syntax-parse-rule (with-rollback-on-raise cb:expr ([set:id value:expr] ...)
                            body:expr ...+)
  (let ([target cb])
    (call-with-rollback-on-raise (list (let ([v value]) (lambda () (set target v))) ...)
                                 (lambda () body ...))))

(define (save-standing! cb r path next #:step-saved [step (run-global-step r)])
  (with-rollback-on-raise cb ([set-model-checkpoint-standing! (model-checkpoint-standing cb)]
                              [set-model-checkpoint-step-saved! (model-checkpoint-step-saved cb)])
    (set-model-checkpoint-standing! cb next)
    (set-model-checkpoint-step-saved! cb step)
    (save-checkpoint! r path
                      #:weights-only? (settings-weights-only? (model-checkpoint-settings cb)))))

(define (last-path cb)
  (standing-last (model-checkpoint-standing cb)))

(define (next-last-path cb r #:taken [taken #f])
  (if (settings-save-last (model-checkpoint-settings cb))
      (checkpoint-file cb r "last" (last-path cb) #:taken taken)
      (last-path cb)))

(define (standing-with-last cb path)
  (struct-copy standing (model-checkpoint-standing cb) [last path]))

(define (save-last! cb r previous #:step-saved [step (run-global-step r)])
  (when (settings-save-last (model-checkpoint-settings cb))
    (define path (next-last-path cb r))
    (with-rollback-on-raise cb ([set-model-checkpoint-standing! (standing-with-last cb previous)])
      (save-standing! cb r path (standing-with-last cb path) #:step-saved step))
    (remove-unkept! cb r previous path)))

(define (save-unmonitored! cb r)
  (define previous (standing-best (model-checkpoint-standing cb)))
  (define path (checkpoint-file cb r (settings-filename (model-checkpoint-settings cb)) previous))
  (save-standing! cb r path
                  (struct-copy standing (model-checkpoint-standing cb)
                               [best path]
                               [last (next-last-path cb r #:taken path)]))
  (when (= 1 (settings-top-k (model-checkpoint-settings cb)))
    (remove-unkept! cb r previous path)))

(define (report! cb r message)
  (when (settings-verbose? (model-checkpoint-settings cb))
    (log-rktorch-train-info "Epoch ~a, global step ~a: ~a"
                            (candidate r 'epoch) (candidate r 'step) (message))))

(define (five-places x)
  (if (infinite? x) (python-repr x) (real->decimal-string x 5)))

(define (update-best-and-save! cb r current)
  (define s (model-checkpoint-settings cb))
  (define mode (settings-mode s))
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path] [kth-value kth-value]))
    (model-checkpoint-standing cb))
  (define k (if (= -1 (settings-top-k s)) (add1 (length best-k)) (settings-top-k s)))
  (define evicted (and (positive? k) (= k (length best-k)) kth-path))
  (define score
    (cond
      [(not (nan? current)) (real->double-flonum current)]
      [(eq? mode 'min) +inf.0]
      [else -inf.0]))
  (define path (checkpoint-file cb r (settings-filename s) evicted))
  (define entries (put (if evicted (without best-k evicted) best-k) path score))
  (define-values (kth best) (ranked entries #:k k #:mode mode))
  (match-define (cons best-path best-score) best)
  (match-define (cons next-kth-path next-kth-value) (or kth (cons kth-path kth-value)))
  (report! cb r (lambda ()
                  (format "~a reached ~a (best ~a), saving model to ~s as top ~a"
                          (settings-monitor s) (five-places score) (five-places best-score)
                          path k)))
  (save-standing! cb r path
                  (standing entries next-kth-path next-kth-value best-score best-path
                            (next-last-path cb r #:taken path) score))
  (when evicted
    (remove-unkept! cb r evicted path)))

(define (missing-monitor! cb r)
  (define monitor (settings-monitor (model-checkpoint-settings cb)))
  (define logged (~> (run-metrics r) hash-keys (append '(epoch step) _) remove-duplicates
                     (sort symbol<?)))
  (define message
    (format (string-append "model-checkpoint: the #:monitor key ~a is not among the logged metrics"
                           " ~s; did the trainer log! '~a?")
            monitor logged monitor))
  (cond
    [(model-checkpoint-validated? cb) (raise-arguments-error 'model-checkpoint message)]
    [(member message (model-checkpoint-warned cb)) (void)]
    [else
     (set-model-checkpoint-warned! cb (cons message (model-checkpoint-warned cb)))
     (warn-train! message)]))

(define (top-k-candidate? cb current)
  (define s (model-checkpoint-settings cb))
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path]))
    (model-checkpoint-standing cb))
  (and (not (eq? current absent))
       (in-top-k? best-k current #:k (settings-top-k s) #:mode (settings-mode s) #:kth kth-path)))

(define (save-top-k! cb r)
  (define s (model-checkpoint-settings cb))
  (unless (zero? (settings-top-k s))
    (match (settings-monitor s)
      [#f (save-unmonitored! cb r)]
      [monitor
       (define current (candidate r monitor))
       (when (eq? current absent)
         (missing-monitor! cb r))
       (if (top-k-candidate? cb current)
           (update-best-and-save! cb r current)
           (report! cb r (lambda ()
                           (format "~a was not in top ~a" monitor (settings-top-k s)))))])))

(define (save-top-k-and-last! cb r)
  (define previous (last-path cb))
  (save-top-k! cb r)
  (save-last! cb r previous))

(define (skip? cb r)
  (or (~> (run-entry r) (eq? 'fit) not)
      (eq? (run-current-stage r) 'sanity-check)
      (= (model-checkpoint-step-saved cb) (run-global-step r))))

(define (saves-at-train-epoch-end? cb r)
  (match* ((settings-on-epoch-end (model-checkpoint-settings cb)) (run-schedule r))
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

(define (note-setup! cb _r stage)
  (set-model-checkpoint-validated?! cb #f)
  (define s (model-checkpoint-settings cb))
  (define dir (settings-dirpath s))
  (when (and (eq? stage 'fit) (~> (settings-top-k s) zero? not) (directory-exists? dir)
             (pair? (directory-list dir)))
    (warn-train! (format "model-checkpoint: checkpoint directory ~a exists and is not empty" dir))))

(define (note-validation! cb r . _)
  (unless (eq? (run-current-stage r) 'sanity-check)
    (set-model-checkpoint-validated?! cb #t)))

(define (on-train-batch-end cb r . _)
  (define s (model-checkpoint-settings cb))
  (define n (settings-every-n-steps s))
  (define monitor (settings-monitor s))
  (define automatic? (trainer-automatic? (run-trainer r)))
  (unless (or (< n 1) (~> (run-global-step r) (modulo n) zero? not)
              (and (not automatic?) (skip? cb r)))
    (cond
      [(and monitor (eq? absent (candidate r monitor)))
       (set-model-checkpoint-deferred?! cb #t)]
      [(and monitor automatic? (not (saves-at-train-epoch-end? cb r)) (validation-follows? r))
       (set-model-checkpoint-deferred?! cb #t)]
      [(skip? cb r) (void)]
      [else (save-top-k-and-last! cb r)])))

(define (save-for-epoch! cb r)
  (define n (settings-every-n-epochs (model-checkpoint-settings cb)))
  (define previous (last-path cb))
  (when (and (>= n 1) (~> (run-epoch r) add1 (modulo n) zero?))
    (save-top-k! cb r))
  (when (= (model-checkpoint-step-saved cb) (run-global-step r))
    (save-last! cb r previous)))

(define (on-train-epoch-end cb r)
  (when (and (not (skip? cb r)) (saves-at-train-epoch-end? cb r))
    (save-for-epoch! cb r)))

(define (on-validation-end cb r)
  (when (and (not (skip? cb r)) (not (saves-at-train-epoch-end? cb r)))
    (cond
      [(model-checkpoint-deferred? cb)
       (with-rollback-on-raise cb ([set-model-checkpoint-deferred?! #t])
         (set-model-checkpoint-deferred?! cb #f)
         (save-top-k-and-last! cb r))]
      [else (save-for-epoch! cb r)])))

(define (on-train-end cb r)
  (when (and (settings-save-last (model-checkpoint-settings cb))
             (zero? (model-checkpoint-step-saved cb)))
    (save-last! cb r (last-path cb) #:step-saved (model-checkpoint-step-saved cb))))

(define (checkpoint-state cb _r)
  (define s (model-checkpoint-settings cb))
  (match-define (standing best-k kth-path kth-value best-score best last current-score)
    (model-checkpoint-standing cb))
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
        "last_global_step_saved" (model-checkpoint-step-saved cb)
        "defer_save_until_validation" (model-checkpoint-deferred? cb)))

(define (restored-best-k state best-k)
  (match (hash-ref state "best_k_models" #f)
    [#f best-k]
    [scores
     (map (lambda (p) (cons p (hash-ref scores p)))
          (hash-ref state "best_k_models_order" (lambda () (sort (hash-keys scores) string<?))))]))

(define (load-checkpoint-state! cb _r state)
  (define dir (settings-dirpath (model-checkpoint-settings cb)))
  (define saved-dir (hash-ref state "dirpath" dir))
  (match-define (struct* standing ([best-k best-k] [kth-path kth-path] [kth-value kth-value]
                                   [last last] [current-score current-score]))
    (model-checkpoint-standing cb))
  (define best (hash-ref state "best_model_path"))
  (set-model-checkpoint-deferred?! cb (hash-ref state "defer_save_until_validation" #f))
  (when (equal? dir saved-dir)
    (set-model-checkpoint-step-saved! cb (hash-ref state "last_global_step_saved"
                                                   (model-checkpoint-step-saved cb))))
  (set-model-checkpoint-standing!
   cb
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
      (struct-copy standing (model-checkpoint-standing cb) [best best])])))

(define (model-checkpoint-last-candidates cb)
  (define dir (settings-dirpath (model-checkpoint-settings cb)))
  (if (directory-exists? dir)
      (for/list ([f (in-list (directory-list dir))]
                 #:when (and (regexp-match? #rx"^last.*[.]ckpt$" (path->string f))
                             (file-exists? (build-path dir f))))
        (path->string (build-path dir f)))
      '()))
