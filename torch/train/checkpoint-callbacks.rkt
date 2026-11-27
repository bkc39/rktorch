#lang racket/base

(require (only-in racket/contract/base
                  -> ->* ->i and/c any/c contract-out hash/c not/c or/c)
         (only-in racket/list remove-duplicates take)
         (only-in racket/match match match* match-define)
         (only-in racket/math exact-truncate infinite? nan?)
         (only-in "../foreign/raw/fault.rkt" native-faulted)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "checkpoint.rkt" save-checkpoint!)
         (only-in "private/checkpoint-names.rkt" checkpoint-name python-repr)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/state.rkt"
                  run-batch-index run-ckpt-path run-current-stage run-entry run-epoch
                  run-global-step run-schedule run-trainer schedule-train-count
                  schedule-val-count schedule-val-every schedule-val-interval)
         (only-in "private/types.rkt"
                  callback-property callback? define-named-contract prop:callback
                  trainer-automatic?)
         (only-in "run.rkt" run-metric run-metrics))

(provide (contract-out [model-checkpoint? (-> any/c boolean?)]))

(module+ private
  (provide last-candidates
           model-checkpoint-best))

(define-logger rktorch-train)

(struct settings (dirpath filename monitor verbose? save-last top-k weights-only? mode
                  auto-insert? every-n-steps every-n-epochs on-epoch-end version-counter?))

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
                          [best-k #:mutable]
                          [kth-path #:mutable]
                          [kth-value #:mutable]
                          [best-score #:mutable]
                          [best #:mutable]
                          [last #:mutable]
                          [current-score #:mutable]
                          [step-saved #:mutable]
                          [saved #:mutable]
                          [deferred? #:mutable]
                          [validated? #:mutable]
                          [warned #:mutable])
  #:constructor-name make-model-checkpoint
  #:omit-define-syntaxes
  #:property prop:callback
  (callback-property 'checkpoint 'model-checkpoint
                     #:hook-ref checkpoint-hook
                     #:state-key state-key))

(define-named-contract save-top-k/c (or/c -1 exact-nonnegative-integer?))

(define (checkpoint-filename? v)
  (and (string? v)
       (regexp-match? #px"^(?:[^{}]|[{][^{}:]+(?::(?:[.][0-9]+f|0[0-9]+d))?[}])+$" v)))

(define-named-contract checkpoint-filename/c checkpoint-filename?)

(define (triggered? n)
  (define given (supplied-or n))
  (and given (>= given 1)))

(define (complete-directory p)
  (define text (path->string (simplify-path (path->complete-path p))))
  (if (regexp-match? #rx"^/$" text) text (regexp-replace #rx"/+$" text "")))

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
   '() "" (if (eq? mode 'min) +inf.0 -inf.0) #f "" "" #f 0 "" #f #f '()))

(define (unless-empty p) (and (not (equal? p "")) p))

(define/contract-out (model-checkpoint-best-model-path cb) ;; noqa
  (-> model-checkpoint? (or/c #f string?))
  (unless-empty (model-checkpoint-best cb)))

(define/contract-out (model-checkpoint-best-model-score cb) ;; noqa
  (-> model-checkpoint? (or/c #f flonum?))
  (model-checkpoint-best-score cb))

(define/contract-out (model-checkpoint-best-k-models cb) ;; noqa
  (-> model-checkpoint? (hash/c string? flonum? #:immutable #t))
  (make-immutable-hash (model-checkpoint-best-k cb)))

(define/contract-out (model-checkpoint-last-model-path cb) ;; noqa
  (-> model-checkpoint? (or/c #f string?))
  (unless-empty (model-checkpoint-last cb)))

(define absent (string->uninterned-symbol "absent"))

(define (candidate r name)
  (match name
    ['epoch (match (run-metric r 'epoch #:default #f)
              [(? real? v) (exact-truncate v)]
              [_ (run-epoch r)])]
    ['step (match (run-metric r 'step #:default #f)
             [(? real? v) (exact-truncate v)]
             [_ (run-global-step r)])]
    [_ (match (run-metric r name #:default absent)
         [(? real? v) (real->double-flonum v)]
         [_ absent])]))

(define (checkpoint-path cb r template version)
  (define s (model-checkpoint-settings cb))
  (define name
    (checkpoint-name (or template "{epoch}-{step}")
                     (lambda (field)
                       (define v (candidate r (string->symbol field)))
                       (if (eq? v absent) 0 v))
                     #:auto-insert? (settings-auto-insert? s)))
  (path->string (build-path (settings-dirpath s)
                            (string-append name (if version (format "-v~a" version) "") ".ckpt"))))

(define (free-path cb r template kept)
  (define first (checkpoint-path cb r template #f))
  (if (settings-version-counter? (model-checkpoint-settings cb))
      (let loop ([path first] [version 1])
        (if (and (file-exists? path) (not (equal? path kept)))
            (loop (checkpoint-path cb r template version) (add1 version))
            path))
      first))

(define (complete p) (path->string (simplify-path (path->complete-path p))))

(define (removable? cb r previous current)
  (define dir (explode-path (settings-dirpath (model-checkpoint-settings cb))))
  (define parts (explode-path (complete previous)))
  (and (not (equal? previous current))
       (not (and (run-ckpt-path r) (equal? (complete previous) (complete (run-ckpt-path r)))))
       (< (length dir) (length parts))
       (equal? dir (take parts (length dir)))))

(define (remove-checkpoint! cb r previous current)
  (when (and (unless-empty previous) (removable? cb r previous current) (file-exists? previous))
    (delete-file previous)))

(define (save! cb r path)
  (save-checkpoint! r path #:weights-only? (settings-weights-only? (model-checkpoint-settings cb)))
  (set-model-checkpoint-step-saved! cb (run-global-step r))
  (set-model-checkpoint-saved! cb path))

(define (bookkeeping cb)
  (list (model-checkpoint-best-k cb) (model-checkpoint-kth-path cb) (model-checkpoint-kth-value cb)
        (model-checkpoint-best-score cb) (model-checkpoint-best cb) (model-checkpoint-last cb)
        (model-checkpoint-current-score cb)))

(define (restore-bookkeeping! cb before)
  (match-define (list best-k kth-path kth-value best-score best last current-score) before)
  (set-model-checkpoint-best-k! cb best-k)
  (set-model-checkpoint-kth-path! cb kth-path)
  (set-model-checkpoint-kth-value! cb kth-value)
  (set-model-checkpoint-best-score! cb best-score)
  (set-model-checkpoint-best! cb best)
  (set-model-checkpoint-last! cb last)
  (set-model-checkpoint-current-score! cb current-score))

(define (call-undoing-on-raise cb thunk)
  (define before (bookkeeping cb))
  (with-handlers ([(lambda (_) #t) (lambda (e) (restore-bookkeeping! cb before) (raise e))])
    (thunk)))

(define (save-last! cb r)
  (when (settings-save-last (model-checkpoint-settings cb))
    (define previous (model-checkpoint-last cb))
    (define path (free-path cb r "last" previous))
    (call-undoing-on-raise cb (lambda ()
                                (set-model-checkpoint-last! cb path)
                                (save! cb r path)))
    (remove-checkpoint! cb r previous path)))

(define (save-unmonitored! cb r)
  (define previous (model-checkpoint-best cb))
  (define path (free-path cb r (settings-filename (model-checkpoint-settings cb)) previous))
  (call-undoing-on-raise cb (lambda ()
                              (set-model-checkpoint-best! cb path)
                              (save! cb r path)))
  (when (= 1 (settings-top-k (model-checkpoint-settings cb)))
    (remove-checkpoint! cb r previous path)))

(define (better mode)
  (if (eq? mode 'min) < >))

(define (first-extreme entries better?)
  (for/fold ([pick (car entries)])
            ([e (in-list (cdr entries))]
             #:when (better? (cdr e) (cdr pick)))
    e))

(define (put entries path score)
  (if (assoc path entries)
      (map (lambda (e) (if (equal? (car e) path) (cons path score) e)) entries)
      (append entries (list (cons path score)))))

(define (in-top-k? cb current)
  (define s (model-checkpoint-settings cb))
  (define entries (model-checkpoint-best-k cb))
  (cond
    [(eq? current absent) #f]
    [(= -1 (settings-top-k s)) #t]
    [(< (length entries) (settings-top-k s)) #t]
    [else ((better (settings-mode s)) current
                                      (cdr (assoc (model-checkpoint-kth-path cb) entries)))]))

(define (report! cb r message)
  (when (settings-verbose? (model-checkpoint-settings cb))
    (log-rktorch-train-info "Epoch ~a, global step ~a: ~a"
                            (candidate r 'epoch) (candidate r 'step) (message))))

(define (five-places x)
  (if (infinite? x) (python-repr x) (real->decimal-string x 5)))

(define (update-best-and-save! cb r current)
  (match-define (cons evicted path)
    (call-undoing-on-raise cb (lambda () (record-best-and-save! cb r current))))
  (when evicted (remove-checkpoint! cb r evicted path)))

(define (record-best-and-save! cb r current)
  (define s (model-checkpoint-settings cb))
  (define mode (settings-mode s))
  (define k (if (= -1 (settings-top-k s))
                (add1 (length (model-checkpoint-best-k cb)))
                (settings-top-k s)))
  (define evicted
    (and (positive? k) (= k (length (model-checkpoint-best-k cb))) (model-checkpoint-kth-path cb)))
  (when evicted
    (set-model-checkpoint-best-k! cb (filter (lambda (e) (not (equal? (car e) evicted)))
                                             (model-checkpoint-best-k cb))))
  (define score (if (nan? current) (if (eq? mode 'min) +inf.0 -inf.0) current))
  (define path (free-path cb r (settings-filename s) evicted))
  (set-model-checkpoint-current-score! cb score)
  (set-model-checkpoint-best-k! cb (put (model-checkpoint-best-k cb) path score))
  (define entries (model-checkpoint-best-k cb))
  (when (= k (length entries))
    (define kth (first-extreme entries (better (if (eq? mode 'min) 'max 'min))))
    (set-model-checkpoint-kth-path! cb (car kth))
    (set-model-checkpoint-kth-value! cb (cdr kth)))
  (define best (first-extreme entries (better mode)))
  (set-model-checkpoint-best! cb (car best))
  (set-model-checkpoint-best-score! cb (cdr best))
  (report! cb r (lambda ()
                  (format "~a reached ~a (best ~a), saving model to ~s as top ~a"
                          (settings-monitor s) (five-places score) (five-places (cdr best))
                          path k)))
  (save! cb r path)
  (cons evicted path))

(define (missing-monitor! cb r)
  (define monitor (settings-monitor (model-checkpoint-settings cb)))
  (define message
    (format (string-append "model-checkpoint: the #:monitor key ~a is not among the logged metrics"
                           " ~s; did the trainer log! '~a?")
            monitor
            (sort (remove-duplicates (append '(epoch step) (hash-keys (run-metrics r))))
                  symbol<?)
            monitor))
  (cond
    [(model-checkpoint-validated? cb) (raise-arguments-error 'model-checkpoint message)]
    [(member message (model-checkpoint-warned cb)) (void)]
    [else
     (set-model-checkpoint-warned! cb (cons message (model-checkpoint-warned cb)))
     (warn-train! message)]))

(define (save-top-k! cb r)
  (define s (model-checkpoint-settings cb))
  (unless (zero? (settings-top-k s))
    (match (settings-monitor s)
      [#f (save-unmonitored! cb r)]
      [monitor
       (define current (candidate r monitor))
       (when (eq? current absent)
         (missing-monitor! cb r))
       (if (in-top-k? cb current)
           (update-best-and-save! cb r current)
           (report! cb r (lambda ()
                           (format "~a was not in top ~a" monitor (settings-top-k s)))))])))

(define (skip? cb r)
  (or (not (eq? (run-entry r) 'fit))
      (eq? (run-current-stage r) 'sanity-check)
      (= (model-checkpoint-step-saved cb) (run-global-step r))))

(define (saves-at-train-epoch-end? cb r)
  (match* ((settings-on-epoch-end (model-checkpoint-settings cb)) (run-schedule r))
    [((? boolean? b) _) b]
    [('auto #f) #t]
    [('auto p)
     (cond
       [(not (= 1 (schedule-val-every p))) #f]
       [(zero? (schedule-val-count p)) #t]
       [else (and (memv (schedule-val-interval p) '(#f 1 1.0)) #t)])]))

(define (validation-follows? r)
  (match (run-schedule r)
    [#f #f]
    [p (and (= (run-batch-index r) (sub1 (schedule-train-count p)))
            (positive? (schedule-val-count p))
            (zero? (modulo (add1 (run-epoch r)) (schedule-val-every p))))]))

(define (note-setup! cb _r stage)
  (set-model-checkpoint-validated?! cb #f)
  (define s (model-checkpoint-settings cb))
  (define dir (settings-dirpath s))
  (when (and (eq? stage 'fit) (not (zero? (settings-top-k s))) (directory-exists? dir)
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
  (unless (or (< n 1) (not (zero? (modulo (run-global-step r) n)))
              (and (not automatic?) (skip? cb r)))
    (cond
      [(and monitor (eq? absent (candidate r monitor)))
       (set-model-checkpoint-deferred?! cb #t)]
      [(and monitor automatic? (not (saves-at-train-epoch-end? cb r)) (validation-follows? r))
       (set-model-checkpoint-deferred?! cb #t)]
      [(skip? cb r) (void)]
      [else (save-top-k! cb r) (save-last! cb r)])))

(define (save-for-epoch! cb r)
  (define n (settings-every-n-epochs (model-checkpoint-settings cb)))
  (when (and (>= n 1) (zero? (modulo (add1 (run-epoch r)) n)))
    (save-top-k! cb r))
  (when (= (model-checkpoint-step-saved cb) (run-global-step r))
    (save-last! cb r)))

(define (on-train-epoch-end cb r)
  (when (and (not (skip? cb r)) (saves-at-train-epoch-end? cb r))
    (save-for-epoch! cb r)))

(define (on-validation-end cb r)
  (when (and (not (skip? cb r)) (not (saves-at-train-epoch-end? cb r)))
    (cond
      [(model-checkpoint-deferred? cb)
       (save-top-k! cb r)
       (save-last! cb r)
       (set-model-checkpoint-deferred?! cb #f)]
      [else (save-for-epoch! cb r)])))

(define (on-train-end cb r)
  (when (and (settings-save-last (model-checkpoint-settings cb))
             (equal? "" (model-checkpoint-saved cb)))
    (save-last! cb r)))

(define (checkpoint-state cb _r)
  (define s (model-checkpoint-settings cb))
  (define entries (model-checkpoint-best-k cb))
  (hash "monitor" (and (settings-monitor s) (symbol->string (settings-monitor s)))
        "best_model_score" (model-checkpoint-best-score cb)
        "best_model_path" (model-checkpoint-best cb)
        "current_score" (model-checkpoint-current-score cb)
        "dirpath" (settings-dirpath s)
        "best_k_models" (make-immutable-hash entries)
        "best_k_models_order" (map car entries)
        "kth_best_model_path" (model-checkpoint-kth-path cb)
        "kth_value" (model-checkpoint-kth-value cb)
        "last_model_path" (model-checkpoint-last cb)))

(define (load-checkpoint-state! cb _r state)
  (define dir (settings-dirpath (model-checkpoint-settings cb)))
  (define saved-dir (hash-ref state "dirpath" dir))
  (cond
    [(equal? dir saved-dir)
     (define (restore! setter key)
       (when (hash-has-key? state key) (setter cb (hash-ref state key))))
     (set-model-checkpoint-best-score! cb (hash-ref state "best_model_score"))
     (restore! set-model-checkpoint-kth-path! "kth_best_model_path")
     (restore! set-model-checkpoint-kth-value! "kth_value")
     (restore! set-model-checkpoint-current-score! "current_score")
     (restore! set-model-checkpoint-last! "last_model_path")
     (when (hash-has-key? state "best_k_models")
       (define scores (hash-ref state "best_k_models"))
       (define order (hash-ref state "best_k_models_order"
                               (lambda () (sort (hash-keys scores) string<?))))
       (set-model-checkpoint-best-k! cb (for/list ([p (in-list order)])
                                          (cons p (hash-ref scores p)))))]
    [else
     (warn-train!
      (format (string-append "model-checkpoint: the dirpath has changed from ~s to ~s, so"
                             " best_model_score, kth_best_model_path, kth_value, last_model_path"
                             " and best_k_models are not restored; only best_model_path is")
              saved-dir dir))])
  (set-model-checkpoint-best! cb (hash-ref state "best_model_path")))

(define (last-stem? p)
  (regexp-match? #rx"^last.*[.]ckpt$" (path->string p)))

(struct exception-checkpoint (path [failed? #:mutable])
  #:property prop:callback
  (callback-property 'checkpoint 'on-exception-checkpoint
                     #:hook-ref (lambda (_cb name)
                                  (match name
                                    ['setup (lambda (cb _r _stage)
                                              (set-exception-checkpoint-failed?! cb #f))]
                                    ['on-exception save-on-exception!]
                                    ['teardown remove-on-success!]
                                    [_ #f]))
                     #:state-key (lambda (_cb) "OnExceptionCheckpoint")))

(define (save-on-exception! cb r _e)
  (set-exception-checkpoint-failed?! cb #t)
  (match (native-faulted)
    [#f (save-checkpoint! r (exception-checkpoint-path cb))]
    [doing
     (warn-train!
      (format (string-append "on-exception-checkpoint: the native library is disabled since it"
                             " faulted while ~a, so no checkpoint is written to ~a")
              doing (exception-checkpoint-path cb)))]))

(define (remove-on-success! cb _r _stage)
  (define path (exception-checkpoint-path cb))
  (unless (or (exception-checkpoint-failed? cb) (not (file-exists? path)))
    (delete-file path)))

(define (last-candidates cb)
  (match cb
    [(? exception-checkpoint?)
     (define path (exception-checkpoint-path cb))
     (if (file-exists? path) (list path) '())]
    [(? model-checkpoint?)
     (define dir (settings-dirpath (model-checkpoint-settings cb)))
     (if (directory-exists? dir)
         (for/list ([f (in-list (directory-list dir))]
                    #:when (and (last-stem? f) (file-exists? (build-path dir f))))
           (path->string (build-path dir f)))
         '())]
    [_ '()]))

(define/contract-out (on-exception-checkpoint #:dirpath dirpath ;; noqa
                                              #:filename [filename "on_exception"])
  (->* (#:dirpath path-string?) (#:filename (and/c string? (not/c ""))) callback?)
  (exception-checkpoint (path->string (build-path dirpath (string-append filename ".ckpt"))) #f))
