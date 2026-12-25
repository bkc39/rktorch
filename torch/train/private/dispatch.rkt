#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
         (only-in racket/list check-duplicates filter-not partition)
         (only-in racket/match match match*)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../../foreign.rkt" cpu-device device shape tensor? to)
         (only-in "../../foreign/raw/fault.rkt" native-fault? note-native-fault! with-fault-handlers)
         (only-in "../../nn/layer.rkt" buffers layer? parameters)
         (only-in (submod "../../nn/mode.rkt" private) eval-layer-count)
         (only-in "../logging.rkt" logger-finalize! logger-log-metrics!)
         (only-in "book.rkt" book-writes read-epoch! read-steps!)
         (only-in "hooks.rkt" hook-named hook-order hook-sides)
         (only-in "state.rkt"
                  run-book run-callbacks run-epoch run-book-writes-at-save run-hook
                  run-loggers run-set-up? run-stale-save-warned? run-torn-down? run-trainer
                  set-run-batch-size! set-run-book-writes-at-save!
                  set-run-finished?! set-run-hook! set-run-outcome! set-run-set-up?!
                  set-run-stale-save-warned?! set-run-torn-down?!)
         (only-in "types.rkt"
                  callback-hook callback-identity callback-kind callback-name callback-state-key
                  trainer-hook))

(provide after-trainer-hook?
         call-callback
         call-callbacks
         call-hooks
         call-trainer
         call-trainer/values
         finish!
         entry-callbacks
         forget-batch-size!
         logged-attempt
         moved
         note-batch-size!
         note-hook-save!
         publish-epoch!
         publish-steps!
         set-up!
         tear-down!
         trainer-device
         transfer
         warn-eval-layers!
         warn-train!
         with-failure-protocol)

(define-logger rktorch-train)

(define (call-in-hook r name thunk)
  (define outer (run-hook r))
  (set-run-hook! r name)
  (begin0 (thunk) (set-run-hook! r outer)))

(define (call-trainer r name . args)
  (define tr (run-trainer r))
  (define proc (trainer-hook tr name))
  (and proc (call-in-hook r name (lambda () (apply proc tr r args)))))

(define (call-trainer/values r name args)
  (define tr (run-trainer r))
  (define proc (trainer-hook tr name))
  (and proc
       (call-in-hook r name (lambda () (call-with-values (lambda () (apply proc tr r args)) list)))))

(define (call-callback r cb name args)
  (define proc (callback-hook cb name))
  (and proc (call-in-hook r name (lambda () (apply proc cb r args)))))

(define (call-callbacks r name cbs . args)
  (for ([cb (in-list cbs)])
    (call-callback r cb name args)))

(define (late? cb) (memq (callback-kind cb) '(monitor checkpoint)))

(define after-trainer-hook? (make-parameter #f))

(define (note-hook-save! r)
  (when (and (or (after-trainer-hook?) (eq? (run-hook r) 'on-train-batch-end))
             (not (run-book-writes-at-save r)))
    (set-run-book-writes-at-save! r (book-writes (run-book r)))))

(define (stale-save-advice logged-by earlier-save-at)
  (match* (logged-by earlier-save-at)
    [(_ #f) "log before saving"]
    [(#f _) "log in training-step instead"]
    [(_ _) "list the saving callback last"]))

(define (warn-stale-save! r name logged-by earlier-save-at)
  (unless (run-stale-save-warned? r)
    (set-run-stale-save-warned?! r #t)
    (define culprit (if logged-by (format "~a callback" logged-by) "trainer"))
    (define saved
      (if earlier-save-at
          "after a checkpoint was saved earlier in this hook"
          "after saving a checkpoint earlier in this hook"))
    (~> (string-append "fit: the ~a logged in ~a ~a, so that file does not hold the value and a"
                       " resume from it is not exact; ~a")
        (format culprit name saved (stale-save-advice logged-by earlier-save-at))
        warn-train!)))

(define (check-stale-save! r name logged-by earlier-save-at)
  (define at (run-book-writes-at-save r))
  (when (and at (~> (run-book r) book-writes (> at)))
    (set-run-book-writes-at-save! r #f)
    (warn-stale-save! r name logged-by earlier-save-at)))

(define (call-callbacks-watching-saves r name cbs args)
  (for ([cb (in-list cbs)])
    (define earlier-save-at (run-book-writes-at-save r))
    (call-callback r cb name args)
    (check-stale-save! r name (callback-name cb) earlier-save-at)))

(define (call-late-callbacks r name cbs args)
  (set-run-book-writes-at-save! r #f)
  (parameterize ([after-trainer-hook? #t])
    (call-callbacks-watching-saves r name cbs args)))

(define (call-hooks r name . args)
  (define h (hook-named name))
  (define cbs (if (memq 'callback (hook-sides h)) (run-callbacks r) '()))
  (define (trainer!) (apply call-trainer r name args))
  (match (hook-order h)
    ['by-kind
     (define-values (late early) (partition late? cbs))
     (parameterize ([after-trainer-hook? #f])
       (apply call-callbacks r name early args)
       (trainer!))
     (call-late-callbacks r name late args)]
    ['trainer-first
     (trainer!)
     (apply call-callbacks r name cbs args)]
    [_ #:when (eq? name 'on-train-batch-end)
     (set-run-book-writes-at-save! r #f)
     (call-callbacks-watching-saves r name cbs args)
     (define earlier-save-at (run-book-writes-at-save r))
     (trainer!)
     (check-stale-save! r name #f earlier-save-at)]
    [_
     (apply call-callbacks r name cbs args)
     (trainer!)]))

(define (moved v dev)
  (match v
    [(? tensor?) (to v dev)]
    [(cons a d) (cons (moved a dev) (moved d dev))]
    [(? hash?) (hash-map/copy v (lambda (key held) (values key (moved held dev))))]
    [_ v]))

(define (transfer r dev batch)
  (define before (or (call-trainer/values r 'on-before-batch-transfer batch) batch))
  (define arrived (moved before dev))
  (or (call-trainer/values r 'on-after-batch-transfer arrived) arrived))

(define (leading-tensor v)
  (match v
    [(? tensor?) v]
    [(cons a d) (or (leading-tensor a) (leading-tensor d))]
    [_ #f]))

(define (note-batch-size! r batch)
  (set-run-batch-size!
   r
   (match (leading-tensor batch)
     [#f 1]
     [t (match (shape t)
          ['() 1]
          [(cons rows _) rows])])))

(define (forget-batch-size! r)
  (set-run-batch-size! r 1))

(define (trainer-device tr)
  (match (append (parameters tr) (buffers tr))
    ['() (cpu-device)]
    [(cons t _) (device t)]))

(define (stateful-key-clash cbs)
  (check-duplicates (map callback-state-key
                         (filter (lambda (cb) (callback-hook cb 'state-dict)) cbs))))

(define (entry-callbacks r who passed #:fast? fast?)
  (define own (or (call-trainer r 'configure-callbacks) '()))
  (define own-identities (map callback-identity own))
  (define merged
    (append own (filter-not (lambda (cb) (memq (callback-identity cb) own-identities)) passed)))
  (define-values (checkpoints others)
    (partition (lambda (cb) (eq? (callback-kind cb) 'checkpoint)) merged))
  (define ordered (filter-not (lambda (cb) (and fast? (late? cb))) (append others checkpoints)))
  (match (stateful-key-clash ordered)
    [#f ordered]
    [key (raise-arguments-error
          who (format "two stateful callbacks share the state key ~s" key))]))

(define (set-up! r stage)
  (set-run-set-up?! r #t)
  (call-hooks r 'setup stage))

(define (tear-down! r stage)
  (set-run-torn-down?! r #t)
  (call-hooks r 'teardown stage))

(define (publish! r metrics step #:epoch? epoch?)
  (define row
    (if (and epoch? (not (hash-has-key? metrics 'epoch)))
        (hash-set metrics 'epoch (run-epoch r))
        metrics))
  (unless (hash-empty? metrics)
    (for ([l (in-list (run-loggers r))])
      (logger-log-metrics! l row step))))

(define (publish-steps! r loop step)
  (publish! r (read-steps! (run-book r) loop) step #:epoch? (eq? loop 'train)))

(define (publish-epoch! r loop step)
  (publish! r (read-epoch! (run-book r) loop) step #:epoch? #t))

(define (finish! r status)
  (set-run-finished?! r #t)
  (set-run-outcome! r status)
  (for ([l (in-list (run-loggers r))])
    (logger-finalize! l status)))

(define (warn-train! message)
  (log-rktorch-train-warning message)
  (eprintf "rktorch-train: ~a\n" message))

(define (warn-eval-layers! r)
  (define n (match (run-trainer r) [(? layer? tr) (eval-layer-count tr)] [_ 0]))
  (when (positive? n)
    (warn-train!
     (format "fit: ~a layer(s) in eval mode at the start of training; they stay in eval mode" n))))

(define (logged-attempt what thunk)
  (with-fault-handlers ([exn:fail? (lambda (e)
                                     (when (native-fault? e)
                                       (note-native-fault! (format "running ~a during failure recovery" what)))
                                     (log-rktorch-train-warning "~a raised: ~a" what (exn-message e)))])
    (thunk)))

(define (recover! r stage e absorb-break?)
  (parameterize-break #f
    (for ([cb (in-list (run-callbacks r))])
      (logged-attempt 'on-exception (lambda () (call-callback r cb 'on-exception (list e)))))
    (for ([l (in-list (run-loggers r))])
      (logged-attempt 'logger-finalize! (lambda () (logger-finalize! l 'failed))))
    (when (and (run-set-up? r) (not (run-torn-down? r)))
      (logged-attempt 'teardown (lambda () (tear-down! r stage))))
    (set-run-finished?! r #t)
    (set-run-outcome! r 'failure)
    (when absorb-break?
      (with-handlers ([exn:break? void])
        (parameterize-break #t (sleep 0))))))

(define (fault? v) (or (exn:fail? v) (exn:break? v)))

(define (call-with-failure-protocol r stage thunk)
  (define breaks? (break-enabled))
  (with-handlers ([fault? (lambda (e) (recover! r stage e breaks?) (raise e))])
    (thunk)))

(define-syntax-parse-rule (with-failure-protocol r:expr stage:expr body:expr ...+)
  (call-with-failure-protocol r stage (lambda () body ...)))
