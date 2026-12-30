#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre ~datum define-syntax-class id pattern)
                     (only-in "../../train/private/hooks.rkt"
                              callback-hook? definable-hooks hook-batch?
                              hook-formals hook-name trainer-hook?))
         (only-in racket/function curry)
         (only-in racket/match match match-lambda)
         (only-in racket/port open-output-nowhere)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../foreign/raw/fault.rkt" reset-native-fault-latch!)
         (only-in "../../main.rkt" ones zeros)
         (only-in "../../nn.rkt"
                  Linear learning-rate mse-loss parameters sgd step-lr)
         (only-in "../../private/util.rkt" with-temporary-directory)
         (only-in "../../train/private/hooks.rkt" hook-indexed? hook-named)
         (only-in "../../train/private/types.rkt" callback-hook)
         "../../train.rkt"
         (only-in "comparable.rkt" comparable))

(provide apply-keywords
         at?
         batch-indexed?
         callback-state
         call-with-fault-latch-reset
         call-with-logged-messages
         call-with-logged-warnings
         call-with-quiet-stderr
         collecting-finalized
         collecting-hparams
         collecting-logger
         collecting-metrics
         collecting-rows
         collecting-steps
         failing-at
         interval-message
         ManualRecorded
         recorder
         Recorded
         saved-entries
         saved-states
         scenario
         scenario-events
         scenario-exn
         step-each!
         toy-loader
         warnings-matching)

(struct collecting-logger ([metrics #:auto] [hparams #:auto] [finalized #:auto])
  #:auto-value '()
  #:mutable
  #:methods gen:training-logger
  [(define (logger-log-hyperparams! l params)
     (set-collecting-logger-hparams! l (cons params (collecting-logger-hparams l))))
   (define (logger-log-metrics! l metrics step)
     (set-collecting-logger-metrics! l (cons (cons step metrics) (collecting-logger-metrics l))))
   (define (logger-finalize! l status)
     (set-collecting-logger-finalized! l (cons status (collecting-logger-finalized l))))])

(define (collecting-metrics l) (map cdr (collecting-steps l)))
(define (collecting-steps l) (reverse (collecting-logger-metrics l)))
(define (collecting-rows l)
  (map (match-lambda
         [(cons step metrics) (list step (sort (hash-keys metrics) symbol<?))])
       (collecting-steps l)))
(define (collecting-hparams l) (reverse (collecting-logger-hparams l)))
(define (collecting-finalized l) (reverse (collecting-logger-finalized l)))

(define (apply-keywords proc keyword-values . positional)
  (match (sort keyword-values keyword<? #:key car)
    [(list (cons kws vals) ...) (keyword-apply proc kws vals positional)]))

(define (call-with-logged-messages level thunk)
  (define receiver (make-log-receiver (current-logger) level 'rktorch-train))
  (define result (thunk))
  (values result
          (for/list ([event (in-producer (lambda () (sync/timeout 0 receiver)) #f)])
            (vector-ref event 1))))

(define (call-with-logged-warnings thunk)
  (call-with-logged-messages 'warning thunk))

(define (warnings-matching rx warnings)
  (filter (curry regexp-match? rx) warnings))

(define (callback-state cb r)
  ((callback-hook cb 'state-dict) cb r))

(define (saved-entries r keys #:raw [raw '()])
  (with-temporary-directory (dir #:template "entries-~a")
    (define path (build-path dir "saved.ckpt"))
    (save-checkpoint! r path)
    (define tree (read-checkpoint path))
    (for/hash ([key (in-list (append keys raw))])
      (define entry (hash-ref tree key #f))
      (values key (if (member key raw) entry (comparable entry))))))

(define (saved-states path)
  (~> path read-checkpoint (hash-ref "callbacks") comparable))

(define (call-with-quiet-stderr thunk)
  (parameterize ([current-error-port (open-output-nowhere)])
    (thunk)))

(define (at? r epoch batch)
  (and (equal? (run-epoch r) epoch) (equal? (run-batch-index r) batch)))

(define (failing-at epoch batch #:hook [hook '#:on-train-batch-start])
  (define (fail! r . _)
    (when (at? r epoch batch)
      (error 'fit "planned failure")))
  (apply-keywords lambda-callback (list (cons hook fail!))))

(define (call-with-fault-latch-reset thunk)
  (dynamic-wind void thunk reset-native-fault-latch!))

(define interval-message
  (string-append "an integer #:val-check-interval exceeds the training batches"
                 " #:limit-train-batches selects"))

(struct scenario (skip-epoch skip-loss skip-step fail-at stop-at break-twice?
                  step-scheduler? event-box [exn #:mutable])
  #:name scenario-struct
  #:constructor-name scenario-state)

(define (scenario #:skip-epoch [skip-epoch #f] #:skip-loss [skip-loss #f]
                  #:skip-step [skip-step #f] #:fail-at [fail-at #f]
                  #:stop-at [stop-at #f] #:break-twice? [break-twice? #f]
                  #:step-scheduler? [step-scheduler? #f])
  (scenario-state skip-epoch skip-loss skip-step fail-at stop-at break-twice?
                  step-scheduler? (box '()) #f))

(define (scenario-events sc) (reverse (unbox (scenario-event-box sc))))

(define (toy-loader n)
  (dataloader (tensor-dataset (zeros n 2) (ones n 1)) #:batch-size 2))

(define (batch-indexed? name) (hook-indexed? (hook-named name)))

(define (record! sc source name r)
  (define lr
    (match (run-optimizers r)
      ['() #f]
      [(cons opt _) (learning-rate opt)]))
  (define events (scenario-event-box sc))
  (set-box! events
            (cons (list source name (run-epoch r) (run-global-step r)
                        (and (batch-indexed? name) (run-batch-index r)) lr)
                  (unbox events))))

(define (planned-at? place r)
  (define here (list (run-epoch r) (run-batch-index r)))
  (match place
    ['every #t]
    [(list (? pair? places) ...) (and (member here places) #t)]
    [_ (equal? place here)]))

(define (raise-planned sc)
  (cond
    [(scenario-break-twice? sc) (break-thread (current-thread))]
    [else (error 'training-step "planned failure")]))

(begin-for-syntax
  (define (special source name)
    (case name
      [(on-before-batch-transfer on-after-batch-transfer)
       #'((apply values batch))]
      [(on-train-batch-start)
       (if (eq? source 'trainer)
           #'((when (planned-at? (scenario-skip-epoch sc) run) (skip-epoch! run)))
           #'())]
      [(on-exception)
       #'((set-scenario-exn! sc exn)
          (when (scenario-break-twice? sc) (break-thread (current-thread))))]
      [(state-dict) #'((hasheq))]
      [else #'()]))

  (define-syntax-class mode
    #:attributes ([option 1] optimizers training-step)
    (pattern (~datum automatic)
      #:with (option ...) #'()
      #:with optimizers
      #'(define-optimizers
          (record! sc 'trainer 'configure-optimizers run)
          (define opt (sgd (parameters net) #:lr 0.1))
          (define schedule (step-lr opt #:step-size 1 #:gamma 0.5))
          (values opt
                  (if (scenario-step-scheduler? sc)
                      (scheduler-config schedule #:interval 'step)
                      schedule)))
      #:with training-step
      #'(define-training-step (x y)
          (record! sc 'trainer 'training-step run)
          (when (planned-at? (scenario-fail-at sc) run) (raise-planned sc))
          (when (planned-at? (scenario-stop-at sc) run) (request-stop! run))
          (when (planned-at? (scenario-skip-step sc) run) (skip-step! run))
          (and (not (planned-at? (scenario-skip-loss sc) run)) (mse-loss (net x) y))))
    (pattern (~datum manual)
      #:with (option ...) #'(#:automatic-optimization? #f)
      #:with optimizers
      #'(define-optimizers
          (record! sc 'trainer 'configure-optimizers run)
          (values (sgd (parameters net) #:lr 0.1) (sgd (parameters net) #:lr 0.1)))
      #:with training-step
      #'(define-training-step (x y)
          (record! sc 'trainer 'training-step run)
          (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
          #f)))

  (define (hook-definitions source side?)
    (for/list ([h (in-list definable-hooks)] #:when (side? h))
      (define name (hook-name h))
      (define header
        (if (hook-batch? h)
            #`(#,name #,@(hook-formals h) . batch)
            #`(#,name #,@(hook-formals h))))
      #`(define-hook #,header
          (record! sc '#,source '#,name run)
          #,@(special source name)))))

(define (step-each! run opts loss-of)
  (for ([opt (in-list opts)])
    (manual-zero-grads! run opt)
    (manual-backward! run (loss-of))
    (manual-step! run opt)))

(define-syntax-parse-rule (define-recorded-trainer name:id m:mode)
  #:with (hook ...) (hook-definitions 'trainer trainer-hook?)
  (define-trainer name (net sc)
    m.option ...
    (define-init (s) (set! net (Linear 2 1)) (set! sc s))
    (define-callbacks (record! sc 'trainer 'configure-callbacks run) '())
    m.optimizers
    m.training-step
    (define-validation-step (x y)
      (record! sc 'trainer 'validation-step run)
      (mse-loss (net x) y))
    (define-test-step (x y)
      (record! sc 'trainer 'test-step run)
      (mse-loss (net x) y))
    (define-predict-step (x y)
      (record! sc 'trainer 'predict-step run)
      (net x))
    hook ...))

(define-syntax-parse-rule (define-recorder name:id)
  #:with (hook ...) (hook-definitions 'callback callback-hook?)
  (define-callback name (sc)
    (define-state-key "recorder")
    hook ...))

(define-recorded-trainer Recorded automatic)
(define-recorded-trainer ManualRecorded manual)
(define-recorder recorder)
