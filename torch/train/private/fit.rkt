#lang racket/base

(require (only-in racket/match match match-define struct*)
         (only-in racket/math exact-floor)
         (only-in (submod "../../data/loader.rkt" private) with-traversal)
         (only-in "../../foreign.rkt" / detach to)
         (only-in "../../foreign/autograd-ops.rkt" reset-grads!)
         (only-in "../../nn/layer.rkt" layer? parameters)
         (only-in "../../nn/optim.rkt" step! zero-grads!)
         (only-in "../logging.rkt" logger-log-hyperparams!)
         (only-in "book.rkt" epoch-end-reached!)
         (only-in "ckpt-alias.rkt" entry-checkpoint)
         (only-in "dispatch.rkt"
                  call-callbacks call-hooks call-trainer/values entry-callbacks finish!
                  forget-batch-size! note-batch-size! publish-epoch! publish-steps! set-up!
                  tear-down! transfer warn-eval-layers! with-failure-protocol)
         (only-in "evaluate.rkt" evaluate)
         (only-in "mid-epoch-tree.rkt" resume-point saved-resume-point window-end?)
         (only-in "plan.rkt"
                  check-plan-resume! plan-accumulate plan-callbacks plan-checkpoint plan-clip
                  plan-device plan-fast? plan-log-every plan-loggers plan-max-epochs
                  plan-max-steps plan-precision plan-sanity plan-stepping-batches plan-train
                  plan-train-count plan-val plan-val-count plan-val-every plan-val-interval)
         (only-in "precision.rkt"
                  backward-pass! call-in-precision check-clippable! configure-precision!
                  count-step! window-step!)
         (only-in "replay.rkt"
                  counting-draws drain-steps! note-epoch-start! replay-saved-batches!
                  restore-epoch-start!)
         (only-in "resume.rkt" restore-modules! restore-rng! restore-training-state!)
         (only-in "state.rkt"
                  epoch-schedule run-accumulate run-batches-stepped run-book run-callbacks
                  run-device run-epoch run-eval-batches run-global-step run-loggers
                  run-optimizers run-scheduler-configs run-skip-epoch? run-skip-window?
                  run-stop? run-trainer
                  set-run-accumulate! set-run-batch-index! set-run-batches-stepped!
                  set-run-callbacks! set-run-current-stage! set-run-epoch! set-run-epoch-start-rng!
                  set-run-loaders! set-run-loggers! set-run-optimizers! set-run-restoring?!
                  set-run-resumes-as! set-run-schedule! set-run-scheduler-configs!
                  set-run-skip-epoch?! set-run-skip-window?! set-run-step-pending?!
                  set-run-stepped?! set-run-stepping-batches! set-run-train-batch-index!
                  set-run-window-eval-batches!)
         (only-in "types.rkt"
                  scheduler-config-frequency scheduler-config-interval
                  scheduler-config-scheduler trainer-automatic? trainer-hook))

(provide run-fit
         start-entry!)

(define (start-entry! r who callbacks loggers move-to
                      #:fast? [fast? #f] #:checkpoint [checkpoint #f] #:check-alias [check! void])
  (define callbacks* (entry-callbacks r who callbacks #:fast? fast?))
  (define source (entry-checkpoint r who checkpoint callbacks*))
  (when (and (symbol? checkpoint) source)
    (check! source))
  (set-run-callbacks! r callbacks*)
  (set-run-loggers! r loggers)
  (set-up! r who)
  (when source
    (restore-modules! r source))
  (when move-to
    (for ([layer (in-list (cons (run-trainer r) (run-callbacks r)))]
          #:when (layer? layer))
      (to layer move-to)))
  source)

(define (automatic? r)
  (trainer-automatic? (run-trainer r)))

(define (step-schedulers! r interval index)
  (for ([c (in-list (run-scheduler-configs r))]
        #:when (and (automatic? r)
                    (eq? (scheduler-config-interval c) interval)
                    (zero? (modulo (add1 index) (scheduler-config-frequency c)))))
    (step! (scheduler-config-scheduler c))))

(define (max-steps-reached? r p)
  (and (plan-max-steps p) (>= (run-global-step r) (plan-max-steps p))))

(define (done? r p)
  (or (run-stop? r)
      (and (plan-max-epochs p) (>= (run-epoch r) (plan-max-epochs p)))
      (max-steps-reached? r p)))

(define (epoch-over? r p)
  (or (run-stop? r) (run-skip-epoch? r) (max-steps-reached? r p)))

(define (window-start? r i)
  (zero? (modulo i (run-accumulate r))))

(define (last-batch? p i)
  (= i (sub1 (plan-train-count p))))

(define (ends-window? r p i)
  (window-end? i (run-accumulate r) (plan-train-count p)))

(define (val-check-batches p)
  (match (plan-val-interval p)
    [#f (plan-train-count p)]
    [(? exact-integer? k) k]
    [share (max 1 (exact-floor (* share (plan-train-count p))))]))

(define (val-due? r p i)
  (and (plan-val p)
       (zero? (modulo (add1 (run-epoch r)) (plan-val-every p)))
       (or (run-stop? r) (zero? (modulo (add1 i) (val-check-batches p))))))

(define (validate! r p stage count)
  (evaluate r (plan-val p) count stage))

(define (optimizer-step! r p i #:backward? backward?)
  (unless (run-skip-window? r)
    (window-step! r (plan-clip p) #:backward? backward?))
  (count-step! r)
  (set-run-resumes-as! r "batch-end")
  (step-schedulers! r 'step i))

(define (automatic-step! r p i loss)
  (when (window-start? r i)
    (for ([opt (in-list (run-optimizers r))])
      (call-hooks r 'on-before-zero-grad opt)
      (zero-grads! opt)))
  (when loss
    (backward-pass! r loss))
  (when (ends-window? r p i)
    (optimizer-step! r p i #:backward? (and loss #t))))

(define (train-step! r p i batch)
  (match-define (list loss extra)
    (call-in-precision r (lambda () (call-trainer/values r 'training-step batch))))
  (define a (run-accumulate r))
  (define scaled (and loss (if (= a 1) loss (/ loss a))))
  (when (automatic? r)
    (automatic-step! r p i scaled))
  (define window-end? (ends-window? r p i))
  (set-run-step-pending?! r #f)
  (when window-end?
    (set-run-resumes-as! r "batch-end"))
  (when (last-batch? p i)
    (step-schedulers! r 'epoch (run-epoch r)))
  (apply call-hooks r 'on-train-batch-end (and scaled (detach scaled)) extra batch)
  (forget-batch-size! r)
  (when (publish-due? r p window-end?)
    (publish-steps! r 'train (run-batches-stepped r)))
  (finish-batch! r p i window-end?))

(define (publish-due? r p window-end?)
  (and window-end?
       (or (run-stop? r) (zero? (modulo (add1 (run-batches-stepped r)) (plan-log-every p))))))

(define (count-stepped-batch! r)
  (set-run-batches-stepped! r (add1 (run-batches-stepped r))))

(define (finish-batch! r p i window-end?)
  (define validate? (val-due? r p i))
  (when (and validate? window-end?)
    (reset-grads! (parameters (run-trainer r))))
  (when validate?
    (validate! r p 'validate (plan-val-count p)))
  (when window-end?
    (count-stepped-batch! r)))

(define (train-batch! r p i raw)
  (set-run-batch-index! r i)
  (set-run-stepped?! r #f)
  (set-run-step-pending?! r (automatic? r))
  (when (window-start? r i)
    (set-run-skip-window?! r #f))
  (define batch (transfer r (run-device r) raw))
  (note-batch-size! r batch)
  (apply call-hooks r 'on-train-batch-start batch)
  (cond
    [(run-skip-epoch? r)
     (forget-batch-size! r)
     (set-run-step-pending?! r #f)
     (step-schedulers! r 'epoch (run-epoch r))]
    [else (train-step! r p i batch)]))

(define (train-batches! r p batch from)
  (for ([i (in-range from (plan-train-count p))]
        #:break (epoch-over? r p))
    (set-run-train-batch-index! r i)
    (set-run-resumes-as! r "window-start")
    (when (window-start? r i)
      (set-run-window-eval-batches! r (run-eval-batches r)))
    (train-batch! r p i (batch i))))

(define (finish-saved-batch! r p point)
  (match-define (struct* resume-point ([phase phase] [batch i] [skip-window? skip?]
                                       [stepped? stepped?]))
    point)
  (define window-end? (ends-window? r p i))
  (define past-window? (and window-end? (not (equal? phase "window-start"))))
  (set-run-batch-index! r i)
  (set-run-train-batch-index! r i)
  (set-run-skip-window?! r skip?)
  (set-run-resumes-as! r (if past-window? phase "window-start"))
  (set-run-window-eval-batches! r (run-eval-batches r))
  (set-run-stepped?! r stepped?)
  (match phase
    ["batch-end"
     (when (publish-due? r p window-end?)
       (drain-steps! r))
     (finish-batch! r p i window-end?)]
    ["validation-end"
     (when window-end?
       (count-stepped-batch! r))]
    ["window-start" (void)]))

(define (close-epoch! r)
  (set-run-epoch-start-rng! r #f)
  (set-run-batch-index! r #f)
  (set-run-train-batch-index! r #f)
  (set-run-skip-epoch?! r #f)
  (epoch-end-reached! (run-book r) 'train)
  (call-hooks r 'on-train-epoch-end)
  (publish-epoch! r 'train (sub1 (run-batches-stepped r)))
  (set-run-epoch! r (add1 (run-epoch r))))

(define (train-epoch! r p)
  (set-run-current-stage! r 'train)
  (call-hooks r 'on-train-epoch-start)
  (note-epoch-start! r)
  (with-traversal ([_ batch] (plan-train p))
    (train-batches! r p (counting-draws r batch) 0))
  (close-epoch! r))

(define (resume-epoch! r p point)
  (match-define (struct* resume-point ([next next])) point)
  (set-run-current-stage! r 'train)
  (restore-epoch-start! r point)
  (with-traversal ([_ batch] (plan-train p))
    (define resumed-batch (replay-saved-batches! r point (counting-draws r batch)))
    (set-run-restoring?! r #f)
    (finish-saved-batch! r p point)
    (train-batches! r p resumed-batch next))
  (close-epoch! r)
  (set-run-accumulate! r (plan-accumulate p)))

(define (configure-optimizers! r)
  (define-values (optimizers schedulers)
    (match (call-trainer/values r 'configure-optimizers '())
      [#f (values '() '())]
      [(list optimizers schedulers) (values optimizers schedulers)]))
  (set-run-optimizers! r optimizers)
  (set-run-scheduler-configs! r schedulers))

(define (log-hyperparameters! r)
  (define tr (run-trainer r))
  (define params ((trainer-hook tr 'hyperparameters) tr))
  (for ([l (in-list (run-loggers r))])
    (logger-log-hyperparams! l params)))

(define (run-fit r p)
  (set-run-loaders! r (hash "train" (plan-train p) "val" (plan-val p)))
  (set-run-stepping-batches! r (plan-stepping-batches p))
  (set-run-accumulate! r (plan-accumulate p))
  (configure-precision! r (plan-precision p))
  (set-run-schedule! r (epoch-schedule (plan-train-count p) (or (plan-val-count p) 0)
                                       (plan-val-every p) (plan-val-interval p)
                                       (plan-max-epochs p) (plan-max-steps p)))
  (with-failure-protocol r 'fit
    (set-run-current-stage! r 'train)
    (define checkpoint
      (start-entry! r 'fit (plan-callbacks p) (plan-loggers p) (plan-device p)
                    #:fast? (plan-fast? p) #:checkpoint (plan-checkpoint p)
                    #:check-alias (lambda (source) (check-plan-resume! p source))))
    (define point (and checkpoint (saved-resume-point checkpoint)))
    (configure-optimizers! r)
    (check-clippable! r (plan-clip p))
    (log-hyperparameters! r)
    (call-hooks r 'on-fit-start)
    (when checkpoint
      (restore-training-state! r checkpoint))
    (when (and (plan-val p) (positive? (plan-sanity p)) (not point))
      (call-callbacks r 'on-sanity-check-start (run-callbacks r))
      (validate! r p 'sanity-check (min (plan-sanity p) (plan-val-count p)))
      (call-callbacks r 'on-sanity-check-end (run-callbacks r)))
    (warn-eval-layers! r)
    (define trains? (not (done? r p)))
    (when trains?
      (call-hooks r 'on-train-start))
    (define unfinished-epoch (and (not (done? r p)) point))
    (cond
      [unfinished-epoch (resume-epoch! r p unfinished-epoch)]
      [checkpoint
       (restore-rng! r checkpoint)
       (set-run-restoring?! r #f)]
      [else (void)])
    (for ([_ (in-naturals)]
          #:break (done? r p))
      (train-epoch! r p))
    (when trains?
      (call-hooks r 'on-train-end))
    (call-hooks r 'on-fit-end)
    (tear-down! r 'fit))
  (finish! r 'success)
  r)
