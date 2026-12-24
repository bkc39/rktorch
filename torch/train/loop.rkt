#lang racket/base

(require (only-in racket/contract/base ->i >/c listof or/c)
         (only-in racket/match match)
         (only-in "../data/loader.rkt" dataloader?)
         (only-in "../foreign.rkt" device?)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "logging.rkt" logger-spec/c stdout-logger)
         (only-in "private/dispatch.rkt" finish! tear-down! trainer-device with-failure-protocol)
         (only-in "private/evaluate.rkt" evaluate)
         (only-in "private/fit.rkt" run-fit start-entry!)
         (only-in "private/plan.rkt" fit-plan limited-batches)
         (only-in "private/precision.rkt" clipping)
         (only-in "private/resume.rkt" checkpoint-source)
         (only-in "private/state.rkt" fresh-run set-run-current-stage! set-run-restoring?!)
         (only-in "private/types.rkt"
                  callback? trainer-automatic?
                  trainer-defines? trainer?)
         (only-in "run.rkt"
                  ckpt-path/c clip-algorithm/c fast-dev-run/c limit/c precision/c run?
                  val-check-interval/c))

(define (selects-a-batch? loader limit)
  (positive? (limited-batches loader limit)))

(define (logger-list spec)
  (match spec
    [#f '()]
    [(? list?) spec]
    [l (list l)]))

(define (checkpoint-of who ckpt-path)
  (match ckpt-path
    [#f #f]
    [(? symbol? alias) alias]
    [path (checkpoint-source who path)]))

(define (evaluation entry trainer loader
                    #:device device #:loggers loggers #:callbacks callbacks #:limit limit
                    #:ckpt-path ckpt-path)
  (define checkpoint (checkpoint-of entry ckpt-path))
  (define r (fresh-run trainer entry (or device (trainer-device trainer))))
  (define outputs
    (with-failure-protocol r entry
      (set-run-current-stage! r entry)
      (start-entry! r entry callbacks loggers device #:checkpoint checkpoint)
      (set-run-restoring?! r #f)
      (begin0 (evaluate r loader (limited-batches loader limit) entry)
              (tear-down! r entry))))
  (finish! r 'success)
  (values r outputs))

(define/contract-out (fit trainer train
                          #:val [val #f]
                          #:max-epochs [max-epochs #f]
                          #:max-steps [max-steps #f]
                          #:device [device #f]
                          #:logger [logger (stdout-logger)]
                          #:callbacks [callbacks '()]
                          #:accumulate-grad-batches [accumulate 1]
                          #:gradient-clip-val [clip-val #f]
                          #:gradient-clip-algorithm [clip-algorithm 'norm]
                          #:precision [precision '32-true]
                          #:check-val-every-n-epoch [val-every 1]
                          #:val-check-interval [val-interval #f]
                          #:num-sanity-val-steps [sanity 2]
                          #:limit-train-batches [limit-train 1.0]
                          #:limit-val-batches [limit-val 1.0]
                          #:log-every-n-steps [log-every 50]
                          #:fast-dev-run [fast-dev-run #f]
                          #:ckpt-path [ckpt-path #f])
  (->i ([trainer trainer?] [train dataloader?])
       (#:val [val (or/c #f dataloader?)]
        #:max-epochs [max-epochs (or/c #f exact-positive-integer?)]
        #:max-steps [max-steps (or/c #f exact-positive-integer?)]
        #:device [device (or/c #f device?)]
        #:logger [logger logger-spec/c]
        #:callbacks [callbacks (listof callback?)]
        #:accumulate-grad-batches [accumulate exact-positive-integer?]
        #:gradient-clip-val [clip-val (or/c #f (>/c 0))]
        #:gradient-clip-algorithm [clip-algorithm clip-algorithm/c]
        #:precision [precision precision/c]
        #:check-val-every-n-epoch [val-every exact-positive-integer?]
        #:val-check-interval [val-interval val-check-interval/c]
        #:num-sanity-val-steps [sanity exact-nonnegative-integer?]
        #:limit-train-batches [limit-train limit/c]
        #:limit-val-batches [limit-val limit/c]
        #:log-every-n-steps [log-every exact-positive-integer?]
        #:fast-dev-run [fast-dev-run fast-dev-run/c]
        #:ckpt-path [ckpt-path ckpt-path/c])
       #:pre/name (max-epochs max-steps fast-dev-run)
       "fit needs #:max-epochs or #:max-steps"
       (or (supplied-or max-epochs) (supplied-or max-steps) (supplied-or fast-dev-run))
       #:pre/name (fast-dev-run ckpt-path)
       "#:fast-dev-run installs no checkpoint callback, so it takes no #:ckpt-path 'best or 'last"
       (not (and (supplied-or fast-dev-run) (memq (supplied-or ckpt-path) '(best last))))
       #:pre/name (trainer) "the trainer has no define-training-step"
       (trainer-defines? trainer 'define-training-step)
       #:pre/name (trainer) "automatic optimization needs define-optimizers"
       (or (not (trainer-automatic? trainer))
           (trainer-defines? trainer 'define-optimizers))
       #:pre/name (trainer val) "a #:val loader needs a define-validation-step"
       (or (not (supplied-or val)) (trainer-defines? trainer 'define-validation-step))
       #:pre/name (train limit-train)
       "#:limit-train-batches selects no batch from this loader"
       (selects-a-batch? train limit-train)
       #:pre/name (val limit-val)
       "#:limit-val-batches selects no batch from this loader"
       (or (not (supplied-or val)) (selects-a-batch? val limit-val))
       #:pre/name (train limit-train val-interval)
       "an integer #:val-check-interval exceeds the training batches #:limit-train-batches selects"
       (match (supplied-or val-interval)
         [(? exact-integer? k) (<= k (limited-batches train limit-train))]
         [_ #t])
       #:pre/name (trainer accumulate clip-val)
       "manual optimization takes no #:accumulate-grad-batches above 1 and no #:gradient-clip-val"
       (or (trainer-automatic? trainer)
           (and (= 1 (supplied-or accumulate 1)) (not (supplied-or clip-val))))
       [result run?])
  (define checkpoint (checkpoint-of 'fit ckpt-path))
  (run-fit (fresh-run trainer 'fit (or device (trainer-device trainer)))
           (fit-plan train
                     #:val val
                     #:device device
                     #:callbacks callbacks
                     #:loggers (logger-list logger)
                     #:max-epochs max-epochs
                     #:max-steps max-steps
                     #:accumulate accumulate
                     #:val-every val-every
                     #:val-interval val-interval
                     #:sanity sanity
                     #:limit-train limit-train
                     #:limit-val limit-val
                     #:log-every log-every
                     #:fast-dev-run fast-dev-run
                     #:clip (and clip-val (clipping clip-val clip-algorithm))
                     #:precision precision
                     #:checkpoint checkpoint)))

(define/contract-out (validate trainer loader
                               #:device [device #f]
                               #:logger [logger (stdout-logger)]
                               #:callbacks [callbacks '()]
                               #:limit-val-batches [limit 1.0]
                               #:ckpt-path [ckpt-path #f])
  (->i ([trainer trainer?] [loader dataloader?])
       (#:device [device (or/c #f device?)]
        #:logger [logger logger-spec/c]
        #:callbacks [callbacks (listof callback?)]
        #:limit-val-batches [limit limit/c]
        #:ckpt-path [ckpt-path ckpt-path/c])
       #:pre/name (trainer) "the trainer has no define-validation-step"
       (trainer-defines? trainer 'define-validation-step)
       #:pre/name (loader limit)
       "#:limit-val-batches selects no batch from this loader"
       (selects-a-batch? loader limit)
       [result run?])
  (define-values (r _outputs)
    (evaluation 'validate trainer loader
                #:device device #:loggers (logger-list logger) #:callbacks callbacks
                #:limit limit #:ckpt-path ckpt-path))
  r)

(define/contract-out (test trainer loader
                           #:device [device #f]
                           #:logger [logger (stdout-logger)]
                           #:callbacks [callbacks '()]
                           #:limit-test-batches [limit 1.0]
                           #:ckpt-path [ckpt-path #f])
  (->i ([trainer trainer?] [loader dataloader?])
       (#:device [device (or/c #f device?)]
        #:logger [logger logger-spec/c]
        #:callbacks [callbacks (listof callback?)]
        #:limit-test-batches [limit limit/c]
        #:ckpt-path [ckpt-path ckpt-path/c])
       #:pre/name (trainer) "the trainer has no define-test-step"
       (trainer-defines? trainer 'define-test-step)
       #:pre/name (loader limit)
       "#:limit-test-batches selects no batch from this loader"
       (selects-a-batch? loader limit)
       [result run?])
  (define-values (r _outputs)
    (evaluation 'test trainer loader
                #:device device #:loggers (logger-list logger) #:callbacks callbacks
                #:limit limit #:ckpt-path ckpt-path))
  r)

(define/contract-out (predict trainer loader
                              #:device [device #f]
                              #:callbacks [callbacks '()]
                              #:limit-predict-batches [limit 1.0]
                              #:ckpt-path [ckpt-path #f])
  (->i ([trainer trainer?] [loader dataloader?])
       (#:device [device (or/c #f device?)]
        #:callbacks [callbacks (listof callback?)]
        #:limit-predict-batches [limit limit/c]
        #:ckpt-path [ckpt-path ckpt-path/c])
       #:pre/name (trainer) "the trainer has no define-predict-step"
       (trainer-defines? trainer 'define-predict-step)
       [result list?])
  (define-values (_r outputs)
    (evaluation 'predict trainer loader
                #:device device #:loggers '() #:callbacks callbacks #:limit limit
                #:ckpt-path ckpt-path))
  outputs)
