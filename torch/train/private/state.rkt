#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../../foreign/raw/race-points.rkt" race-point)
         (only-in "book.rkt" make-book))

(provide (struct-out run-struct)
         (struct-out epoch-schedule)
         count-ended-window!
         fresh-run
         live?
         nth-window?
         resume-as!
         row-due?
         run-loop
         with-unbroken-change)

(struct run (trainer
             entry
             device
             book
             callbacks
             loggers
             optimizers
             scheduler-configs
             epoch
             global-step
             batch-size
             eval-batches
             precision
             grad-scaler
             accumulate
             batches-stepped
             [log-every #:auto]
             [stepping-batches #:auto]
             [current-stage #:auto]
             [batch-index #:auto]
             [train-batch-index #:auto]
             [batches-drawn #:auto]
             [resumes-as #:auto]
             [window-eval-batches #:auto]
             [resume-rng #:auto]
             [hook #:auto]
             [stepped? #:auto]
             [step-pending? #:auto]
             [skip-window? #:auto]
             [skip-epoch? #:auto]
             [stop? #:auto]
             [set-up? #:auto]
             [torn-down? #:auto]
             [finished? #:auto]
             [outcome #:auto]
             [book-writes-at-save #:auto]
             [stale-save-warned? #:auto]
             [ckpt-path #:auto]
             [epoch-start-rng #:auto]
             [restoring? #:auto]
             [loaders #:auto]
             [schedule #:auto]
             [averaging #:auto])
  #:auto-value #f
  #:mutable
  #:name run-struct
  #:constructor-name make-run)

(struct epoch-schedule (train-count val-count val-every val-interval max-epochs max-steps))

(define (fresh-run trainer entry device
                   #:callbacks [callbacks '()]
                   #:loggers [loggers '()]
                   #:optimizers [optimizers '()]
                   #:scheduler-configs [scheduler-configs '()]
                   #:epoch [epoch 0]
                   #:global-step [global-step 0]
                   #:batch-size [batch-size 1])
  (make-run trainer entry device (make-book)
            callbacks loggers optimizers scheduler-configs epoch global-step batch-size 0
            '32-true #f 1 0))

(define (live? r) (and (run? r) (not (run-finished? r))))

(define-syntax-parse-rule (with-unbroken-change point:id r:expr change:expr ...+)
  (let ([changed r])
    (race-point point changed)
    (parameterize-break #f
      (begin change (race-point point changed)) ...)))

(define (resume-as! r phase [rng #f])
  (with-unbroken-change resume-phase r
    (set-run-resumes-as! r phase)
    (set-run-resume-rng! r rng)))

(define (count-ended-window! r)
  (when (member (run-resumes-as r) '("batch-end" "validation-end"))
    (set-run-batches-stepped! r (add1 (run-batches-stepped r)))))

(define (nth-window? r n)
  (~> r run-batches-stepped add1 (modulo n) zero?))

(define (row-due? r)
  (or (run-stop? r) (nth-window? r (run-log-every r))))

(define (run-loop r)
  (if (eq? (run-current-stage r) 'train) 'train 'eval))
