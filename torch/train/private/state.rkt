#lang racket/base

(require (only-in threading ~>)
         (only-in "book.rkt" make-book))

(provide (struct-out run-struct)
         (struct-out epoch-schedule)
         fresh-run
         live?
         nth-window?
         resume-as!
         row-due?
         run-loop)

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
             [schedule #:auto])
  #:auto-value #f
  #:mutable
  #:name run-struct
  #:constructor-name make-run)

(struct epoch-schedule
  (train-count val-count val-every val-interval max-epochs max-steps log-every))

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

(define (resume-as! r phase [rng #f])
  (set-run-resumes-as! r phase)
  (set-run-resume-rng! r rng))

(define (nth-window? r n)
  (~> r run-batches-stepped add1 (modulo n) zero?))

(define (row-due? r)
  (or (run-stop? r) (~> r run-schedule epoch-schedule-log-every (nth-window? r _))))

(define (run-loop r)
  (if (eq? (run-current-stage r) 'train) 'train 'eval))
