#lang racket/base

(require (only-in racket/match match)
         (only-in racket/math exact-floor)
         (only-in "../../data/loader.rkt" dataloader-length)
         (only-in "../../private/contract.rkt" supplied-or)
         (only-in "resume.rkt" check-resume-plan!))

(provide (struct-out plan)
         check-plan-resume!
         fit-plan
         limited-batches)

(define (limited-batches loader limit)
  (define n (dataloader-length loader))
  (match (supplied-or limit 1.0)
    [(? exact-integer? k) (min k n)]
    [share (exact-floor (* n share))]))

(struct plan (device train val callbacks loggers max-epochs max-steps accumulate
              val-every val-interval sanity train-count val-count log-every fast?
              stepping-batches clip precision checkpoint))

(define (stepping-batches max-epochs max-steps accumulate train-count)
  (cond
    [(not max-epochs) max-steps]
    [else
     (define estimated (* (ceiling (/ train-count accumulate)) max-epochs))
     (if max-steps (min estimated max-steps) estimated)]))

(define (check-plan-resume! p source)
  (check-resume-plan! source (plan-max-epochs p) (plan-train p) (plan-val p) (plan-train-count p)))

(define (fit-plan train
                  #:val val
                  #:device device
                  #:callbacks callbacks
                  #:loggers loggers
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
                  #:clip clip
                  #:precision precision
                  #:checkpoint checkpoint)
  (define fast (match fast-dev-run [#f #f] [#t 1] [k k]))
  (define (unless-fast v fast-v) (if fast fast-v v))
  (define epochs (unless-fast max-epochs 1))
  (define steps (or fast max-steps))
  (define train-count (limited-batches train (or fast limit-train)))
  (define p
    (plan device train val callbacks
          (unless-fast loggers '())
          epochs
          steps
          accumulate
          (unless-fast val-every 1)
          (unless-fast val-interval #f)
          (unless-fast sanity 0)
          train-count
          (and val (limited-batches val (or fast limit-val)))
          log-every
          (and fast #t)
          (stepping-batches epochs steps accumulate train-count)
          clip
          precision
          checkpoint))
  (when (and checkpoint (not (symbol? checkpoint)))
    (check-plan-resume! p checkpoint))
  p)
