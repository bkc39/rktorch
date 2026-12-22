#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in racket/match match)
         (only-in threading ~>)
         (only-in "private/clock.rkt" current-clock)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "run.rkt" interval/c request-stop!)
         (only-in "trainer.rkt"
                  define-callback define-hook define-init define-reader define-state-key run))

(define-logger rktorch-train)

(define days:hours:minutes:seconds #px"^(\\d+):(\\d\\d):(\\d\\d):(\\d\\d)$")

(define-named-contract timer-duration/c
  (or/c #f (and/c rational? (>=/c 0)) (and/c string? days:hours:minutes:seconds)))

(define (seconds-of duration)
  (match duration
    [(or #f (? real?)) duration]
    [(pregexp days:hours:minutes:seconds (list _ (app string->number parts) ...))
     (for/sum ([part (in-list parts)] [unit (in-list '(86400 3600 60 1))])
       (* part unit))]))

(struct stopwatch (start end offset))

(define (elapsed watch)
  (match watch
    [(stopwatch #f _ offset) offset]
    [(stopwatch start end offset)
     (define seconds (/ (- (or end ((current-clock))) start) 1000.0))
     (+ offset seconds)]))

(define (started watch)
  (struct-copy stopwatch watch [start ((current-clock))]))

(define (stopped watch)
  (struct-copy stopwatch watch [end ((current-clock))]))

(define (stop-when-spent! r limit watch verbose?)
  (define spent (elapsed watch))
  (when (and limit (>= spent limit))
    (request-stop! r)
    (when verbose?
      (log-rktorch-train-info "timer: ~a s of training reach #:duration, ~a s; the fit stops"
                              spent limit))))

(define-callback timer (limit interval verbose? watch)
  #:contract
  (->* () (#:duration timer-duration/c #:interval interval/c #:verbose? boolean?) timer?)
  #:kind plain
  (define-init (#:duration [duration #f] #:interval [checked-each 'step] #:verbose? [log? #t])
    (set! limit (seconds-of duration))
    (set! interval checked-each)
    (set! verbose? log?)
    (set! watch (stopwatch #f #f 0)))
  (define-state-key "Timer")
  (define-hook (setup stage)
    (when (eq? stage 'fit)
      (set! watch (stopwatch #f #f 0))))
  (define-hook (on-fit-start)
    (stop-when-spent! run limit watch verbose?))
  (define-hook (on-train-start) (set! watch (started watch)))
  (define-hook (on-train-batch-end _loss _extra . _batch)
    (when (eq? interval 'step)
      (stop-when-spent! run limit watch verbose?)))
  (define-hook (on-train-epoch-end)
    (when (eq? interval 'epoch)
      (stop-when-spent! run limit watch verbose?)))
  (define-hook (on-train-end) (set! watch (stopped watch)))
  (define-hook (state-dict)
    (hash "time_elapsed" (hash "train" (elapsed watch))))
  (define-hook (load-state! state)
    (set! watch (~> state (hash-ref "time_elapsed" (hash)) (hash-ref "train" 0)
                    (stopwatch #f #f _))))
  (define-reader (time-elapsed)
    #:contract (and/c real? (>=/c 0))
    (elapsed watch))
  (define-reader (time-remaining)
    #:contract (or/c #f real?)
    (and limit (- limit (elapsed watch)))))
