#lang racket/base

(require (only-in racket/match match*)
         (only-in "state.rkt"
                  epoch-schedule-val-count epoch-schedule-val-every epoch-schedule-val-interval
                  run-schedule))

(provide at-train-epoch-end?)

(define (at-train-epoch-end? choice r)
  (match* (choice (run-schedule r))
    [((? boolean? b) _) b]
    [('auto #f) #t]
    [('auto p)
     (cond
       [(not (= 1 (epoch-schedule-val-every p))) #f]
       [(zero? (epoch-schedule-val-count p)) #t]
       [else (and (memv (epoch-schedule-val-interval p) '(#f 1 1.0)) #t)])]))
