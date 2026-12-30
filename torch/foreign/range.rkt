#lang racket/base

(require (only-in racket/match match-define)
         (only-in threading ~> ~>>)
         (only-in "error.rkt" check-handle)
         (only-in "ops.rkt" placement to-dtype)
         (only-in "raw/creation.rkt" tr-arange-on/raw)
         (only-in "raw/tensor.rkt" integer-dtype?)
         (only-in "structs.rkt" wrap-tensor)
         (only-in "tensor-ops.rkt" add mul))

(provide range-tensor)

(define (counted start end step device dtype)
  (define-values (type index dt) (placement device dtype))
  (~>> (tr-arange-on/raw (exact->inexact start) (exact->inexact end) (exact->inexact step)
                         type index dt)
       (check-handle 'arange)
       wrap-tensor))

(define (past-doubles? start end step)
  (define widest (max (abs start) (abs end) (abs step) (abs (- end start))))
  (> widest (expt 2 53)))

(define (range-length start end step dtype)
  (define count-in (if (eq? dtype 'int64) inexact->exact real->double-flonum))
  (match-define (list from to by) (map count-in (list start end step)))
  (~> (- to from) (/ by) ceiling (max 0)))

(define (range-tensor start end step device dtype)
  (define exactly (and (integer-dtype? dtype) (map inexact->exact (list start end step))))
  (cond
    [(and exactly (apply past-doubles? exactly))
     (match-define (list first _ stride) (map truncate exactly))
     (~> (range-length start end step dtype)
         (counted 0 _ 1 device 'int64)
         (mul stride)
         (add first)
         (to-dtype dtype))]
    [else (counted start end step device dtype)]))
