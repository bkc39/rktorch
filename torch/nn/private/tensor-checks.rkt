#lang racket/base

(require (only-in racket/contract/base flat-named-contract integer-in)
         (only-in racket/match match-define)
         (only-in "../../foreign.rkt"
                  device dtype eq full max min numel shape stack tensor->list tensor? where)
         (only-in "../../foreign/raw/scalar.rkt" largest-int64)
         (only-in "../../foreign/raw/tensor.rkt" integer-dtype?))

(provide float-dtype?
         in-range?
         integer-dtype?
         int64-min
         int64/c
         int64?
         labels/c
         rank-of
         rows
         same-device?
         same-rows?
         tensor-of?)

(define (float-dtype? dt)
  (and (memq dt '(float16 bfloat16 float32 float64)) #t))

(define (int64? dt)
  (eq? dt 'int64))

(define int64-min (- (expt 2 63)))

(define int64/c (integer-in int64-min largest-int64))

(define (rank-of v)
  (length (shape v)))

(define (tensor-of? v ranks dtype?)
  (and (tensor? v) (memv (rank-of v) ranks) (dtype? (dtype v)) #t))

(define labels/c
  (flat-named-contract 'labels (lambda (v) (tensor-of? v '(1) int64?))))

(define (rows v)
  (match-define (cons n _) (shape v))
  n)

(define (same-rows? a b)
  (= (rows a) (rows b)))

(define (same-device? a b)
  (equal? (device a) (device b)))

(define (zero-like t)
  (full 0 #:dtype (dtype t) #:device (device t)))

(define (in-range? t bound [ignore-index #f])
  (or (zero? (numel t))
      (let ([kept (if ignore-index (where (eq t ignore-index) (zero-like t) t) t)])
        (match-define (list lo hi) (tensor->list (stack (list (min kept) (max kept)))))
        (and (<= 0 lo) (< hi bound)))))
