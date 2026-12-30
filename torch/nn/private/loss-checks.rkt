#lang racket/base

(require (only-in racket/contract/base or/c)
         (only-in racket/match match match-define)
         (only-in "../../foreign.rkt" shape)
         (only-in "../../foreign/contracts.rkt" float-verdict)
         (only-in "../../foreign/math-contracts.rkt" one-dtype-verdict)
         (only-in "../../foreign/raw/cas.rkt" cas-claim!)
         (only-in "../../generated.rkt" broadcast-tensors))

(provide both-float-verdict
         paired-tensors
         paired-verdict
         reduction-code
         reduction/c
         warn-once!)

(define reduction/c (or/c 'none 'mean 'sum))

(define (reduction-code reduction)
  (match reduction
    ['none 0]
    ['mean 1]
    ['sum 2]))

(define (both-float-verdict input target)
  (match (float-verdict input #f)
    [#t (float-verdict target #f)]
    [refusal refusal]))

(define (paired-verdict input target)
  (define s (shape input))
  (define u (shape target))
  (if (equal? s u)
      (match (both-float-verdict input target)
        [#t (one-dtype-verdict (list input target))]
        [refusal refusal])
      (format "the shapes ~s and ~s differ" s u)))

(define warned
  (for/hasheq ([who (in-list '(mse-loss l1-loss smooth-l1-loss huber-loss kl-div))])
    (values who (box #f))))

(define (warn-once! who sentence)
  (when (cas-claim! (hash-ref warned who) #f #t)
    (void (write-string (format "rktorch: ~a: ~a\n" who sentence) (current-error-port)))))

;; libtorch would broadcast by itself, but its backward answers a gradient in
;; the broadcast shape
(define (paired-tensors who input target)
  (define s (shape input))
  (define u (shape target))
  (cond
    [(equal? s u) (values input target)]
    [else
     (warn-once! who
                 (format "the shapes ~s and ~s differ, so they broadcast; ~a"
                         s u "a loss usually needs equal shapes"))
     (match-define (list x y) (broadcast-tensors (list input target)))
     (values x y)]))
