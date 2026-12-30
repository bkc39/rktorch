#lang racket/base

(require (only-in racket/contract/base or/c)
         (only-in racket/match match match* match-define)
         (only-in "../../foreign.rkt" dtype shape)
         (only-in "../../foreign/contracts.rkt" float-verdict)
         (only-in "../../foreign/math-contracts.rkt" one-dtype-verdict)
         (only-in "../../foreign/raw/cas.rkt" cas-claim!)
         (only-in "../../generated.rkt" broadcast-tensors)
         (only-in "tensor-checks.rkt" float-dtype?))

(provide both-float-verdict
         class-index-verdict
         class-verdict
         class-weight-verdict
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

(define (class-count logits)
  (match (shape logits)
    ['() #f]
    [(list n) n]
    [(list* _ n _) n]))

(define (index-shape? targets logits)
  (match* (targets logits)
    [((or '() '(1)) (list _)) #t]
    [((cons n rest) (list* n _ rest)) #t]
    [(_ _) #f]))

(define (class-index-verdict logits targets)
  (define s (shape logits))
  (define u (shape targets))
  (define d (dtype targets))
  (cond
    [(null? s) "the logits have no dimension of classes"]
    [(not (memq d '(int64 uint8))) (format "classes are int64 or uint8, not ~a" d)]
    [(index-shape? u s) #t]
    [else (format "classes of shape ~s do not fit the shape ~s" u s)]))

(define (class-verdict logits targets ignore-index)
  (define s (shape logits))
  (define u (shape targets))
  (define d (dtype targets))
  (define probabilities? (float-dtype? d))
  (cond
    [(and (pair? s) (equal? s u))
     (cond
       [(not probabilities?) (format "class probabilities are floats, not ~a" d)]
       [(negative? ignore-index) #t]
       [else "#:ignore-index is for classes, not for class probabilities"])]
    [(and (pair? s) probabilities?)
     (format "class probabilities of shape ~s do not fit the shape ~s" u s)]
    [else (class-index-verdict logits targets)]))

(define (class-weight-verdict logits weight)
  (define classes (and weight (class-count logits)))
  (cond
    [(not weight) #t]
    [(equal? (shape weight) (list classes)) (one-dtype-verdict (list logits weight))]
    [else (format "a weight of shape ~s is not one for each of ~a classes"
                  (shape weight) classes)]))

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
