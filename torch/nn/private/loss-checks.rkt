#lang racket/base

(require (only-in racket/contract/base or/c)
         (only-in racket/match match match* match-define)
         (only-in "../../foreign.rkt" device dtype shape)
         (only-in "../../foreign/autocast.rkt" autocast-enabled?)
         (only-in "../../foreign/contracts.rkt" float-verdict same-dtype-verdict)
         (only-in "../../foreign/raw/cas.rkt" cas-claim!)
         (only-in "../../generated.rkt" broadcast-tensors)
         (only-in "tensor-checks.rkt" float-dtype?))

(provide both-float-verdict
         broadcast-verdict
         class-index-verdict
         class-verdict
         class-weight-verdict
         float-pair-verdict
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

(define (one-dtype-verdict a b)
  (or (and (eq? #t (both-float-verdict a b)) (autocast-enabled? (device a)))
      (same-dtype-verdict a b)))

(define (float-pair-verdict input target)
  (define s (shape input))
  (define u (shape target))
  (if (equal? s u)
      (both-float-verdict input target)
      (format "the shapes ~s and ~s differ" s u)))

(define (paired-verdict input target)
  (match (float-pair-verdict input target)
    [#t (one-dtype-verdict input target)]
    [refusal refusal]))

(define (broadcast-verdict input target)
  (define s (shape input))
  (define u (shape target))
  (or (for/and ([m (in-list (reverse s))] [n (in-list (reverse u))])
        (or (= m n) (= m 1) (= n 1)))
      (format "the shapes ~s and ~s do not broadcast" s u)))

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
  (define logits-shape? (and (pair? s) (equal? s u)))
  (cond
    [(and logits-shape? (not probabilities?))
     (format "class probabilities are floats, not ~a" d)]
    [(and logits-shape? (not (negative? ignore-index)))
     "#:ignore-index is for classes, not for class probabilities"]
    [logits-shape? #t]
    [(and (pair? s) probabilities?)
     (format "class probabilities of shape ~s do not fit the shape ~s" u s)]
    [else (class-index-verdict logits targets)]))

(define (class-weight-verdict logits targets weight)
  (define classes (and weight (class-count logits)))
  (cond
    [(not weight) #t]
    [(not (equal? (shape weight) (list classes)))
     (format "a weight of shape ~s is not one for each of ~a classes" (shape weight) classes)]
    [(float-dtype? (dtype targets)) #t]
    [else (one-dtype-verdict logits weight)]))

(define warned
  (for/hasheq ([who (in-list '(mse-loss l1-loss smooth-l1-loss huber-loss kl-div))])
    (values who (box #f))))

(define (warn-once! who sentence)
  (when (cas-claim! (hash-ref warned who) #f #t)
    (with-handlers ([exn:fail? void])
      (void (write-string (format "rktorch: ~a: ~a\n" who sentence) (current-error-port))))))

;; libtorch would broadcast by itself, but its backward answers a gradient in
;; the broadcast shape
(define (paired-tensors who input target)
  (define s (shape input))
  (define u (shape target))
  (cond
    [(equal? s u) (values input target)]
    [else
     (match-define (list x y) (broadcast-tensors (list input target)))
     (warn-once! who
                 (format "the shapes ~s and ~s differ, so they broadcast; ~a"
                         s u "a loss usually needs equal shapes"))
     (values x y)]))
