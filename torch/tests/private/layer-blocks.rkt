#lang racket/base

(require (only-in racket/match match match-define)
         (only-in threading ~>)
         "../../main.rkt"
         "../../nn.rkt")

(provide BasicBlock CachedAttention CausalSelfAttention Stack Stage TransformerBlock)

(define-layer (FeedForward width)
  (define-field* [up (Linear width (* 4 width))]
                 [down (Linear (* 4 width) width)])
  (define-forward (x) (~> x up gelu down)))

(define-layer (CausalSelfAttention width heads max-t #:dropout [dropout 0.0])
  (define head-dim (quotient width heads))
  (define-field* [wq (Linear width width)]
                 [wk (Linear width width)]
                 [wv (Linear width width)]
                 [wo (Linear width width)]
                 [mask (~> (ones max-t max-t) tril (eq 0) Buffer)]
                 [drop (Dropout #:p dropout)])
  (define-forward (x)
    (match-define (list batch seq-len _) (shape x))
    (define (split-heads m)
      (~> m (reshape batch seq-len heads head-dim) (transpose 1 2)))
    (define keys (~> x wk split-heads (transpose 2 3)))
    (define values (~> x wv split-heads))
    (define hidden (~> mask (narrow 0 0 seq-len) (narrow 1 0 seq-len)))
    (~> x wq split-heads (@ keys) (/ (sqrt head-dim)) (masked-fill hidden -inf.0) (softmax -1)
        drop (@ values) (transpose 1 2) (reshape batch seq-len width) wo)))

(define-layer (TransformerBlock width heads max-t #:dropout [dropout 0.1])
  (define-field* [norm1 (LayerNorm width)]
                 [attention (CausalSelfAttention width heads max-t #:dropout dropout)]
                 [norm2 (LayerNorm width)]
                 [mlp (FeedForward width)])
  (define-forward (x)
    (define h (+ x (attention (norm1 x))))
    (+ h (mlp (norm2 h)))))

(define-layer (Stack depth width heads max-t)
  (define-field* [blocks (LayerList (for/list ([_ (in-range depth)])
                                      (TransformerBlock width heads max-t)))]
                 [norm (LayerNorm width)])
  (define-forward (x)
    (norm (for/fold ([h x]) ([block (in-layers blocks)]) (block h)))))

(define (projection in out stride)
  (and (not (and (= in out) (= stride 1)))
       (Sequential (Conv2d in out 1 #:stride stride #:bias? #f) (BatchNorm2d out))))

(define-layer (BasicBlock in out #:stride [stride 1])
  (define-field* [conv1 (Conv2d in out 3 #:stride stride #:padding 1 #:bias? #f)]
                 [bn1 (BatchNorm2d out)]
                 [conv2 (Conv2d out out 3 #:padding 1 #:bias? #f)]
                 [bn2 (BatchNorm2d out)]
                 [shortcut (projection in out stride)])
  (define-forward (x)
    (relu (+ (~> x conv1 bn1 relu conv2 bn2)
             (if shortcut (shortcut x) x)))))

(define-layer (Stage in width depth #:stride [stride 1])
  (define-field blocks
    (LayerList (cons (BasicBlock in width #:stride stride)
                     (for/list ([_ (in-range (sub1 depth))]) (BasicBlock width width)))))
  (define-forward (x)
    (for/fold ([h x]) ([block (in-layers blocks)]) (block h))))

(define-layer (CachedAttention width heads)
  (define head-dim (quotient width heads))
  (define-field* [qkv (Linear width (* 3 width))]
                 [out (Linear width width)]
                 [cache #f])
  (define-forward (x #:cached? [cached? #f])
    (match-define (list batch t _) (shape x))
    (define (heads-of i)
      (~> (qkv x) (narrow 2 (* i width) width) (reshape batch t heads head-dim) (transpose 1 2)))
    (define-values (k v)
      (match (and cached? cache)
        [(list k v) (values (cat (list k (heads-of 1)) 2) (cat (list v (heads-of 2)) 2))]
        [#f (values (heads-of 1) (heads-of 2))]))
    (set! cache (and cached? (list k v)))
    (~> (scaled-dot-product-attention (heads-of 0) k v #:causal? (not cached?))
        (transpose 1 2) (reshape batch t width) out)))
