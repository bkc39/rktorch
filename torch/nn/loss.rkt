#lang racket/base

(require (for-syntax (only-in syntax/parse/pre id))
         (only-in racket/contract/base
                  ->* ->i >/c >=/c and/c integer-in listof or/c real-in)
         (only-in racket/match match*)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../foreign.rkt"
                  device device-type div dtype shape tensor tensor? to-device to-dtype)
         (only-in "../generated.rkt"
                  [binary-cross-entropy g:binary-cross-entropy]
                  [binary-cross-entropy-with-logits
                   g:binary-cross-entropy-with-logits]
                  [cross-entropy-loss g:cross-entropy-loss]
                  [ctc-loss-intlist g:ctc-loss-intlist]
                  [huber-loss g:huber-loss]
                  [kl-div g:kl-div]
                  [l1-loss g:l1-loss]
                  [mse-loss g:mse-loss]
                  [nll-loss-nd g:nll-loss-nd]
                  [smooth-l1-loss g:smooth-l1-loss])
         (only-in "../foreign/raw/scalar.rkt" largest-int64)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "private/loss-checks.rkt"
                  both-float-verdict broadcast-verdict class-index-verdict class-verdict
                  class-weight-verdict float-pair-verdict paired-tensors paired-verdict
                  reduction-code reduction/c warn-once!)
         (only-in "private/tensor-checks.rkt" int64/c))

(define-syntax-parse-rule (define-pointwise-loss name:id op:id)
  (define/contract-out (name input target #:reduction [reduction 'mean])
    (->i ([input tensor?] [target tensor?])
         (#:reduction [reduction reduction/c])
         #:pre/desc (input target) (broadcast-verdict input target)
         [result tensor?])
    (define-values (x y) (paired-tensors 'name input target))
    (op x y (reduction-code reduction))))

(define-pointwise-loss mse-loss g:mse-loss)
(define-pointwise-loss l1-loss g:l1-loss)

(define/contract-out (smooth-l1-loss input target ;; noqa
                                     #:reduction [reduction 'mean]
                                     #:beta [beta 1.0])
  (->i ([input tensor?] [target tensor?])
       (#:reduction [reduction reduction/c] #:beta [beta (>=/c 0)])
       #:pre/desc (input target) (broadcast-verdict input target)
       [result tensor?])
  (define-values (x y) (paired-tensors 'smooth-l1-loss input target))
  (define code (reduction-code reduction))
  (if (zero? beta)
      (g:l1-loss x y code)
      (g:smooth-l1-loss x y code (exact->inexact beta))))

(define/contract-out (huber-loss input target ;; noqa
                                 #:reduction [reduction 'mean]
                                 #:delta [delta 1.0])
  (->i ([input tensor?] [target tensor?])
       (#:reduction [reduction reduction/c] #:delta [delta (>/c 0)])
       #:pre/desc (input target) (broadcast-verdict input target)
       [result tensor?])
  (define-values (x y) (paired-tensors 'huber-loss input target))
  (g:huber-loss x y (reduction-code reduction) (exact->inexact delta)))

(define divergence-reduction/c (or/c reduction/c 'batchmean))

(define/contract-out (kl-div input target ;; noqa
                             #:reduction [reduction 'mean]
                             #:log-target? [log-target? #f])
  (->i ([input tensor?] [target tensor?])
       (#:reduction [reduction divergence-reduction/c] #:log-target? [log-target? boolean?])
       #:pre/desc (input target) (both-float-verdict input target)
       #:pre/desc (input target) (broadcast-verdict input target)
       [result tensor?])
  (define (reduced by)
    (g:kl-div input target (reduction-code by) log-target?))
  (match* (reduction (shape input))
    [('batchmean (cons batch _)) (div (reduced 'sum) (tensor batch #:device 'cpu))]
    [('batchmean _) (reduced 'sum)]
    [('mean _)
     (define averaged (reduced 'mean))
     (warn-once! 'kl-div "'mean divides by every element; 'batchmean is the divergence")
     averaged]
    [(_ _) (reduced reduction)]))

(define/contract-out (binary-cross-entropy input target ;; noqa
                                           #:weight [weight #f]
                                           #:reduction [reduction 'mean])
  (->i ([input tensor?] [target tensor?])
       (#:weight [weight (or/c tensor? #f)] #:reduction [reduction reduction/c])
       #:pre/desc (input target) (paired-verdict input target)
       [result tensor?])
  (g:binary-cross-entropy input target weight (reduction-code reduction)))

(define/contract-out (binary-cross-entropy-with-logits ;; noqa
                      logits targets
                      #:weight [weight #f]
                      #:pos-weight [pos-weight #f]
                      #:reduction [reduction 'mean])
  (->i ([logits tensor?] [targets tensor?])
       (#:weight [weight (or/c tensor? #f)]
        #:pos-weight [pos-weight (or/c tensor? #f)]
        #:reduction [reduction reduction/c])
       #:pre/desc (logits targets) (float-pair-verdict logits targets)
       [result tensor?])
  (g:binary-cross-entropy-with-logits logits targets weight pos-weight
                                      (reduction-code reduction)))

(define (class-targets targets)
  (if (eq? (dtype targets) 'uint8) (to-dtype targets 'int64) targets))

(define/contract-out (cross-entropy logits targets ;; noqa
                                    #:weight [weight #f]
                                    #:ignore-index [ignore-index -100]
                                    #:reduction [reduction 'mean]
                                    #:label-smoothing [label-smoothing 0.0])
  (->i ([logits tensor?] [targets tensor?])
       (#:weight [weight (or/c tensor? #f)]
        #:ignore-index [ignore-index int64/c]
        #:reduction [reduction reduction/c]
        #:label-smoothing [label-smoothing (real-in 0 1)])
       #:pre/desc (logits targets ignore-index)
       (class-verdict logits targets (supplied-or ignore-index -100))
       #:pre/desc (logits targets weight)
       (class-weight-verdict logits targets (supplied-or weight))
       [result tensor?])
  (g:cross-entropy-loss logits (class-targets targets) weight (reduction-code reduction)
                        ignore-index (exact->inexact label-smoothing)))

(define/contract-out (nll-loss log-probs targets ;; noqa
                               #:weight [weight #f]
                               #:reduction [reduction 'mean]
                               #:ignore-index [ignore-index -100])
  (->i ([log-probs tensor?] [targets tensor?])
       (#:weight [weight (or/c tensor? #f)]
        #:reduction [reduction reduction/c]
        #:ignore-index [ignore-index int64/c])
       #:pre/desc (log-probs targets) (class-index-verdict log-probs targets)
       #:pre/desc (log-probs targets weight)
       (class-weight-verdict log-probs targets (supplied-or weight))
       [result tensor?])
  (g:nll-loss-nd log-probs (class-targets targets) weight (reduction-code reduction)
                 ignore-index))

(define input-lengths/c (and/c (listof (integer-in 1 largest-int64)) pair?))
;; a 0 target length is a valid empty transcript
(define target-lengths/c (and/c (listof (integer-in 0 largest-int64)) pair?))

;; log-probs is (T N C) log-softmaxed frames; targets is (N S) labels.
(define/contract-out (ctc-loss log-probs targets
                           #:input-lengths input-lengths
                           #:target-lengths target-lengths
                           #:blank [blank 0]
                           #:reduction [reduction 'mean]
                           #:zero-infinity? [zero-infinity? #f])
  (->* (tensor? tensor?
        #:input-lengths input-lengths/c
        #:target-lengths target-lengths/c)
       (#:blank (integer-in 0 largest-int64)
        #:reduction reduction/c
        #:zero-infinity? boolean?)
       tensor?)
  (define home (device log-probs))
  (define via-cpu? (mps-ctc-backward-wrong? home target-lengths))
  (define (placed t) (if via-cpu? (to-device t 'cpu) t))
  (define loss
    (g:ctc-loss-intlist (placed log-probs) (placed (to-dtype targets 'int64))
                        input-lengths target-lengths blank (reduction-code reduction)
                        zero-infinity?))
  (if via-cpu? (to-device loss home) loss))

;; WORKAROUND (#258), remove once a pinned libtorch fixes it upstream:
;; libtorch 2.14's MPS ctc_loss backward returns wrong or NaN gradients once
;; a target reaches 512 labels (2S+1 past a 1024-thread threadgroup); its
;; forward is right, and below 512 both match the CPU
(define (mps-ctc-backward-wrong? dev target-lengths)
  (and (eq? (device-type dev) 'mps)
       (<= 512 (apply max target-lengths))))
