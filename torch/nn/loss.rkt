#lang racket/base

(require (only-in racket/contract/base -> ->* >/c and/c integer-in listof or/c)
         (only-in "../foreign.rkt"
                  device device-type mean mul sub tensor? to-device to-dtype)
         (only-in "../generated.rkt"
                  [binary-cross-entropy-with-logits
                   g:binary-cross-entropy-with-logits]
                  [cross-entropy-loss g:cross-entropy-loss]
                  [ctc-loss-intlist g:ctc-loss-intlist]
                  [huber-loss g:huber-loss]
                  [l1-loss g:l1-loss]
                  [nll-loss g:nll-loss])
         (only-in "../foreign/raw/scalar.rkt" largest-int64)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/tensor-checks.rkt" int64/c))

(define/contract-out (mse-loss prediction target) ;; noqa
  (-> tensor? tensor? tensor?)
  (define d (sub prediction target))
  (mean (mul d d)))

(define/contract-out (cross-entropy logits targets) ;; noqa
  (-> tensor? tensor? tensor?)
  (g:cross-entropy-loss logits (to-dtype targets 'int64) #f 1 -100 0.0))

(define/contract-out (binary-cross-entropy-with-logits logits targets ;; noqa
                                                        #:weight [weight #f]
                                                        #:pos-weight [pos-weight #f])
  (->* [tensor? tensor?]
       [#:weight (or/c tensor? #f) #:pos-weight (or/c tensor? #f)]
       tensor?)
  (g:binary-cross-entropy-with-logits logits targets weight pos-weight 1))

(define/contract-out (huber-loss prediction target #:delta [delta 1.0]) ;; noqa
  (->* [tensor? tensor?] [#:delta (>/c 0)] tensor?)
  (g:huber-loss prediction target 1 (exact->inexact delta)))

(define/contract-out (l1-loss prediction target) ;; noqa
  (-> tensor? tensor? tensor?)
  (g:l1-loss prediction target 1))

(define input-lengths/c (and/c (listof (integer-in 1 largest-int64)) pair?))
;; a 0 target length is a valid empty transcript
(define target-lengths/c (and/c (listof (integer-in 0 largest-int64)) pair?))

;; log-probs is (T N C) log-softmaxed frames; targets is (N S) labels.
;; Reduction is fixed to torch's mean like cross-entropy above.
(define/contract-out (ctc-loss log-probs targets
                           #:input-lengths input-lengths
                           #:target-lengths target-lengths
                           #:blank [blank 0]
                           #:zero-infinity? [zero-infinity? #f])
  (->* (tensor? tensor?
        #:input-lengths input-lengths/c
        #:target-lengths target-lengths/c)
       (#:blank (integer-in 0 largest-int64)
        #:zero-infinity? boolean?)
       tensor?)
  (define home (device log-probs))
  (define via-cpu? (mps-ctc-backward-wrong? home target-lengths))
  (define (placed t) (if via-cpu? (to-device t 'cpu) t))
  (define loss
    (g:ctc-loss-intlist (placed log-probs) (placed (to-dtype targets 'int64))
                        input-lengths target-lengths blank 1 zero-infinity?))
  (if via-cpu? (to-device loss home) loss))

;; WORKAROUND (#258), remove once a pinned libtorch fixes it upstream:
;; libtorch 2.14's MPS ctc_loss backward returns wrong or NaN gradients once
;; a target reaches 512 labels (2S+1 past a 1024-thread threadgroup); its
;; forward is right, and below 512 both match the CPU
(define (mps-ctc-backward-wrong? dev target-lengths)
  (and (eq? (device-type dev) 'mps)
       (<= 512 (apply max target-lengths))))

(define reductions '#hasheq((none . 0) (mean . 1) (sum . 2)))

(define/contract-out (nll-loss log-probs targets ;; noqa
                               #:weight [weight #f]
                               #:reduction [reduction 'mean]
                               #:ignore-index [ignore-index -100])
  (->* (tensor? tensor?)
       (#:weight (or/c tensor? #f)
        #:reduction (or/c 'none 'mean 'sum)
        #:ignore-index int64/c)
       tensor?)
  (g:nll-loss log-probs (to-dtype targets 'int64) weight
              (hash-ref reductions reduction) ignore-index))
