#lang racket/base

(require (only-in racket/contract/base
                  ->* >/c >=/c and/c listof non-empty-listof or/c procedure-arity-includes/c)
         (only-in racket/list check-duplicates)
         (only-in "../data/dataset.rkt" dataset?)
         (only-in "../foreign.rkt" seed/c)
         (only-in "private/types.rkt" callback? define-named-contract)
         (only-in "probe.rkt" probe-pool/c)
         (only-in "trainer.rkt" define-callback define-hook define-init define-state-key))

(define (distinct? vs)
  (not (check-duplicates vs)))

(define-named-contract probe-floors/c
  (and/c (listof (or/c 'random-init 'pixels)) distinct?))

(define-callback probe-evaluator (prefix)
  #:contract (->* (dataset?)
                  (#:forward (or/c #f (procedure-arity-includes/c 2))
                   #:pool probe-pool/c
                   #:batch-size exact-positive-integer?
                   #:classes (or/c #f exact-positive-integer?)
                   #:select-per-class exact-positive-integer?
                   #:split-seed seed/c
                   #:weight-decays (non-empty-listof (>=/c 0))
                   #:max-iter exact-positive-integer?
                   #:k exact-positive-integer?
                   #:temperature (>/c 0)
                   #:every-n-epochs exact-positive-integer?
                   #:floors probe-floors/c
                   #:name symbol?)
                  callback?)
  #:kind plain
  (define-init (dataset
                #:forward [forward #f]
                #:pool [pool 'cls]
                #:batch-size [batch-size 1024]
                #:classes [classes #f]
                #:select-per-class [per-class 500]
                #:split-seed [split-seed 0]
                #:weight-decays [weight-decays '(1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1)]
                #:max-iter [max-iter 1000]
                #:k [k 20]
                #:temperature [temperature 0.07]
                #:every-n-epochs [every-n-epochs 1]
                #:floors [wanted '(random-init pixels)]
                #:name [name 'probe])
    (set! prefix name))
  (define-state-key (format "probe-evaluator/~a" prefix))
  (define-hook (setup _stage) (void))
  (define-hook (on-train-start) (void))
  (define-hook (on-train-epoch-end) (void))
  (define-hook (state-dict) (hasheq))
  (define-hook (load-state! _state) (void)))
