#lang racket/base

(require (only-in racket/contract/base -> ->* >=/c non-empty-listof or/c)
         (only-in "../nn/layer.rkt" child-ref layer?)
         (only-in "trainer.rkt"
                  callback? define-callback define-hook define-init define-state-key trainer?))

(struct settings (backbone at growth ratio initial align? train-bn? index))

(define-callback backbone-finetuning (config)
  #:contract
  (->* ()
       (#:backbone (-> trainer? (or/c #f layer? (non-empty-listof layer?)))
        #:unfreeze-backbone-at-epoch exact-nonnegative-integer?
        #:lambda-func (-> exact-nonnegative-integer? (>=/c 0))
        #:backbone-initial-ratio-lr (>=/c 0)
        #:backbone-initial-lr (or/c #f (>=/c 0))
        #:should-align? boolean?
        #:train-bn? boolean?
        #:optimizer exact-nonnegative-integer?)
       callback?)
  #:kind plain
  (define-init (#:backbone [backbone (lambda (tr) (child-ref tr "backbone"))]
                #:unfreeze-backbone-at-epoch [at 10]
                #:lambda-func [lambda-func (lambda (_epoch) 2.0)]
                #:backbone-initial-ratio-lr [ratio 0.1]
                #:backbone-initial-lr [initial #f]
                #:should-align? [align? #t]
                #:train-bn? [train-bn? #t]
                #:optimizer [index 0])
    (set! config (settings backbone at lambda-func ratio initial align? train-bn? index)))
  (define-state-key "BackboneFinetuning")
  (define-hook (setup _stage)
    (error 'backbone-finetuning "not implemented")))
