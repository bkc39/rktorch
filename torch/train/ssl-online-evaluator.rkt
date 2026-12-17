#lang racket/base

(require (only-in racket/contract/base ->* >/c flat-named-contract or/c unconstrained-domain->)
         (only-in "../foreign.rkt" dtype seed/c shape tensor?)
         (only-in "../nn/private/tensor-checks.rkt" float-dtype?)
         (only-in "private/types.rkt" callback?)
         (only-in "trainer.rkt" define-callback define-hook define-init define-state-key))

(define integer-dtypes '(int64 int32 int16 int8 uint8))

(define online-features/c
  (flat-named-contract 'online-features
                       (lambda (v)
                         (and (tensor? v)
                              (= (length (shape v)) 2)
                              (positive? (car (shape v)))
                              (float-dtype? (dtype v))))))

(define online-labels/c
  (flat-named-contract 'online-labels
                       (lambda (v)
                         (and (tensor? v)
                              (= (length (shape v)) 1)
                              (memq (dtype v) integer-dtypes)
                              #t))))

(define features-procedure/c
  (unconstrained-domain-> online-features/c online-labels/c))

(define-callback ssl-online-evaluator (head settings)
  #:contract
  (->* (exact-positive-integer? #:classes exact-positive-integer?)
       (#:features features-procedure/c
        #:val-features (or/c #f features-procedure/c)
        #:lr (>/c 0)
        #:seed seed/c
        #:name symbol?)
       callback?)
  #:kind plain
  (define-init (z-dim
                #:classes classes
                #:features [features (lambda (extra _images labels . _) (values extra labels))]
                #:val-features [val-features #f]
                #:lr [lr 1e-4]
                #:seed [seed 0]
                #:name [name 'online])
    (set! settings (list z-dim classes features val-features lr seed name))
    (set! head #f))
  (define-state-key (format "ssl-online-evaluator/~a" (list-ref settings 6)))
  (define-hook (on-fit-start) (error 'unimplemented))
  (define-hook (on-train-epoch-start) (error 'unimplemented))
  (define-hook (on-train-batch-end _loss _extra . _batch) (error 'unimplemented))
  (define-hook (on-validation-batch-end _out . _batch) (error 'unimplemented))
  (define-hook (state-dict) (error 'unimplemented))
  (define-hook (load-state! _state) (error 'unimplemented)))
