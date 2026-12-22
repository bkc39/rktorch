#lang racket/base

(require (only-in racket/contract/base -> ->* or/c)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "trainer.rkt" callback? define-callback define-init))

(define/contract-out (parameter-block name)
  (-> string? string?)
  name)

(define-callback update-monitor (block-of every)
  #:contract
  (->* ()
       (#:block-of (-> string? (or/c #f string?))
        #:every-n-steps (or/c #f exact-positive-integer?))
       callback?)
  #:kind plain
  (define-init (#:block-of [block parameter-block] #:every-n-steps [steps #f])
    (set! block-of block)
    (set! every steps)))
