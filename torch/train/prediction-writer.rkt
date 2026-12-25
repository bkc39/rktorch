#lang racket/base

(require (only-in racket/contract/base -> ->* hash/c listof or/c)
         (only-in "../foreign.rkt" tensor?)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init))

(define-named-contract prediction/c
  (or/c tensor? (listof tensor?) (hash/c symbol? tensor? #:immutable #t)))

(define-callback prediction-writer (config pending)
  #:contract
  (->* (path-string?)
       (#:max-shard-size exact-positive-integer?
        #:exists (or/c 'error 'replace))
       callback?)
  #:kind plain
  (define-init (dirpath #:max-shard-size [size (* 512 1024 1024)] #:exists [exists 'error])
    (set! config (list dirpath size exists)))
  (define-hook (setup stage)
    (when (eq? stage 'predict)
      (error 'prediction-writer "not implemented"))))

(define/contract-out (in-predictions dirpath)
  (-> path-string? sequence?)
  (error 'in-predictions "not implemented: ~a" dirpath))
