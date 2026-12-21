#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre expr id))
         (only-in racket/contract/base contract? flat-named-contract)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../../nn/layer.rkt" layer?)
         (only-in (submod "../../nn/layer.rkt" private) layer-method)
         (only-in "../../private/contract.rkt" define/contract-out))

(provide callback-best-checkpoint
         callback-hook
         callback-kind
         callback-last-checkpoints
         callback-name
         callback-property
         callback-state-key
         callback-type
         callback?
         define-named-contract
         prop:callback
         prop:trainer
         (struct-out scheduler-config)
         trainer-automatic?
         trainer-defines?
         trainer-hook
         trainer-hparam-names
         trainer?
         (struct-out trainer-info))

(define-syntax-parse-rule (define-named-contract name:id contract:expr)
  (define/contract-out name contract? (flat-named-contract 'name contract)))

(struct trainer-info (forms automatic? hparams))

(struct callback-info (kind type name hook-ref state-key last best))

(define-values (prop:trainer trainer? trainer-info-of)
  (make-struct-type-property 'trainer))

(define-values (prop:callback callback? callback-info-of)
  (make-struct-type-property 'callback))

(struct scheduler-config (scheduler interval frequency)
  #:constructor-name make-scheduler-config)

(define (trainer-defines? tr form)
  (and (memq form (trainer-info-forms (trainer-info-of tr))) #t))

(define (trainer-automatic? tr)
  (trainer-info-automatic? (trainer-info-of tr)))

(define (trainer-hparam-names tr)
  (trainer-info-hparams (trainer-info-of tr)))

(define (trainer-hook tr name)
  (and (layer? tr) (method-hook tr name)))

(define (method-hook layer name)
  (layer-method layer name))

(define (method-state-key cb)
  ((layer-method cb 'state-key) cb))

(define (callback-property kind type
                           #:name [name type]
                           #:hook-ref [hook-ref method-hook]
                           #:state-key [state-key method-state-key]
                           #:last-checkpoints [last #f]
                           #:best-checkpoint [best #f])
  (callback-info kind type name hook-ref state-key last best))

(define (callback-hook cb name)
  ((callback-info-hook-ref (callback-info-of cb)) cb name))

(define (callback-kind cb)
  (callback-info-kind (callback-info-of cb)))

(define (callback-type cb)
  (callback-info-type (callback-info-of cb)))

(define (callback-name cb)
  (callback-info-name (callback-info-of cb)))

(define (callback-last-checkpoints cb)
  (callback-info-last (callback-info-of cb)))

(define (callback-best-checkpoint cb)
  (callback-info-best (callback-info-of cb)))

(define (callback-state-key cb)
  ((callback-info-state-key (callback-info-of cb)) cb))

