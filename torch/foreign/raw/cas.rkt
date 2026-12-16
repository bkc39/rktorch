#lang racket/base

(require (for-syntax racket/base syntax/parse)
         (only-in racket/unsafe/ops unsafe-struct*-cas! unsafe-struct*-ref)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "regions.rkt" with-cleanup))

(provide cas-add!
         cas-claim!
         cas-claim-when!
         cas-field-claim!
         cas-sites
         cas-take!
         cas-update!
         with-claim)

(module+ private
  (provide site-cas))

(begin-for-syntax
  (define known-sites
    '(update claim collector lifetime probe gate lock tensor-state reaper tally phantom))

  (define-syntax-class site
    #:description "a CAS site named in raw/cas.rkt"
    (pattern ((~literal quote) name:id)
             #:fail-unless (memq (syntax-e #'name) known-sites)
             (format "not one of ~s" known-sites))))

(define-syntax (site-list _stx)
  #`'#,known-sites)

(define cas-sites (site-list))

(struct slot (owner index))

(define (primitive-cas _site target old new)
  (if (box? target)
      (box-cas! target old new)
      (unsafe-struct*-cas! (slot-owner target) (slot-index target) old new)))

(define site-cas (box primitive-cas))

(define (cas! site target old new)
  ((unbox site-cas) site target old new))

(define (take-loop site b)
  (let retry ()
    (define old (unbox b))
    (if (cas! site b old 0)
        old
        (retry))))

(define (claim-loop site target read claimable? to)
  (let retry ()
    (define held (read target))
    (cond
      [(not (claimable? held)) #f]
      [(cas! site target held to) #t]
      [else (retry)])))

(define (slot-ref s)
  (unsafe-struct*-ref (slot-owner s) (slot-index s)))

(define ((holding from) v)
  (eq? v from))

(define-syntax-parse-rule (update-loop s:expr b:expr f:expr)
  (let ([target b]
        [next f])
    (let retry ()
      (define old (unbox target))
      (define new (next old))
      (if (cas! s target old new)
          new
          (retry)))))

(define-syntax-parse-rule (cas-update! b:expr f:expr
                                       (~optional (~seq #:site s:site)
                                                  #:defaults ([s #''update])))
  (update-loop s b f))

(define-syntax-parse-rule (cas-add! b:expr n:expr
                                   (~optional (~seq #:site s:site)
                                              #:defaults ([s #''update])))
  (let ([by n])
    (update-loop s b (lambda (old) (+ old by)))))

(define-syntax-parse-rule (cas-take! b:expr
                                    (~optional (~seq #:site s:site)
                                               #:defaults ([s #''update])))
  (take-loop s b))

(define-syntax-parse-rule (box-claim-loop s:expr b:expr claimable?:expr to:expr)
  (let ([target b]
        [may? claimable?]
        [by to])
    (let retry ()
      (define held (unbox target))
      (cond
        [(not (may? held)) #f]
        [(cas! s target held by) #t]
        [else (retry)]))))

(define-syntax-parse-rule (cas-claim! b:expr from:expr to:expr
                                      (~optional (~seq #:site s:site)
                                                 #:defaults ([s #''claim])))
  (let ([held-from from])
    (box-claim-loop s b (lambda (held) (eq? held held-from)) to)))

(define-syntax-parse-rule (cas-claim-when! b:expr claimable?:expr to:expr #:site s:site)
  (box-claim-loop s b claimable? to))

(define-syntax-parse-rule (cas-field-claim! owner:expr index:expr from:expr to:expr
                                            #:site s:site)
  (claim-loop s (slot owner index) slot-ref (holding from) to))

(define (release-claim! site b)
  (memory-order-release)
  (claim-loop site b unbox (holding #t) #f)
  (memory-order-release))

(define (call-with-claim site b body)
  (memory-order-release)
  (and (claim-loop site b unbox (holding #f) #t)
       (begin
         (memory-order-acquire)
         (with-cleanup (body) #:finally (release-claim! site b)))))

(define-syntax-parse-rule (with-claim b:expr #:site s:site body:expr ...+)
  (call-with-claim s b (lambda () body ...)))
