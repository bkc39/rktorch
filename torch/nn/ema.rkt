#lang racket/base

(require (only-in racket/contract/base -> ->i any/c contract-out real-in)
         (only-in "../foreign.rkt" device dtype numel shape with-no-grad)
         (only-in "../foreign/addresses.rkt" tensor-storage-ptr)
         (prefix-in g: (only-in "../generated.rkt"
                                foreach-copy! foreach-lerp-scalar!))
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "layer.rkt" layer? parameters))

(struct ema (model average decay count) ;; noqa
  #:constructor-name make-ema
  #:omit-define-syntaxes)

(provide (contract-out
          [ema? (-> any/c boolean?)]
          [ema-average (-> ema? layer?)]
          [ema-decay (-> ema? (real-in 0 1))]))

(define (empty? t)
  (zero? (numel t)))

(define (storages ts)
  (for/hasheqv ([t (in-list ts)] #:unless (empty? t))
    (values (tensor-storage-ptr t) #t)))

(define (separate-copy? model average)
  (define ps (parameters model))
  (define qs (parameters average))
  (define taken (storages ps))
  (and (not (eq? model average))
       (= (length ps) (length qs))
       (for/and ([p (in-list ps)] [q (in-list qs)])
         (and (not (memq q ps))
              (or (empty? q) (not (hash-has-key? taken (tensor-storage-ptr q))))
              (equal? (shape p) (shape q))
              (equal? (device p) (device q))
              (eq? (dtype p) (dtype q))))))

(define (update-average! e update!)
  (define qs (parameters (ema-average e)))
  (unless (null? qs)
    (void (with-no-grad (update! qs (parameters (ema-model e)))))))

(define (copy-parameters! e)
  (update-average! e (lambda (qs ps) (g:foreach-copy! qs ps #f))))

(define/contract-out (ema model average #:decay [decay 0.9999]) ;; noqa
  (->i ([model layer?] [average layer?])
       (#:decay [decay (real-in 0 1)])
       #:pre/name (model average)
       "the average must be a separate layer with the model's parameters, shape for shape, on its device and dtype, sharing no storage with it"
       (separate-copy? model average)
       [result ema?])
  (define e (make-ema model average decay (box 0)))
  (copy-parameters! e)
  e)

(define/contract-out (ema-update! e) ;; noqa
  (-> ema? void?)
  (define n (unbox (ema-count e)))
  (set-box! (ema-count e) (add1 n))
  (cond
    [(zero? n) (copy-parameters! e)]
    [else
     (define weight (real->double-flonum (- 1.0 (ema-decay e))))
     (update-average! e (lambda (qs ps) (g:foreach-lerp-scalar! qs ps weight)))]))

(define/contract-out (ema-n-averaged e) ;; noqa
  (-> ema? exact-nonnegative-integer?)
  (unbox (ema-count e)))

(define/contract-out (set-ema-n-averaged! e n) ;; noqa
  (-> ema? exact-nonnegative-integer? void?)
  (set-box! (ema-count e) n))
