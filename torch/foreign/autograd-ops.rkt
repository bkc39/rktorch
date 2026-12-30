#lang racket/base

(require (for-syntax racket/base syntax/parse)
         (only-in racket/contract/base -> ->* ->i any listof or/c)
         (only-in racket/match match-lambda)
         syntax/parse/define
         (prefix-in g: (only-in "../generated.rkt"
                                addcdiv! addcmul! copy! lerp-tensor!))
         (only-in "../private/contract.rkt"
                  define/checked-out define/contract-out supplied-or)
         (only-in "contracts.rkt" scalar/c)
         (only-in "error.rkt" check-handle check-ok check-outputs)
         (only-in "raw/autograd.rkt"
                  tr-is-grad-enabled/raw
                  tr-set-grad-enabled/raw
                  tr-tensor-backward-with/raw
                  tr-tensor-detach/raw
                  tr-tensor-grad-fn-name/raw
                  tr-tensor-grad/raw
                  tr-tensor-has-grad/raw
                  tr-tensor-mul!/raw
                  tr-tensor-requires-grad!/raw
                  tr-tensor-requires-grad/raw
                  tr-tensor-sub!/raw
                  tr-tensor-zero!/raw
                  tr-tensors-grad/raw
                  tr-tensors-reset-grad/raw)
         (only-in "raw/memory.rkt" forget-gradient-adoptions!)
         (only-in "raw/pressure.rkt"
                  call-with-ledger collect-at-trough! native-collect-at-troughs
                  refresh-shadows!)
         (only-in "structs.rkt"
                  last-known-shape tensor-impl tensor-impl-shape tensor? tensor-free!
                  tensors-free! wrap-tensor))

(provide collect-at-forward-trough!
         with-gradient
         with-gradients
         with-no-grad)

(define/checked-out (requires-grad! t [on? #t])
  (->* [tensor?] [boolean?] tensor?)
  (check-ok (tr-tensor-requires-grad!/raw t on?) 'requires-grad!)
  t)

(define/contract-out (requires-grad? t) (-> tensor? boolean?)
  (define-values (rc on?) (tr-tensor-requires-grad/raw t))
  (check-ok rc 'requires-grad?)
  on?)

(define/contract-out (grad-fn t) (-> tensor? (or/c string? #f)) ;; noqa
  (define-values (rc name) (tr-tensor-grad-fn-name/raw t))
  (check-ok rc 'grad-fn)
  name)

(define (one-element? shape)
  (= 1 (apply * shape)))

(define (gradient-verdict t gradient)
  (cond
    [gradient
     (define wanted (tensor-impl-shape t))
     (define given (tensor-impl-shape gradient))
     (or (equal? given wanted)
         (format "gradient has shape ~a, not t's ~a" given wanted))]
    [else
     (or (one-element? (last-known-shape t))
         (one-element? (tensor-impl-shape t))
         (format "t has shape ~a, so it needs a gradient of that shape" (last-known-shape t)))]))

(define/contract-out (backward! t [gradient #f] #:retain-graph? [retain-graph? #f])
  (->i ([t tensor?])
       ([gradient (or/c tensor? #f)]
        #:retain-graph? [retain-graph? boolean?])
       #:pre/desc (t gradient)
       (gradient-verdict t (supplied-or gradient))
       [_ void?])
  (check-ok (tr-tensor-backward-with/raw t gradient retain-graph?) 'backward!)
  (if retain-graph?
      (refresh-shadows!)
      (at-trough!)))

;; With gradients off nothing outlives a forward pass but its result, so the
;; return of an outermost layer call is a trough like the end of backward!.
;; With them on it is the peak: the graph holds every intermediate.
(define (collect-at-forward-trough!)
  (define-values (rc on?) (tr-is-grad-enabled/raw))
  (when (and (zero? rc) (not on?))
    (at-trough! #:young? #t)))

(define (at-trough! #:young? [young? #f])
  (if (native-collect-at-troughs)
      (collect-at-trough! #:young? young?)
      (refresh-shadows!)))

(define/contract-out (grad t) (-> tensor? tensor?)
  (wrap-tensor (check-handle 'grad (tr-tensor-grad/raw t))))

(define/contract-out (has-grad? t) (-> tensor? boolean?)
  (define-values (rc on?) (tr-tensor-has-grad/raw t))
  (check-ok rc 'has-grad?)
  on?)

(define/contract-out (maybe-grad t) (-> tensor? (or/c tensor? #f)) ;; noqa
  (and (has-grad? t) (grad t)))

(define/contract-out (detach t) (-> tensor? tensor?)
  (wrap-tensor (check-handle 'detach (tr-tensor-detach/raw t))))

(define/contract-out (grad-enabled?) (-> boolean?)
  (define-values (rc on?) (tr-is-grad-enabled/raw))
  (check-ok rc 'grad-enabled?)
  on?)

(define (set-grad-enabled! on?)
  (check-ok (tr-set-grad-enabled/raw on?) 'set-grad-enabled!))

(define/contract-out (call-with-no-grad thunk) (-> (-> any) any)
  (define was? (grad-enabled?))
  (dynamic-wind (lambda () (set-grad-enabled! #f))
                thunk
                (lambda () (set-grad-enabled! was?))))

(define-syntax-parse-rule (with-no-grad body:expr ...+)
  (call-with-no-grad (lambda () body ...)))

(define/contract-out (sub! t other [alpha 1])
  (->* [tensor? tensor?] [scalar/c] void?)
  (check-ok (tr-tensor-sub!/raw 'sub! t other alpha) 'sub!)
  (void))

(define/contract-out (zero! t) (-> tensor? void?)
  (check-ok (tr-tensor-zero!/raw t) 'zero!)
  (void))

(define/contract-out (mul! t value) (-> tensor? scalar/c void?)
  (check-ok (tr-tensor-mul!/raw 'mul! t value) 'mul!)
  (void))

(define/contract-out (copy! t source) (-> tensor? tensor? void?) ;; noqa
  (void (g:copy! t source #f)))

(define/contract-out (addcmul! t a b [value 1]) ;; noqa
  (->* [tensor? tensor? tensor?] [scalar/c] void?)
  (void (g:addcmul! t a b value)))

(define/contract-out (addcdiv! t a b [value 1]) ;; noqa
  (->* [tensor? tensor? tensor?] [scalar/c] void?)
  (void (g:addcdiv! t a b value)))

(define/contract-out (lerp! t end weight) (-> tensor? tensor? tensor? void?) ;; noqa
  (void (g:lerp-tensor! t end weight)))

(define/contract-out (reset-grads! ts) (-> (listof tensor?) void?) ;; noqa
  (check-ok (call-with-ledger
             (lambda ()
               (define rc (tr-tensors-reset-grad/raw ts (length ts)))
               (when (zero? rc)
                 (forget-gradient-adoptions! ts))
               rc))
            'zero-grads!))

(define (fetch-gradients ts)
  (define-values (qs gs)
    (for/lists (qs gs)
               ([t (in-list ts)]
                [h (in-list (check-outputs 'grad (tr-tensors-grad/raw ts)))]
                #:when h)
      (values t (tensor-impl h (last-known-shape t)))))
  (list qs gs))

(define (call-holding fetch release proc)
  (define held #f)
  (dynamic-wind
   void
   (lambda ()
     (parameterize-break #f
       (set! held (fetch)))
     (when held
       (proc held)))
   (lambda ()
     (when held
       (release held)))))

(define (call-with-gradients ts proc)
  (call-holding (lambda () (fetch-gradients ts))
                (match-lambda [(list _ gs) (tensors-free! gs)])
                (match-lambda [(list qs gs) (proc qs gs)])))

(define (call-with-gradient t proc)
  (call-holding (lambda () (maybe-grad t)) tensor-free! proc))

(begin-for-syntax
  (define-syntax-class gradient-binder
    (pattern (name:id source:expr)))
  (define-syntax-class gradients-binder
    (pattern ([params:id grads:id] source:expr))
    (pattern (grads:id source:expr)
             #:with (params) (generate-temporaries '(params)))))

(define-syntax-parse-rule (with-gradients b:gradients-binder body:expr ...+)
  (call-with-gradients b.source (lambda (b.params b.grads) body ...)))

(define-syntax-parse-rule (with-gradient b:gradient-binder body:expr ...+)
  (call-with-gradient b.source (lambda (b.name) body ...)))

(define/contract-out (zero-grad! t) (-> tensor? void?) ;; noqa
  (with-gradient (g t)
    (zero! g)))
