#lang racket/base

(require (only-in racket/contract/base -> ->* or/c)
         (only-in racket/dict in-dict)
         (only-in racket/function negate)
         (only-in racket/list first group-by splitf-at)
         (only-in racket/match match match* match-define struct*)
         (only-in racket/string string-join string-split)
         (only-in threading ~>)
         (only-in "../foreign.rkt" * / stack to-device with-no-grad)
         (only-in "../foreign/autograd-ops.rkt" with-gradients)
         (only-in "../generated.rkt" foreach-norm-scalar linalg-vector-norm)
         (only-in (submod "../nn/clip.rkt" private)
                  placement-device placement-dtype placement-of)
         (only-in (submod "../nn/grad-scaler.rkt" private) grad-scaler-pending-factor)
         (only-in "../nn/layer.rkt" named-parameters)
         (only-in "../nn/optim.rkt" has-hyperparameter? optimizer-root)
         (only-in "../nn/optim-hyperparameters.rkt" optimizer-param-groups param-group-ref)
         (only-in "../nn/param-group.rkt" param-group-params)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/optimizer-names.rkt"
                  named-optimizer-name named-optimizer-optimizer named-optimizers)
         (only-in "private/state.rkt" nth-window? row-due? run-grad-scaler)
         (only-in "run.rkt" run-optimizers run-trainer)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init log! run))

(define/contract-out (parameter-block name)
  (-> string? string?)
  (define-values (before from-index)
    (splitf-at (string-split name "." #:trim? #f) (negate numeric?)))
  (match* (before from-index)
    [(_ (cons index _)) (string-join (append before (list index)) ".")]
    [((or '() (list _)) '()) name]
    [((list parents ... _) '()) (string-join parents ".")]))

(define (numeric? part)
  (regexp-match? #px"^[0-9]+$" part))

(define-callback update-monitor (block-of every)
  #:contract
  (->* ()
       (#:block-of (-> string? (or/c #f string?))
        #:every-n-steps (or/c #f exact-positive-integer?))
       callback?)
  #:kind plain
  (define-init (#:block-of [block parameter-block] #:every-n-steps [steps #f])
    (set! block-of block)
    (set! every steps))
  (define-hook (on-before-optimizer-step opt)
    (when (if every (nth-window? run every) (row-due? run))
      (for ([(key norm) (in-hash (block-norms run opt block-of))])
        (log! key norm)))))

(struct leaf (block rate placement param))

(define (leaves-of r opt block-of)
  (define names
    (for/hasheq ([(name p) (in-dict (named-parameters (run-trainer r)))])
      (values p name)))
  (define prefix (block-prefix r opt))
  (define rated? (has-hyperparameter? opt 'lr))
  (for*/list ([(group i) (in-indexed (optimizer-param-groups opt))]
              [rate (in-value (and rated? (param-group-ref opt i 'lr)))]
              [p (in-list (param-group-params group))]
              [name (in-value (hash-ref names p #f))]
              [block (in-value (and name (block-of name)))]
              #:when block)
    (leaf (string-append prefix block) rate (placement-of p) p)))

(define (block-prefix r opt)
  (define root (optimizer-root opt))
  (define (ours? named) (eq? root (named-optimizer-optimizer named)))
  (define named
    (and (~> (run-optimizers r) length (> 1)) (findf ours? (named-optimizers r))))
  (if named (string-append (named-optimizer-name named) "/") ""))

(define (block-norms r opt block-of)
  (define leaves (leaves-of r opt block-of))
  (define scaler (run-grad-scaler r))
  (define factor (and scaler (grad-scaler-pending-factor scaler opt)))
  (define (descaled norm home)
    (if factor (/ norm (to-device factor home)) norm))
  (with-no-grad
    (define params (map leaf-param leaves))
    (with-gradients ([with-grads grads] params)
      (define sizes (norms-of params params))
      (define slopes (norms-of with-grads grads))
      (define (sloped? l) (hash-has-key? slopes (leaf-param l)))
      (for/fold ([row (hasheq)]) ([members (in-list (group-by leaf-block leaves))])
        (define block (~> members first leaf-block))
        (define home (~> members first leaf-placement placement-device))
        (define size (joined-norm members sizes home))
        (define moved (filter sloped? members))
        (define slope
          (and (pair? moved) (~> (joined-norm moved slopes home) (descaled home))))
        (define ratio
          (and (pair? moved)
               (leaf-rate (first moved))
               (~> (joined-norm moved slopes home #:rated? #t) (descaled home) (/ size))))
        (for/fold ([row row])
                  ([(prefix norm) (in-dict (list (cons "param-norm/" size)
                                                 (cons "grad-norm/" slope)
                                                 (cons "update-ratio/" ratio)))]
                   #:when norm)
          (hash-set row (row-key prefix block) norm))))))

(define (row-key prefix block)
  (string->symbol (string-append prefix block)))

(struct placed (placement param tensor))

(define (norms-of params tensors)
  (for*/hasheq ([bucket (in-list (group-by placed-placement
                                           (map placed (map placement-of params) params tensors)))]
                [(p norm) (in-parallel (map placed-param bucket) (bucket-norms bucket))])
    (values p norm)))

(define (bucket-norms bucket)
  (match-define (cons (struct* placed ([placement p])) _) bucket)
  (foreach-norm-scalar (map placed-tensor bucket)
                       2.0
                       (and (memq (placement-dtype p) '(float16 bfloat16)) 'float32)))

(define (joined-norm leaves norms home #:rated? [rated? #f])
  (define (cell l) (cons (leaf-placement l) (and rated? (leaf-rate l))))
  (norm-of-norms
   (for/list ([members (in-list (group-by cell leaves))])
     (match-define (cons placement rate) (cell (first members)))
     (define norm
       (norm-of-norms (for/list ([l (in-list members)]) (hash-ref norms (leaf-param l)))))
     (define weighed (if rate (* norm rate) norm))
     (if (equal? home (placement-device placement)) weighed (to-device weighed home)))))

(define (norm-of-norms norms)
  (match norms
    [(list one) one]
    [_ (~> norms stack (linalg-vector-norm 2.0 #f #f #f))]))
