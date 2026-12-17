#lang racket/base

(require (only-in racket/contract/base ->* >/c flat-named-contract or/c unconstrained-domain->)
         (only-in racket/match == match match-define struct*)
         (only-in threading ~>)
         (only-in "../foreign.rkt"
                  / backward! copy! cpu-device current-generator detach dtype make-generator
                  seed/c shape tensor? to-dtype zeros-like)
         (only-in "../nn/layer.rkt" parameters)
         (only-in "../nn/linear.rkt" Linear)
         (only-in "../nn/loss.rkt" cross-entropy)
         (only-in "../nn/metrics.rkt" accuracy)
         (only-in "../nn/optim.rkt" adam step! zero-grads!)
         (only-in "../nn/optim-state.rkt" load-optimizer-state! optimizer-state-dict)
         (only-in "../nn/private/tensor-checks.rkt" float-dtype? in-range?)
         (only-in "../nn/state-dict.rkt" load-tensors! [state-dict layer-state-dict])
         (only-in "private/state.rkt" run-skip-window?)
         (only-in "private/types.rkt" callback?)
         (only-in "run.rkt" run-accumulate-grad-batches run-stepped?)
         (only-in "trainer.rkt" define-callback define-hook define-init define-state-key log! run))

(define integer-dtypes '(int64 int32 int16 int8 uint8))

(define online-features/c
  (flat-named-contract 'online-features
                       (lambda (v)
                         (and (tensor? v)
                              (match (shape v)
                                [(list (? positive?) _) (float-dtype? (dtype v))]
                                [_ #f])))))

(define online-labels/c
  (flat-named-contract 'online-labels
                       (lambda (v)
                         (and (tensor? v)
                              (match (shape v)
                                [(list _) (and (memq (dtype v) integer-dtypes) #t)]
                                [_ #f])))))

(define features-procedure/c
  (unconstrained-domain-> online-features/c online-labels/c))

(define (extra-and-labels extra _images labels . _)
  (unless (tensor? extra)
    (raise-arguments-error 'ssl-online-evaluator
                           (string-append "the training step returned no features tensor;"
                                          " return (values loss features) or pass #:features")
                           "extra" extra))
  (values extra labels))

(struct online (z-dim classes features val-features lr name))

(define (key s what)
  (string->symbol (format "~a/~a" (online-name s) what)))

(define (checked s z y range?)
  (match-define (struct* online ([z-dim z-dim] [classes classes])) s)
  (match (list (shape z) (shape y))
    [(list (list n (== z-dim)) (list n)) (void)]
    [(list (and features (list _ (== z-dim))) labels)
     (raise-arguments-error 'ssl-online-evaluator "there is not one label per feature row"
                            "features shape" features
                            "labels shape" labels)]
    [(list features _)
     (raise-arguments-error 'ssl-online-evaluator "the features are not [N, z-dim]"
                            "z-dim" z-dim
                            "features shape" features)])
  (when (and range? (not (in-range? y classes)))
    (raise-arguments-error 'ssl-online-evaluator "a label is outside [0, classes)"
                           "classes" classes))
  (values (~> z detach (to-dtype 'float32)) (to-dtype y 'int64)))

(define (scored head x y)
  (define logits (head x))
  (values (accuracy logits y #:validate-args? #f) (cross-entropy logits y) (car (shape y))))

(define (host-copy t)
  (define fresh (zeros-like t #:device (cpu-device)))
  (copy! fresh (detach t))
  fresh)

(define (params-state head)
  (for/hash ([entry (in-list (layer-state-dict head))])
    (values (car entry) (host-copy (cdr entry)))))

(define-callback ssl-online-evaluator (head optimizer held settings unchecked pending?)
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
                #:features [features extra-and-labels]
                #:val-features [val-features #f]
                #:lr [lr 1e-4]
                #:seed [seed 0]
                #:name [name 'online])
    (set! head (parameterize ([current-generator (make-generator seed)])
                 (Linear z-dim classes)))
    (set! optimizer #f)
    (set! held #f)
    (set! settings (online z-dim classes features val-features lr name))
    (set! unchecked '(train validate))
    (set! pending? #f))
  (define-state-key (format "ssl-online-evaluator/~a" (online-name settings)))
  (define-hook (on-fit-start)
    (set! optimizer (adam (parameters head) #:lr (online-lr settings)))
    (when held
      (load-optimizer-state! optimizer head held)
      (set! held #f))
    (zero-grads! optimizer)
    (set! unchecked '(train validate))
    (set! pending? #f))
  (define-hook (on-train-epoch-start)
    (zero-grads! optimizer)
    (set! pending? #f))
  (define-hook (on-train-batch-end loss extra . batch)
    (when loss
      (define-values (z y) (apply (online-features settings) extra batch))
      (define-values (x labels) (checked settings z y (memq 'train unchecked)))
      (set! unchecked (remq 'train unchecked))
      (define-values (acc ce _n) (scored head x labels))
      (define a (run-accumulate-grad-batches run))
      (backward! (if (= a 1) ce (/ ce a)))
      (set! pending? #t)
      (log! (key settings "train-acc") acc)
      (log! (key settings "train-loss") ce))
    (define window-end? (run-stepped? run))
    (when (and window-end? pending? (not (run-skip-window? run)))
      (step! optimizer))
    (when window-end?
      (zero-grads! optimizer)
      (set! pending? #f)))
  (define-hook (on-validation-batch-end out . batch)
    (define val-features (online-val-features settings))
    (when val-features
      (define-values (z y) (apply val-features out batch))
      (define-values (x labels) (checked settings z y (memq 'validate unchecked)))
      (set! unchecked (remq 'validate unchecked))
      (define-values (acc ce n) (scored head x labels))
      (log! (key settings "val-acc") acc #:batch-size n)
      (log! (key settings "val-loss") ce #:batch-size n)))
  (define-hook (state-dict)
    (hash "state_dict" (params-state head)
          "optimizer_state" (if optimizer (optimizer-state-dict optimizer head) held)))
  (define-hook (load-state! state)
    (match-define (hash-table ("state_dict" params) ("optimizer_state" optimizer-state)) state)
    (load-tensors! head params)
    (set! optimizer #f)
    (set! held optimizer-state)))
