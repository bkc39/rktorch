#lang racket/base

(require (only-in racket/contract/base ->* >/c and/c or/c unconstrained-domain->)
         (only-in racket/match == match match* match-define struct*)
         (only-in threading ~>)
         (only-in "../foreign.rkt"
                  + / argmax backward! clamp cpu-device current-generator detach eq item
                  log-softmax make-generator ne seed/c shape sum tensor? to to-dtype
                  with-default-device)
         (only-in "../nn/copy.rkt" layer-copy)
         (only-in "../nn/layer.rkt" parameters)
         (only-in "../nn/linear.rkt" Linear)
         (only-in "../nn/loss.rkt" nll-loss)
         (only-in "../nn/optim.rkt" adam step! zero-grads!)
         (only-in "../nn/optim-state.rkt" load-optimizer-state! optimizer-state-dict)
         (only-in "../nn/private/tensor-checks.rkt"
                  float-dtype? in-range? integer-dtype? rows tensor-of?)
         (only-in "../nn/state-dict.rkt" load-tensors! [state-dict layer-state-dict])
         (only-in "../private/contract.rkt" defaulting/c)
         (only-in "private/copy.rkt" host-copy)
         (only-in "private/state.rkt" run-entry run-skip-window?)
         (only-in "private/types.rkt" callback? define-named-contract)
         (only-in "run.rkt" run-accumulate-grad-batches run-device run-stepped?)
         (only-in "trainer.rkt"
                  define-callback define-field* define-hook define-state-key log! run))

(define (float-matrix? v)
  (tensor-of? v '(2) float-dtype?))

(define (some-rows? t)
  (positive? (rows t)))

(define (integer-vector? v)
  (tensor-of? v '(1) integer-dtype?))

(define-named-contract online-features/c (and/c float-matrix? some-rows?))

(define-named-contract online-labels/c integer-vector?)

(define features-procedure/c
  (unconstrained-domain-> online-features/c online-labels/c))

(define (extra-and-labels extra _images labels . _)
  (unless (tensor? extra)
    (raise-arguments-error 'ssl-online-evaluator
                           (string-append "the training step returned no features tensor;"
                                          " return (values loss features) or pass #:features")
                           "extra" extra))
  (values extra labels))

(define ignore-index -100)

(struct online (z-dim classes features val-features))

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
  (when (and range? (not (in-range? y classes ignore-index)))
    (raise-arguments-error 'ssl-online-evaluator
                           "a label is outside [0, classes) and is not the ignore index"
                           "classes" classes
                           "ignore index" ignore-index))
  (values (~> z detach (to-dtype 'float32)) (to-dtype y 'int64)))

(struct tally (hits loss kept))

(define (count-of t)
  (~> t (to-dtype 'int64) sum))

(define (ratio count total)
  (/ (to-dtype count 'float32) (to-dtype total 'float32)))

(define (scored head x y)
  (define logits (head x))
  (tally (~> (argmax logits 1) (eq y) count-of)
         (~> (log-softmax logits 1) (nll-loss y #:reduction 'sum #:ignore-index ignore-index))
         (count-of (ne y ignore-index))))

(define (tally+ a b)
  (match* (a b)
    [(#f _) b]
    [((tally h l k) (tally h* l* k*)) (tally (+ h h*) (+ l l*) (+ k k*))]))

(define (params-state head)
  (for/hash ([entry (in-list (layer-state-dict head))])
    (match-define (cons name t) entry)
    (values name (host-copy t))))

(define (copy-holding head params)
  (define copy (layer-copy head))
  (load-tensors! copy params)
  copy)

(define-callback (ssl-online-evaluator z-dim
                                       #:classes classes
                                       #:features [features extra-and-labels]
                                       #:val-features [val-features #f]
                                       #:lr [lr 1e-4]
                                       #:seed [seed 0]
                                       #:name [name 'online])
  #:contract
  (defaulting/c
   (->* (exact-positive-integer? #:classes exact-positive-integer?)
        (#:features features-procedure/c
         #:val-features (or/c #f features-procedure/c)
         #:lr (>/c 0)
         #:seed seed/c
         #:name symbol?)
        callback?)
   '#:features extra-and-labels)
  #:kind plain
  (define settings (online z-dim classes features val-features))
  (define state-key (format "ssl-online-evaluator/~a" name))
  (define (metric what)
    (string->symbol (format "~a/~a" name what)))
  (define-field* [head (with-default-device (cpu-device)
                         (parameterize ([current-generator (make-generator seed)])
                           (Linear z-dim classes)))]
                 [file-heads (make-weak-hasheq)]
                 [optimizer #f]
                 [held #f]
                 [unchecked '(train validate)]
                 [scores #f])
  (define-state-key state-key)
  (define-hook (setup _stage)
    (to head (run-device run))
    (set! unchecked '(train validate)))
  (define-hook (on-load-checkpoint tree)
    (define saved (~> tree (hash-ref "callbacks") (hash-ref state-key #f)))
    (when (and saved (online-val-features settings) (eq? (run-entry run) 'validate))
      (hash-set! file-heads run (copy-holding head (hash-ref saved "state_dict")))))
  (define-hook (teardown _stage)
    (hash-remove! file-heads run))
  (define-hook (on-fit-start)
    (set! optimizer (adam (parameters head) #:lr lr))
    (when held
      (load-optimizer-state! optimizer head held)
      (set! held #f))
    (zero-grads! optimizer))
  (define-hook (on-train-epoch-start)
    (zero-grads! optimizer))
  (define-hook (on-train-batch-end loss extra . batch)
    (when loss
      (define-values (z y) (apply (online-features settings) extra batch))
      (define first? (memq 'train unchecked))
      (set! unchecked (remq 'train unchecked))
      (define-values (x labels) (checked settings z y first?))
      (match-define (tally hits ce kept) (scored head x labels))
      (define divisor (clamp kept #:min 1))
      (define mean-ce (ratio ce divisor))
      (backward! (/ mean-ce (run-accumulate-grad-batches run)))
      (log! (metric "train-acc") (ratio hits divisor))
      (log! (metric "train-loss") mean-ce))
    (when (run-stepped? run)
      (unless (run-skip-window? run)
        (step! optimizer))
      (zero-grads! optimizer)))
  (define-hook (on-validation-epoch-start)
    (set! scores #f))
  (define-hook (on-validation-batch-end out . batch)
    (define val-features (online-val-features settings))
    (when val-features
      (define-values (z y) (apply val-features out batch))
      (define first? (memq 'validate unchecked))
      (set! unchecked (remq 'validate unchecked))
      (define-values (x labels) (checked settings z y first?))
      (define scoring (or (hash-ref file-heads run #f) head))
      (match-define (tally hits ce kept) (scored scoring x labels))
      (set! scores (tally+ scores (tally hits (detach ce) kept)))))
  (define-hook (on-validation-epoch-end)
    (match scores
      [(tally hits ce kept)
       #:when (positive? (item kept))
       (log! (metric "val-acc") (ratio hits kept))
       (log! (metric "val-loss") (ratio ce kept))]
      [_ (void)])
    (set! scores #f))
  (define-hook (state-dict)
    (hash "state_dict" (params-state head)
          "optimizer_state" (if optimizer (optimizer-state-dict optimizer head) held)))
  (define-hook (load-state! state)
    (match-define (hash-table ("state_dict" params) ("optimizer_state" optimizer-state)) state)
    (load-tensors! head params)
    (set! optimizer #f)
    (set! held optimizer-state)))
