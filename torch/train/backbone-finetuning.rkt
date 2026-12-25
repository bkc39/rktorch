#lang racket/base

(require (only-in racket/contract/base -> ->* >=/c non-empty-listof or/c)
         (only-in racket/dict in-dict)
         (only-in racket/list append-map remove-duplicates)
         (only-in racket/match match)
         (only-in threading ~>)
         (only-in "../foreign.rkt" requires-grad!)
         (only-in "../nn/batch-norm.rkt" batch-norm1d? batch-norm2d?)
         (only-in "../nn/layer.rkt" child-ref children layer-mode layer? named-parameters parameters)
         (only-in "../nn/mode.rkt" eval! set-mode!)
         (only-in "../nn/optim.rkt" has-hyperparameter? optimizer-parameters param-group-count)
         (only-in "../nn/optim-hyperparameters.rkt"
                  add-param-group! learning-rate set-learning-rate!)
         (only-in "../nn/param-group.rkt" param-group)
         (only-in "private/state.rkt" run-entry with-unbroken-change)
         (only-in "run.rkt" run-epoch run-optimizers run-trainer)
         (only-in "trainer.rkt"
                  callback? define-callback define-hook define-init define-state-key run trainer?))

(struct settings (backbone at growth ratio initial align? train-bn? index))

(struct progress (layers modes unfrozen? rate group))

(define (batch-norm? l)
  (or (batch-norm1d? l) (batch-norm2d? l)))

(define (layers-under l)
  (cons l (append-map layers-under (children l))))

(define (batch-norms layers)
  (~> (append-map layers-under layers) (filter batch-norm? _) (remove-duplicates eq?)))

(define (parameters-of layers)
  (~> (append-map parameters layers) (remove-duplicates eq?)))

(define (norm-parameters layers)
  (~> layers batch-norms parameters-of))

(define (other-parameters layers)
  (remq* (norm-parameters layers) (parameters-of layers)))

(define (frozen-parameters config layers)
  ((if (settings-train-bn? config) other-parameters parameters-of) layers))

(define (joining-parameters config layers)
  ((if (settings-train-bn? config) parameters-of other-parameters) layers))

(define (held-parameters r)
  (append-map optimizer-parameters (run-optimizers r)))

(define (require-gradients! params on?)
  (for ([p (in-list params)])
    (requires-grad! p on?)))

(define (backbone-layers config tr)
  (match ((settings-backbone config) tr)
    [#f '()]
    [(? layer? l) (list l)]
    [layers layers]))

(define (evaluate-norms! p)
  (for ([(norm _mode) (in-dict (progress-modes p))])
    (eval! norm)))

(define (standing-by config tr)
  (define layers (backbone-layers config tr))
  (define norms (if (settings-train-bn? config) '() (batch-norms layers)))
  (progress layers (for/list ([l (in-list norms)]) (cons l (layer-mode l))) #f #f #f))

(define (freeze! config p r)
  (define layers (progress-layers p))
  (define trained (if (settings-train-bn? config) (norm-parameters layers) '()))
  (define frozen (frozen-parameters config layers))
  (with-unbroken-change backbone-freezing r
    (require-gradients! trained #t)
    (require-gradients! frozen #f)
    (evaluate-norms! p)))

(define (release! p)
  (for ([(norm mode) (in-dict (progress-modes p))])
    (set-mode! norm mode))
  (struct-copy progress p [layers '()] [modes '()]))

(define (chosen-optimizer config r)
  (list-ref (run-optimizers r) (settings-index config)))

(define (check-optimizer! config r)
  (define index (settings-index config))
  (define count (length (run-optimizers r)))
  (unless (< index count)
    (raise-arguments-error 'backbone-finetuning "the run has no optimizer with this index"
                           "optimizer" index
                           "optimizers" count))
  (define opt (chosen-optimizer config r))
  (unless (has-hyperparameter? opt 'lr)
    (raise-arguments-error 'backbone-finetuning "the optimizer takes no further parameter group"
                           "optimizer" opt)))

(define (name-in tr p)
  (for/first ([(name q) (in-dict (named-parameters tr))] #:when (eq? p q)) name))

(define (check-backbone! config layers r)
  (define tr (run-trainer r))
  (when (null? layers)
    (raise-arguments-error 'backbone-finetuning
                           "#:backbone gives no layer; the default is the child named backbone"
                           "trainer" tr))
  (define held (held-parameters r))
  (define frozen+held
    (findf (lambda (p) (memq p held)) (frozen-parameters config layers)))
  (when frozen+held
    (raise-arguments-error 'backbone-finetuning
                           (string-append "an optimizer already holds the frozen backbone;"
                                          " give it the parameters that require a gradient")
                           "parameter" (or (name-in tr frozen+held) frozen+held))))

(define (join! config p r rate)
  (define opt (chosen-optimizer config r))
  (define params (joining-parameters config (progress-layers p)))
  (require-gradients! params #t)
  (define joining (remq* (held-parameters r) params))
  (when (pair? joining)
    (add-param-group! opt (param-group joining #:lr rate)))
  (struct-copy progress p
               [unfrozen? #t]
               [rate rate]
               [group (and (pair? joining) (sub1 (param-group-count opt)))]))

(define (initial-rate config opt)
  (real->double-flonum (or (settings-initial config)
                           (* (settings-ratio config) (learning-rate opt)))))

(define (grown-rate config p opt epoch)
  (define grown (* ((settings-growth config) (add1 epoch)) (progress-rate p)))
  (real->double-flonum (if (settings-align? config)
                           (min grown (learning-rate opt))
                           grown)))

(define (grow! config p opt epoch)
  (define rate (grown-rate config p opt epoch))
  (when (progress-group p)
    (set-learning-rate! opt rate #:group (progress-group p)))
  (struct-copy progress p [rate rate]))

(define-callback backbone-finetuning (config state)
  #:contract
  (->* ()
       (#:backbone (-> trainer? (or/c #f layer? (non-empty-listof layer?)))
        #:unfreeze-backbone-at-epoch exact-nonnegative-integer?
        #:lambda-func (-> exact-nonnegative-integer? (>=/c 0))
        #:backbone-initial-ratio-lr (>=/c 0)
        #:backbone-initial-lr (or/c #f (>=/c 0))
        #:should-align? boolean?
        #:train-bn? boolean?
        #:optimizer exact-nonnegative-integer?)
       callback?)
  #:kind plain
  (define-init (#:backbone [backbone (lambda (tr) (child-ref tr "backbone"))]
                #:unfreeze-backbone-at-epoch [at 10]
                #:lambda-func [lambda-func (lambda (_epoch) 2.0)]
                #:backbone-initial-ratio-lr [ratio 0.1]
                #:backbone-initial-lr [initial #f]
                #:should-align? [align? #t]
                #:train-bn? [train-bn? #t]
                #:optimizer [index 0])
    (set! config (settings backbone at lambda-func ratio initial align? train-bn? index))
    (set! state (progress '() '() #f #f #f)))
  (define-state-key "BackboneFinetuning")
  (define-hook (setup stage)
    (when (eq? stage 'fit)
      (set! state (standing-by config (run-trainer run)))
      (freeze! config state run)))
  (define-hook (on-fit-start)
    (check-optimizer! config run)
    (check-backbone! config (progress-layers state) run)
    (when (progress-unfrozen? state)
      (set! state (join! config state run (progress-rate state)))))
  (define-hook (on-train-epoch-start)
    (define opt (chosen-optimizer config run))
    (define epoch (run-epoch run))
    (cond
      [(progress-unfrozen? state) (set! state (grow! config state opt epoch))]
      [(>= epoch (settings-at config))
       (set! state (join! config state run (initial-rate config opt)))]))
  (define-hook (on-train-batch-start . _batch) (evaluate-norms! state))
  (define-hook (on-train-end) (set! state (release! state)))
  (define-hook (on-fit-end) (set! state (release! state)))
  (define-hook (teardown stage)
    (when (eq? stage 'fit)
      (set! state (release! state))))
  (define-hook (state-dict)
    (hash "unfrozen" (progress-unfrozen? state)
          "previous_backbone_lr" (progress-rate state)))
  (define-hook (load-state! saved)
    (when (eq? (run-entry run) 'fit)
      (set! state
            (struct-copy progress state
                         [unfrozen? (hash-ref saved "unfrozen")]
                         [rate (hash-ref saved "previous_backbone_lr")])))))
