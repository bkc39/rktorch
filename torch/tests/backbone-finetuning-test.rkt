#lang racket/base

(module+ test
  (require (only-in racket/contract/combinator contract-first-order-passes?)
           (only-in racket/list first last remove-duplicates)
           (only-in racket/match match-define)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" * + detach requires-grad! reshape sum zeros)
           (only-in "../nn.rkt"
                    BatchNorm1d BatchNorm2d Conv2d Linear Parameter Sequential child-ref
                    children define-field define-layer eval! layer-mode mse-loss
                    named-buffers optimizer-param-groups param-group param-group-params
                    parameters set-mode! sgd train!)
           (only-in "../nn/layer.rkt" set-registry-mode!)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt"
                    batches-per-epoch fitted seeded train val weights-of)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" comparable layer-bytes)
           (only-in "private/finetuning-world.rkt"
                    batch-norm-names Finetuned group-names noting-groups only-optimizer outcome
                    rates trainable-names trainable-parameters values-under)
           (only-in "private/monitor-world.rkt" monitor-row single)
           (only-in "private/plain-sgd.rkt" plain-sgd)
           (only-in "private/race-harness.rkt" with-race-hook)
           (only-in "private/trainer-kit.rkt"
                    callback-state collecting-logger collecting-metrics failing-at step-each!))

  (define backbone-names
    '("backbone.0.weight" "backbone.0.bias" "backbone.3.weight" "backbone.3.bias"))
  (define head-names '("head.weight" "head.bias"))

  (define (finetuning at #:train-bn? [train-bn? #t])
    (backbone-finetuning #:unfreeze-backbone-at-epoch at #:train-bn? train-bn?))

  (define (at-batch-ends note!)
    (lambda-callback #:on-train-batch-end (lambda (r . _) (note! r))))

  (test-case "B1: the backbone stands still until its epoch and moves in every step after it"
    (define seen '())
    (define (note! r)
      (define tr (run-trainer r))
      (set! seen
            (cons (list (run-epoch r)
                        (values-under tr "backbone" #:except batch-norm-names)
                        (values-under tr "head"))
                  seen)))
    (define tr (seeded Finetuned))
    (define start
      (list 0 (values-under tr "backbone" #:except batch-norm-names) (values-under tr "head")))
    (void (fitted tr (list (finetuning 2) (at-batch-ends note!)) #:epochs 4))
    (define steps (cons start (reverse seen)))
    (check-equal? (length steps) (add1 (* 4 batches-per-epoch)))
    (for ([before (in-list steps)] [after (in-list (cdr steps))])
      (match-define (list _ backbone-before head-before) before)
      (match-define (list epoch backbone-after head-after) after)
      (for ([(name bytes) (in-hash backbone-before)])
        (check-equal? (equal? (hash-ref backbone-after name) bytes) (< epoch 2)
                      (format "~a in epoch ~a" name epoch)))
      (for ([(name bytes) (in-hash head-before)])
        (check-not-equal? (hash-ref head-after name) bytes name))))

  (define (set-modes! tr modes)
    (for ([l (in-list (children (child-ref tr "backbone")))] [mode (in-list modes)])
      (set-mode! l mode)))

  (define (modes-of tr)
    (map layer-mode (children (child-ref tr "backbone"))))

  (define (norm-values tr)
    (comparable (list (map detach (parameters (norm-of tr))) (map cdr (named-buffers tr)))))
  (define (norm-of tr) (layer-at tr "backbone.1"))

  (define (layer-at tr path)
    (for/fold ([l tr]) ([name (in-list (string-split path "."))])
      (child-ref l name)))

  (define (switching-to-train hook)
    (define (switch! r) (~> r run-trainer train! void))
    (case hook
      [(epoch-start) (lambda-callback #:on-train-epoch-start switch!)]
      [(epoch-end) (lambda-callback #:on-train-epoch-end switch!)]
      [(validation-end) (lambda-callback #:on-validation-end switch!)]))

  (test-case "B4: without #:train-bn? the batch norm outlasts train! in an epoch or validation hook"
    (for* ([at (in-list '(0 1 10))]
           [hook (in-list '(epoch-start epoch-end validation-end))]
           [caller-mode (in-list '(train eval))])
      (define what (format "at ~a, switching at ~a, ~a before" at hook caller-mode))
      (define tr (seeded Finetuned))
      (define modes (list 'train caller-mode 'train 'train))
      (set-modes! tr modes)
      (define before (norm-values tr))
      (define during '())
      (define (note! r) (set! during (cons (modes-of (run-trainer r)) during)))
      (void (fitted tr (list (finetuning at #:train-bn? #f) (switching-to-train hook)
                             (at-batch-ends note!))
                    #:interval 2))
      (check-equal? (norm-values tr) before what)
      (check-equal? (length (remove-duplicates during)) 1 what)
      (check-equal? (first during) '(train eval train train) what)
      (check-equal? (modes-of tr) modes what)))

  (define-trainer Nested (backbone head)
    (define-init ()
      (set! backbone (Sequential (Conv2d 1 2 1) (~> (BatchNorm2d 2) Sequential Sequential)))
      (set! head (Linear 8 1)))
    (define-optimizers (sgd (trainable-parameters run) #:lr 0.1))
    (define-training-step (x y)
      (~> x (reshape -1 1 2 2) backbone (reshape -1 8) head (mse-loss y)))
    (define-validation-step (_x _y) (void)))

  (test-case "B4: a BatchNorm2d in nested blocks stays in eval mode and never changes"
    (define tr (seeded Nested))
    (define norm (layer-at tr "backbone.1.0.0"))
    (define before (layer-bytes norm))
    (define during '())
    (define (note! _r) (set! during (cons (layer-mode norm) during)))
    (void (fitted tr (list (finetuning 1 #:train-bn? #f) (at-batch-ends note!))))
    (check-equal? (remove-duplicates during) '(eval))
    (check-equal? (layer-bytes norm) before)
    (check-equal? (layer-mode norm) 'train))

  (test-case "B4: with #:train-bn? the batch norm trains from the first epoch, in the caller's mode"
    (for ([mode (in-list '(train eval))])
      (define tr (seeded Finetuned))
      (set-modes! tr (list 'train mode 'train 'train))
      (define weight (values-under tr "backbone.1"))
      (void (fitted tr (list (finetuning 10)) #:epochs 1))
      (check-not-equal? (values-under tr "backbone.1") weight)
      (check-equal? (modes-of tr) (list 'train mode 'train 'train))))

  (define (refused rx #:trainer [tr (Finetuned)] . callbacks)
    (define training-started? #f)
    (define fit-started? #f)
    (define noting
      (lambda-callback #:on-fit-start (lambda (_r) (set! fit-started? #t))
                       #:on-train-start (lambda (_r) (set! training-started? #t))))
    (check-exn rx (lambda () (fitted tr (cons noting callbacks))))
    (check-true fit-started? "it is on-fit-start that raises")
    (check-false training-started?))

  (test-case "B5: an optimizer that holds the frozen backbone is refused before training"
    (define (all r) (~> r run-trainer parameters (sgd #:lr 0.1)))
    (define rx #rx"backbone-finetuning: .*already holds.*backbone[.]0[.]weight")
    (for ([at (in-list '(0 5))])
      (refused rx #:trainer (Finetuned #:optimizer-of all) (finetuning at)))
    (define (norm-too r)
      (~> (append (trainable-parameters r) (~> r run-trainer norm-of parameters))
          (sgd #:lr 0.1)))
    (refused #rx"backbone-finetuning: .*already holds.*backbone[.]1[.]weight"
             #:trainer (Finetuned #:optimizer-of norm-too) (finetuning 1 #:train-bn? #f)))

  (define-trainer Headed (head)
    (define-init () (set! head (Linear 4 1)))
    (define-optimizers (sgd (parameters head) #:lr 0.1))
    (define-training-step (x y) (mse-loss (head x) y))
    (define-validation-step (_x _y) (void)))

  (test-case "B5: a held backbone outside the trainer is refused too"
    (define outside (Linear 4 4))
    (define (with-outside r) (sgd (append (trainable-parameters r) (parameters outside)) #:lr 0.1))
    (refused #rx"backbone-finetuning: .*already holds"
             #:trainer (Finetuned #:optimizer-of with-outside)
             (backbone-finetuning #:backbone (lambda (_tr) outside))))

  (define-layer (Chained one two)
    (define-field one)
    (define-field two)
    (define-forward (x) (~> x one two)))

  (define ((optimizers-of . paths) tr)
    (apply values
           (for/list ([path (in-list paths)] [lr (in-list '(0.5 0.1))])
             (~> tr (layer-at path) parameters (sgd #:lr lr)))))

  (define-trainer TwoOptimizers (backbone head other make)
    #:automatic-optimization? #f
    (define-init (#:optimizers [make-optimizers (optimizers-of "other" "head")])
      (set! backbone (Chained (Linear 4 4) (BatchNorm1d 4)))
      (set! head (Linear 4 1))
      (set! other (Linear 4 1))
      (set! make make-optimizers))
    (define-optimizers (make (run-trainer run)))
    (define-training-step (x y)
      (step-each! run (run-optimizers run)
                  (lambda () (+ (mse-loss (~> x backbone head) y) (mse-loss (other x) y))))
      #f)
    (define-validation-step (_x _y) (void)))

  (test-case "B5: so is a frozen backbone in the optimizer #:optimizer does not index"
    (define rx #rx"backbone-finetuning: .*already holds.*backbone[.]one[.]weight")
    (refused rx #:trainer (TwoOptimizers #:optimizers (optimizers-of "head" "backbone"))
             (finetuning 1))
    (refused rx #:trainer (TwoOptimizers #:optimizers (optimizers-of "backbone" "head"))
             (backbone-finetuning #:unfreeze-backbone-at-epoch 1 #:optimizer 1)))

  (test-case "a batch norm that another optimizer trains stays there when the backbone joins"
    (define r
      (fitted (TwoOptimizers #:optimizers (optimizers-of "head" "backbone.two"))
              (list (finetuning 1))))
    (match-define (list head-optimizer norm-optimizer) (run-optimizers r))
    (check-equal? (group-names r head-optimizer)
                  '(("head.weight" "head.bias") ("backbone.one.weight" "backbone.one.bias")))
    (check-equal? (group-names r norm-optimizer) '(("backbone.two.weight" "backbone.two.bias"))))

  (test-case "B5: so is an optimizer of one's own, which takes no group"
    (define (own r) (~> r trainable-parameters (plain-sgd 0.1)))
    (refused #rx"backbone-finetuning: .*takes no further parameter group"
             #:trainer (Finetuned #:optimizer-of own) (finetuning 1)))

  (test-case "B5: so are no backbone and no such optimizer"
    (refused #rx"backbone-finetuning: .*no layer" #:trainer (Headed) (backbone-finetuning))
    (refused #rx"backbone-finetuning: .*no layer" (backbone-finetuning #:backbone (lambda (_tr) #f)))
    (refused #rx"backbone-finetuning: .*no optimizer.*optimizer: 1.*optimizers: 1"
             (backbone-finetuning #:optimizer 1)))

  (define-layer (Both one two)
    (define-field one)
    (define-field two)
    (define-forward (x) (* one (sum x))))

  (define-trainer Doubled (backbone head)
    (define-init ()
      (define-values (one two spare) (values (zeros 3) (zeros 3) (zeros 3)))
      (set! backbone (Both (Parameter one) (Parameter two)))
      (set! head (Both (Parameter (zeros 1)) (Parameter spare))))
    (define-forward (x) (+ (sum (backbone x)) (sum (head x))))
    (define-optimizers (sgd (trainable-parameters run) #:lr 0.1))
    (define-training-step (x _y) (sum (head x))))

  (test-case "B6: parameters are told apart by identity, not by value"
    (define tr (Doubled))
    (define r
      (fit tr (train) #:max-epochs 2 #:logger #f #:callbacks (list (finetuning 1))))
    (define groups (map param-group-params (optimizer-param-groups (only-optimizer r))))
    (define (same? xs ys) (and (= (length xs) (length ys)) (andmap eq? xs ys)))
    (check-equal? (length groups) 2)
    (check-true (same? (first groups) (~> tr (child-ref "head") parameters)))
    (check-true (same? (last groups) (~> tr (child-ref "backbone") parameters))))

  (define (freeze-some! tr)
    (for ([p (in-list (parameters tr))] [i (in-naturals)])
      (requires-grad! p (odd? i))))

  (test-case "B7: validate, test and predict leave every requires-grad? and mode alone"
    (for ([run-stage (in-list (list (lambda (tr cbs) (validate tr (val) #:logger #f #:callbacks cbs))
                                    (lambda (tr cbs) (test tr (val) #:logger #f #:callbacks cbs))
                                    (lambda (tr cbs) (predict tr (val) #:callbacks cbs))))])
      (define tr (Finetuned))
      (freeze-some! tr)
      (define trainable (trainable-names tr))
      (define during '())
      (define noting
        (lambda-callback #:setup (lambda (r _stage)
                                   (set! during (trainable-names (run-trainer r))))))
      (void (run-stage tr (list (finetuning 0 #:train-bn? #f) noting)))
      (check-equal? during trainable)
      (check-equal? (trainable-names tr) trainable)
      (check-equal? (modes-of tr) '(train train train train))))

  (test-case "B7: a fit that raises gives the caller's modes back too"
    (for ([epoch (in-list '(0 1 2))])
      (define tr (seeded Finetuned))
      (define modes '(train train eval train))
      (set-modes! tr modes)
      (check-exn #rx"planned failure"
                 (lambda ()
                   (fitted tr (list (finetuning 1 #:train-bn? #f) (failing-at epoch 1)))))
      (check-equal? (modes-of tr) modes)))

  (define (break-here!) (break-thread (current-thread)) (sleep 0))

  (define (breaking-in-eval norm)
    (chaperone-struct norm set-registry-mode!
                      (lambda (_norm mode)
                        (when (eq? mode 'eval)
                          (break-here!))
                        mode)))

  (test-case "B7: a break as setup puts a second batch norm in eval mode gives both modes back"
    (define (two-norms n)
      (Sequential (BatchNorm1d n) (breaking-in-eval (BatchNorm1d n))))
    (define tr (seeded (lambda () (Finetuned #:norm two-norms))))
    (check-exn exn:break? (lambda () (fitted tr (list (finetuning 1 #:train-bn? #f)))))
    (check-equal? (map layer-mode (~> tr (layer-at "backbone.1") children)) '(train train)))

  (test-case "B7: a break in the freeze leaves all of the backbone frozen or none, in the caller's modes"
    (define modes '(train eval train train))
    (for* ([train-bn? (in-list '(#t #f))] [occurrence (in-range 4)])
      (define what (format "#:train-bn? ~a, break ~a" train-bn? occurrence))
      (define tr (seeded Finetuned))
      (freeze-some! tr)
      (set-modes! tr modes)
      (define trainable (trainable-names tr))
      (define frozen
        (append (if train-bn? batch-norm-names '())
                (filter (lambda (name) (member name head-names)) trainable)))
      (define left occurrence)
      (define (break-in-freeze! name _run)
        (when (eq? name 'backbone-freezing)
          (when (zero? left)
            (break-here!))
          (set! left (sub1 left))))
      (check-exn exn:break?
                 (lambda ()
                   (with-race-hook break-in-freeze!
                     (fitted tr (list (finetuning 1 #:train-bn? train-bn?)))))
                 what)
      (check-equal? (trainable-names tr) (if (zero? occurrence) trainable frozen) what)
      (check-equal? (modes-of tr) modes what)))

  (test-case "B7: the caller's modes are back for on-fit-end, and the ones it sets stay"
    (define modes '(train train eval train))
    (define seen '())
    (define evaluating
      (lambda-callback #:on-fit-end (lambda (r)
                                      (define tr (run-trainer r))
                                      (set! seen (cons (modes-of tr) seen))
                                      (void (eval! tr)))))
    (define (check-modes order path)
      (define tr (seeded Finetuned))
      (set-modes! tr modes)
      (set! seen '())
      (define r
        (fitted tr (order (list (finetuning 1 #:train-bn? #f) evaluating)) #:ckpt-path path))
      (check-equal? seen (list modes))
      (check-equal? (modes-of tr) '(eval eval eval eval))
      r)
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define finished (build-path dir "finished.ckpt"))
      (void (check-modes reverse #f))
      (save-checkpoint! (check-modes values #f) finished)
      (void (check-modes values finished))))

  (test-case "after a fit requires-grad? is as the fit left it"
    (define everything '("backbone.0.weight" "backbone.0.bias" "backbone.1.weight" "backbone.1.bias"
                                             "backbone.3.weight" "backbone.3.bias" "head.weight"
                                             "head.bias"))
    (define frozen (append batch-norm-names head-names))
    (define (after at #:train-bn? [train-bn? #t] . callbacks)
      (define tr (seeded Finetuned))
      (freeze-some! (child-ref tr "backbone"))
      (with-handlers ([exn:fail? void])
        (fitted tr (cons (finetuning at #:train-bn? train-bn?) callbacks)))
      (trainable-names tr))
    (check-equal? (after 1) everything)
    (check-equal? (after 0) everything)
    (check-equal? (after 5) frozen)
    (check-equal? (after 5 #:train-bn? #f) head-names)
    (check-equal? (after 1 #:train-bn? #f) (append backbone-names head-names))
    (check-equal? (after 1 (failing-at 0 1)) frozen)
    (check-equal? (after 1 (failing-at 1 1)) everything))

  (test-case "a second fit with a callback is one with a new callback, even after a raise"
    (define (second-fit first-callback second-callback . failing)
      (define tr (seeded Finetuned))
      (with-handlers ([exn:fail? void])
        (fitted tr (cons first-callback failing)))
      (define rows '())
      (define (note! row _r) (set! rows (cons row rows)))
      (define r (fitted tr (list second-callback (noting-groups note!))))
      (list (outcome r) (reverse rows)))
    (for ([failing (in-list (list '() (list (failing-at 0 1)) (list (failing-at 1 1))))])
      (define used (finetuning 1))
      (define again (apply second-fit used used failing))
      (check-equal? again (apply second-fit (finetuning 1) (finetuning 1) failing))
      (match-define (list _ (list (list _ rates _) _ ...)) again)
      (check-equal? rates '(0.05))))

  (test-case "with two groups before it, the backbone's follows them and the first one's rate"
    (define (two-groups r)
      (define tr (run-trainer r))
      (sgd (list (param-group (~> tr (child-ref "head") parameters) #:lr 0.4)
                 (param-group (~> tr norm-of parameters) #:lr 0.3))
           #:lr 0.0))
    (define rows '())
    (define (note! row _r) (set! rows (cons row rows)))
    (void (fitted (Finetuned #:optimizer-of two-groups) (list (finetuning 1) (noting-groups note!))))
    (check-within (reverse rows)
                  (list (list 0 '(0.4 0.3) (list head-names batch-norm-names))
                        (list 1 '(0.4 0.3 0.04) (list head-names batch-norm-names backbone-names))
                        (list 2 '(0.4 0.3 0.08) (list head-names batch-norm-names backbone-names)))
                  1e-12))

  (test-case "#:optimizer picks the optimizer, #:backbone may give several layers, each once"
    (define (parts tr)
      (define backbone (child-ref tr "backbone"))
      (list (child-ref backbone "two") backbone (child-ref backbone "one")))
    (define r
      (fitted (TwoOptimizers)
              (list (backbone-finetuning #:backbone parts #:unfreeze-backbone-at-epoch 1
                                         #:optimizer 1))))
    (match-define (list first-optimizer second-optimizer) (run-optimizers r))
    (check-equal? (group-names r first-optimizer) '(("other.weight" "other.bias")))
    (check-equal? (group-names r second-optimizer)
                  '(("head.weight" "head.bias")
                    ("backbone.two.weight" "backbone.two.bias" "backbone.one.weight"
                                           "backbone.one.bias")))
    (check-within (rates second-optimizer) '(0.1 0.02) 1e-12))

  (test-case "hparam-monitor, update-monitor and clipping see the joined group from its epoch"
    (define l (collecting-logger))
    (define norms '())
    (define (all-trainable-sgd r) (sgd (trainable-parameters r) #:lr 0.1))
    (define moved
      (at-batch-ends
       (lambda (r) (set! norms (cons (values-under (run-trainer r) "backbone.3") norms)))))
    (void (fit (seeded (lambda () (Finetuned #:optimizer-of all-trainable-sgd))) (train) #:max-epochs 2
               #:logger l #:log-every-n-steps 1 #:gradient-clip-val 1e-30
               #:callbacks (list (finetuning 1) (hparam-monitor #:logging-interval 'epoch)
                                 (update-monitor #:block-of (lambda (name) name)) moved)))
    (define rows (collecting-metrics l))
    (check-equal? (filter (lambda (row) (not (hash-empty? row)))
                          (map (lambda (row) (monitor-row row "lr-")) rows))
                  (list (hasheq 'lr-SGD (single 0.1))
                        (hasheq 'lr-SGD/pg1 (single 0.1) 'lr-SGD/pg2 (single (* 0.1 0.1)))))
    (define watched
      (for/list ([row (in-list rows)]
                 #:when (hash-has-key? row 'grad-norm/head.weight))
        (hash-has-key? row 'grad-norm/backbone.3.weight)))
    (check-equal? watched
                  (append (for/list ([_ (in-range batches-per-epoch)]) #f)
                          (for/list ([_ (in-range batches-per-epoch)]) #t)))
    (check-equal? (first norms) (last norms) "clipped to nothing"))

  (test-case "with ema-weight-averaging, in either order, the fit trains as without and averages the backbone"
    (define plain (~> (seeded Finetuned) (fitted (list (finetuning 1))) run-trainer weights-of))
    (for ([order (in-list (list values reverse))])
      (define r
        (fitted (seeded Finetuned)
                (order (list (finetuning 1) (ema-weight-averaging #:decay 0.5)))))
      (define saved (outcome r))
      (check-equal? (hash-ref saved "current_model_state") plain)
      (define average (~> r run-trainer weights-of))
      (check-equal? (hash-ref saved "state_dict") average)
      (for ([name (in-list backbone-names)])
        (check-not-equal? (hash-ref average name) (hash-ref plain name)))))

  (test-case "the state is plain checkpoint values, with the rate a flonum"
    (define (state-after epochs cb)
      (callback-state cb (fitted (Finetuned) (list cb) #:epochs epochs)))
    (define exact
      (backbone-finetuning #:unfreeze-backbone-at-epoch 1 #:backbone-initial-lr 1/64
                           #:lambda-func (lambda (epoch) epoch) #:should-align? #f))
    (check-equal? (state-after 1 exact) (hash "unfrozen" #f "previous_backbone_lr" #f))
    (check-equal? (state-after 2 exact) (hash "unfrozen" #t "previous_backbone_lr" 0.015625))
    (define state (state-after 3 exact))
    (check-equal? state (hash "unfrozen" #t "previous_backbone_lr" 0.046875))
    (check-true (contract-first-order-passes? checkpoint-value/c state)))

  (test-case "the caller is blamed for a bad argument and a bad factor"
    (check-exn (blames-caller? "backbone-finetuning-test")
               (lambda () (backbone-finetuning #:backbone-initial-ratio-lr -1)))
    (check-exn (blames-caller? "backbone-finetuning-test")
               (lambda ()
                 (fitted (Finetuned) (list (backbone-finetuning #:unfreeze-backbone-at-epoch 0
                                                                #:lambda-func (lambda (_e) -1.0))))))
    (check-exn (blames-caller? "backbone-finetuning-test")
               (lambda ()
                 (fitted (Finetuned) (list (backbone-finetuning #:backbone (lambda (_tr) '())))))))

  (test-case "backbone-finetuning? recognizes the callback"
    (check-true (backbone-finetuning? (backbone-finetuning)))
    (check-false (backbone-finetuning? (model-summary)))))
