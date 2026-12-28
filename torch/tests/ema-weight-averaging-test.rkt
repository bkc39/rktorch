#lang racket/base

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/list last)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    * + - arange copy! narrow ones reshape sin tensor tensor->list with-no-grad)
           (only-in "../nn.rkt"
                    BatchNorm1d Linear Parameter Sequential mse-loss named-buffers parameters
                    sgd state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-state-key)
           (only-in "private/averaging-world.rkt"
                    Averaged batches-per-epoch fitted noting-weights outcome saving seeded
                    train val weights-of)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords callback-state collecting-logger collecting-metrics step-each!))

  (define (plain #:epochs [epochs 3] #:accumulate [a 1] #:interval [interval #f]
                 #:callbacks [callbacks '()] #:logger [logger #f])
    (fitted (seeded Averaged) callbacks #:epochs epochs #:accumulate a #:interval interval
            #:logger logger))

  (define (follower d)
    (define expected #f)
    (values
     (lambda-callback
      #:on-train-batch-end
      (lambda (r . _)
        (define w (map tensor->list (parameters (run-trainer r))))
        (set! expected
              (if expected
                  (map (lambda (es ws) (map (lambda (e w) (+ (* d e) (* (- 1 d) w))) es ws))
                       expected w)
                  w))))
     (lambda () expected)))

  (test-case "E1: in a real fit the final weights are the closed-form average"
    (for ([d (in-list '(0.5 0.9))])
      (define-values (follow expected) (follower d))
      (define tr (Averaged))
      (void (fit tr (train) #:val (val) #:max-epochs 3 #:logger #f
                 #:callbacks (list (ema-weight-averaging #:decay d) follow)))
      (check-within (map tensor->list (parameters tr)) (expected) 1e-6 (format "decay ~a" d))))

  (define (val-losses-of callbacks)
    (define seen '())
    (define r
      (plain #:callbacks (append callbacks
                                 (list (lambda-callback
                                        #:on-validation-end
                                        (lambda (r)
                                          (set! seen (cons (run-metric r 'val-loss) seen))))))))
    (values r (reverse seen)))

  (test-case "E2: validate on the trained trainer gives the fit's last val-loss"
    (define-values (r losses) (val-losses-of (list (ema-weight-averaging #:decay 0.5))))
    (define-values (_r plain-losses) (val-losses-of '()))
    (match-define (cons sanity averaged-losses) losses)
    (match-define (cons plain-sanity trained-losses) plain-losses)
    (check-equal? (~> r run-trainer (validate (val) #:logger #f) (run-metric 'val-loss))
                  (last losses))
    (check-equal? sanity plain-sanity "the sanity check precedes any update")
    (for ([averaged (in-list averaged-losses)] [trained (in-list trained-losses)])
      (check-not-equal? averaged trained)))

  (define (train-losses l)
    (for/list ([row (in-list (collecting-metrics l))] #:when (hash-has-key? row 'train-loss))
      (hash-ref row 'train-loss)))

  (test-case "E3: training is bit for bit the plain fit's, and the file keeps its weights"
    (for* ([a (in-list '(1 3))] [interval (in-list '(#f 2))])
      (define what (format "accumulating ~a, validating every ~a" a interval))
      (define plain-log (collecting-logger))
      (define averaged-log (collecting-logger))
      (define straight (plain #:accumulate a #:interval interval #:logger plain-log))
      (define averaged
        (plain #:accumulate a #:interval interval #:logger averaged-log
               #:callbacks (list (ema-weight-averaging #:decay 0.5))))
      (check-equal? (train-losses averaged-log) (train-losses plain-log) what)
      (define saved (outcome averaged))
      (check-equal? (hash-ref saved "current_model_state") (~> straight run-trainer weights-of) what)
      (check-equal? (hash-ref saved "state_dict") (~> averaged run-trainer weights-of) what)
      (check-equal? (hash-ref saved "optimizer_states")
                    (hash-ref (outcome straight) "optimizer_states")
                    what)
      (check-not-equal? (hash-ref saved "state_dict") (hash-ref saved "current_model_state") what)))

  (define (raise-planned) (error "planned"))
  (define (raise-no-exception) (raise 'planned))
  (define (break-planned) (break-thread (current-thread)) (sleep 0))

  (test-case "E4: a raise or a break inside validation puts the training weights back"
    (for ([fail! (in-list (list raise-planned break-planned))])
      (with-temporary-directory (dir #:template "averaged-~a")
        (define tr (Averaged #:fail-validation-at 1 #:fail! fail!))
        (define raw #f)
        (with-handlers ([void void])
          (fit tr (train) #:val (val) #:max-epochs 3 #:logger #f
               #:callbacks
               (list (ema-weight-averaging #:decay 0.5)
                     (noting-weights (lambda (w) (set! raw w)))
                     (on-exception-checkpoint #:dirpath dir))))
        (check-equal? (weights-of tr) raw)
        (define tree (read-checkpoint (build-path dir "on_exception.ckpt")))
        (check-equal? (comparable (hash-ref tree "current_model_state")) raw)
        (check-not-equal? (comparable (hash-ref tree "state_dict")) raw))))

  (test-case "E4: so does leaving validation by a raise of no exception or by a continuation"
    (define (leaving leave)
      (define raw #f)
      (define tr #f)
      (leave (lambda (fail!)
               (set! tr (Averaged #:fail-validation-at 1 #:fail! fail!))
               (fitted tr (list (ema-weight-averaging #:decay 0.5)
                                (noting-weights (lambda (w) (set! raw w)))))
               (fail-check "the fit went on")))
      (check-equal? (weights-of tr) raw))
    (leaving (lambda (run-fit) (with-handlers ([symbol? void]) (run-fit raise-no-exception))))
    (leaving (lambda (run-fit) (let/ec leave (run-fit (lambda () (leave #f)))))))

  (test-case "E4: a fit that fails after training ends with the training weights"
    (define raw #f)
    (define tr (Averaged))
    (check-exn #rx"planned"
               (lambda ()
                 (fitted tr (list (ema-weight-averaging #:decay 0.5)
                                  (noting-weights (lambda (w) (set! raw w)))
                                  (lambda-callback #:on-fit-end (lambda (_r) (raise-planned)))))))
    (check-equal? (weights-of tr) raw))

  (test-case "E5: validate of the best file gives best-model-score, weights-only or not"
    (for ([weights-only? (in-list '(#f #t))])
      (with-temporary-directory (dir #:template "averaged-~a")
        (define saver (model-checkpoint #:dirpath dir #:monitor 'val-loss
                                        #:save-weights-only? weights-only?))
        (void (plain #:callbacks (list (ema-weight-averaging #:decay 0.5) saver)))
        (define best (model-checkpoint-best-model-path saver))
        (define r (validate (Averaged) (val) #:logger #f #:ckpt-path best))
        (check-equal? (run-metric r 'val-loss) (model-checkpoint-best-model-score saver)
                      (format "weights only: ~a" weights-only?))
        (check-equal? (hash-has-key? (read-checkpoint best) "current_model_state")
                      (not weights-only?)))))

  (test-case "E7: starting past the fit's end is the plain fit"
    (define averaging (ema-weight-averaging #:update-starting-at-step 1000))
    (define-values (averaged losses) (val-losses-of (list averaging)))
    (define-values (straight plain-losses) (val-losses-of '()))
    (check-equal? losses plain-losses)
    (check-equal? (~> averaged run-trainer weights-of) (~> straight run-trainer weights-of))
    (check-equal? (ema-weight-averaging-n-averaged averaging) 0))

  (test-case "E8: a second fit with a callback is one with a new callback"
    (define (second-fit first-callback second-callback)
      (define tr (seeded Averaged))
      (void (fitted tr (list first-callback)))
      (define r (fitted tr (list second-callback) #:epochs 1))
      (check-equal? (ema-weight-averaging-n-averaged second-callback) batches-per-epoch)
      (outcome r))
    (define used (ema-weight-averaging #:decay 0.5))
    (check-equal? (second-fit used used)
                  (second-fit (ema-weight-averaging #:decay 0.5) (ema-weight-averaging #:decay 0.5))))

  (test-case "E8: a finished run still saves its own fit after the callback's next one"
    (define averaging (ema-weight-averaging #:decay 0.5))
    (define first-run (plain #:callbacks (list averaging)))
    (define before (outcome first-run))
    (void (fitted (Averaged) (list averaging) #:epochs 1 #:seed 5))
    (check-equal? (outcome first-run) before))

  (define-runtime-path fixture-path "lightning-weights.rktd")

  (define names
    '("net.0.weight" "net.0.bias" "net.0.running-mean" "net.0.running-var" "net.1.weight"
                     "net.1.bias"))

  (define (flat state)
    (for/list ([name (in-list names)]) (tensor->list (hash-ref state name))))

  (define (fixed-net)
    (define net (Sequential (BatchNorm1d 2) (Linear 2 1)))
    (match-define (list _ _ weight bias) (parameters net))
    (with-no-grad
      (copy! weight (tensor '((0.5 -0.25))))
      (copy! bias (tensor '(0.125))))
    net)

  (define-trainer Fixed (net skip)
    (define-init (at) (set! net (fixed-net)) (set! skip at))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (when (equal? skip (list (run-epoch run) (run-batch-index run)))
        (skip-step! run))
      (mse-loss (net x) y)))

  (define-trainer FixedManual (net)
    #:automatic-optimization? #f
    (define-init (_at) (set! net (fixed-net)))
    (define-optimizers (values (sgd (parameters net) #:lr 0.1) (sgd (parameters net) #:lr 0.05)))
    (define-training-step (x y)
      (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
      #f))

  (define (fixed-loader batches)
    (define counted (reshape (arange (* 4 batches)) (* 2 batches) 2))
    (define xs (~> (* counted counted) (+ 1.0) sin))
    (dataloader (tensor-dataset xs (- (narrow xs 1 0 1) (* 2.0 (narrow xs 1 1 1))))
                #:batch-size 2))

  (for ([(name case) (in-hash (hash-ref (file->value fixture-path) 'cases))])
    (test-case (format "E9: the updates of ~a are Lightning's" name)
      (define averaging
        (apply-keywords ema-weight-averaging
                        (for/list ([(k v) (in-hash (hash-ref case 'options))])
                          (cons (string->keyword (symbol->string k)) v))))
      (define rows '())
      (with-temporary-directory (dir #:template "averaged-~a")
        (define path (build-path dir "row.ckpt"))
        (define (note! r . _)
          (save-checkpoint! r path)
          (define tree (read-checkpoint path))
          (define n (ema-weight-averaging-n-averaged averaging))
          (set! rows
                (cons (list (run-global-step r) n (flat (hash-ref tree "current_model_state"))
                            (and (positive? n) (flat (hash-ref tree "state_dict"))))
                      rows)))
        (define tr ((if (hash-ref case 'manual) FixedManual Fixed) (hash-ref case 'skip-step)))
        (define r
          (fit tr (fixed-loader (hash-ref case 'batches)) #:max-epochs 2 #:logger #f
               #:accumulate-grad-batches (hash-ref case 'accumulate)
               #:callbacks (list averaging (lambda-callback #:on-train-batch-end note!))))
        (save-checkpoint! r path)
        (define saved (read-checkpoint path))
        (check-within (reverse rows) (hash-ref case 'rows) 1e-6)
        (check-within (flat (make-immutable-hash (state-dict tr))) (hash-ref case 'final) 1e-6)
        (check-equal? (callback-state-key averaging) (hash-ref case 'state-key))
        (check-equal? (callback-state averaging r) (hash-ref case 'state))
        (check-equal? (hash-keys (hash-ref saved "averaging_state")) (hash-ref case 'averaging-keys))
        (check-true (for/and ([key (in-list (hash-ref case 'model-keys))])
                      (hash-has-key? saved key))))))

  (define-trainer Tied (first second)
    (define-init (tie)
      (define-values (a b) (tie (ones 3)))
      (set! first a)
      (set! second b))
    (define-optimizers (~> (run-trainer run) parameters (sgd #:lr 0.1)))
    (define-training-step (_x y) (mse-loss (* first second) (+ y (arange 3))))
    (define-validation-step (_x _y) (void)))

  (define (one-parameter t)
    (define p (Parameter t))
    (values p p))
  (define (two-over-one-storage t) (values (Parameter t) (Parameter t)))

  (for ([tie (in-list (list one-parameter two-over-one-storage))])
    (test-case (format "E10: tied weights, by ~a, are averaged once and stay tied" (object-name tie))
      (define-values (follow expected) (follower 0.5))
      (define during '())
      (define tr (Tied tie))
      (define (weight) (~> (state-dict tr) make-immutable-hash (hash-ref "second") tensor->list))
      (define raw #f)
      (define rows (dataloader (tensor-dataset (ones 4 1) (ones 4 1)) #:batch-size 1))
      (define r
        (fit tr rows #:val rows #:max-epochs 2 #:logger #f
             #:callbacks
             (list (ema-weight-averaging #:decay 0.5) follow
                   (lambda-callback
                    #:on-train-batch-end (lambda (_r . _more) (set! raw (weight)))
                    #:on-validation-batch-end
                    (lambda (_r . _more) (set! during (cons (list (weight) (expected)) during)))
                    #:on-validation-end (lambda (_r) (check-equal? (weight) (or raw (weight))))))))
      (for ([seen (in-list during)])
        (match-define (list validated averages) seen)
        (when averages
          (check-within validated (last averages) 1e-6)))
      (check-within (map tensor->list (parameters tr)) (expected) 1e-6)
      (match-define (list (cons _ first) (cons _ second)) (state-dict tr))
      (check-equal? (tensor->list first) (tensor->list second))
      (check-equal? (eq? first second) (eq? tie one-parameter))
      (check-equal? (~> r outcome (hash-ref "current_model_state") (hash-ref "first") last)
                    (~> r outcome (hash-ref "current_model_state") (hash-ref "second") last))))

  (test-case "a stop asked for in validation: the training weights return, the fit ends on the average"
    (define average (ema-weight-averaging #:decay 0.5))
    (define raw #f)
    (define scored #f)
    (define after #f)
    (define stopping
      (lambda-callback #:on-validation-batch-end
                       (lambda (r . _)
                         (set! scored (~> r run-trainer weights-of))
                         (when (equal? (run-epoch r) 1)
                           (request-stop! r)))
                       #:on-train-epoch-end
                       (lambda (r) (set! after (~> r run-trainer weights-of)))))
    (define r
      (plain #:interval 2
             #:callbacks (list average (noting-weights (lambda (w) (set! raw w))) stopping)))
    (check-equal? (run-global-step r) (+ batches-per-epoch 2))
    (check-equal? after raw)
    (check-equal? (~> r run-trainer weights-of) scored)
    (check-not-equal? raw scored))

  (test-case "a nested fit with the same callback leaves the outer fit's count"
    (define average (ema-weight-averaging #:decay 0.5))
    (define counts '())
    (define (count! . _)
      (set! counts (cons (ema-weight-averaging-n-averaged average) counts)))
    (define (fit-nesting after-nested!)
      (define (nest _r)
        (void (fit (Averaged) (train) #:max-steps 1 #:logger #f #:callbacks (list average)))
        (after-nested!))
      (void (plain #:epochs 2
                   #:callbacks (list average (lambda-callback #:on-train-batch-end count!
                                                              #:on-train-epoch-end nest)))))
    (fit-nesting void)
    (check-equal? (reverse counts) (for/list ([i (in-range (* 2 batches-per-epoch))]) (add1 i)))
    (check-equal? (ema-weight-averaging-n-averaged average) (* 2 batches-per-epoch))
    (check-exn #rx"planned" (lambda () (fit-nesting raise-planned)))
    (check-equal? (ema-weight-averaging-n-averaged average) batches-per-epoch))

  (define (final decay #:callbacks [callbacks '()])
    (~> (plain #:callbacks (cons (ema-weight-averaging #:decay decay) callbacks))
        run-trainer weights-of))

  (test-case "E11: decay 0 gives the last weights, 1 the first update's, a constant curve its value"
    (check-equal? (final 0) (~> (plain) run-trainer weights-of))
    (define first-weights #f)
    (define once
      (noting-weights (lambda (w) (set! first-weights (or first-weights w)))))
    (define (without-counter weights) (hash-remove weights "net.1.num-batches-tracked"))
    (check-equal? (without-counter (final 1 #:callbacks (list once)))
                  (without-counter first-weights))
    (check-equal? (final (lambda (_step) 0.5)) (final 0.5)))

  (test-case "E11: a decay procedure receives each averaging update's zero-based step"
    (define steps '())
    (define (decay step) (set! steps (cons step steps)) 0.5)
    (void (plain #:epochs 1 #:callbacks (list (ema-weight-averaging #:decay decay
                                                                    #:update-every-n-steps 2))))
    (check-equal? (reverse steps) '(2 4)))

  (define (buffers-of r)
    (for/hash ([entry (in-list (named-buffers (run-trainer r)))])
      (values (car entry) (comparable (cdr entry)))))

  (test-case "E12: integer buffers are the model's; without #:use-buffers? all buffers are"
    (define trained (buffers-of (plain)))
    (define (averaged use-buffers?)
      (buffers-of (plain #:callbacks (list (ema-weight-averaging #:decay 0.5
                                                                 #:use-buffers? use-buffers?)))))
    (define counter "net.1.num-batches-tracked")
    (check-equal? (hash-ref (averaged #t) counter) (hash-ref trained counter))
    (check-not-equal? (averaged #t) trained)
    (check-equal? (averaged #f) trained))

  (define-trainer Noting (net note)
    (define-init (n) (set! net (Linear 1 1)) (set! note n))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (note 'step (~> run run-trainer weights-of)))
    (define-hook (on-validation-start) (note 'start (~> run run-trainer weights-of)))
    (define-hook (on-validation-epoch-end) (note 'epoch-end (~> run run-trainer weights-of)))
    (define-hook (on-validation-end) (note 'end (~> run run-trainer weights-of))))

  (test-case "E13: the trainer's hooks see the average from on-validation-start to on-validation-end"
    (define seen (make-hasheq))
    (define raw #f)
    (define data (dataloader (tensor-dataset (ones 3 1) (* 3.0 (ones 3 1))) #:batch-size 1))
    (define tr (Noting (lambda (at weights) (hash-set! seen at weights))))
    (void (fit tr data #:val data #:max-epochs 1 #:logger #f
               #:callbacks (list (ema-weight-averaging #:decay 0.5)
                                 (noting-weights (lambda (w) (set! raw w))))))
    (define average (hash-ref seen 'step))
    (check-equal? (hash-ref seen 'start) average)
    (check-equal? (hash-ref seen 'epoch-end) average)
    (check-equal? (hash-ref seen 'end) raw)
    (check-not-equal? raw average))

  (define-trainer Evaluated (net fail)
    (define-init ([f void]) (set! net (Linear 4 1)) (set! fail f))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (fail))
    (define-test-step (_x _y) (fail))
    (define-predict-step (_x _y) (fail)))

  (test-case "E14: a used callback leaves the weights alone in validate, test and predict"
    (define averaging (ema-weight-averaging #:decay 0.5))
    (void (fitted (Evaluated) (list averaging)))
    (define updates (ema-weight-averaging-n-averaged averaging))
    (define callbacks (list averaging))
    (define (quietly evaluate)
      (lambda (tr) (evaluate tr (val) #:logger #f #:callbacks callbacks)))
    (for ([enter (in-list (list (quietly validate)
                                (quietly test)
                                (lambda (tr) (predict tr (val) #:callbacks callbacks))))])
      (define finishing (Evaluated))
      (define weights (weights-of finishing))
      (void (enter finishing))
      (check-equal? (weights-of finishing) weights)
      (define raising (Evaluated raise-planned))
      (define raising-weights (weights-of raising))
      (check-exn #rx"planned" (lambda () (enter raising)))
      (check-equal? (weights-of raising) raising-weights))
    (check-equal? (ema-weight-averaging-n-averaged averaging) updates))

  (test-case "E14: a save in validate holds the model alone, from a trained callback too"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define averaging (ema-weight-averaging #:decay 0.5))
      (define tr (Averaged))
      (void (fitted tr (list averaging)))
      (define path (build-path dir "validate.ckpt"))
      (void (validate tr (val) #:logger #f
                      #:callbacks (list averaging (saving '#:on-validation-end path #:at 0))))
      (define tree (read-checkpoint path))
      (check-equal? (comparable (hash-ref tree "state_dict")) (weights-of tr))
      (check-false (hash-has-key? tree "current_model_state"))))

  (define (latest-step path)
    (~> path read-checkpoint (hash-ref "callbacks") (hash-ref "EMAWeightAveraging")
        (hash-ref "latest_update_step")))

  (test-case "E14: a resumed fit takes the step of the last update from the callback's state"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define after-four (build-path dir "after-four.ckpt"))
      (define resumed (build-path dir "resumed.ckpt"))
      (define (run-saving hook path #:batch [batch #f] #:ckpt-path [from #f])
        (void (fitted (seeded Averaged) #:epochs 1 #:ckpt-path from
                      (list (ema-weight-averaging #:decay 0.5 #:update-every-n-steps 2)
                            (saving hook path #:at 0 #:batch batch)))))
      (run-saving '#:on-train-batch-end after-four #:batch 3)
      (run-saving '#:on-train-start resumed #:ckpt-path after-four)
      (check-equal? (~> after-four read-checkpoint (hash-ref "global_step")) 4)
      (check-equal? (latest-step after-four) 3)
      (check-equal? (latest-step resumed) 3)))

  (test-case "E14: validate with a checkpoint leaves the callback's step as its fit left it"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define early (build-path dir "early.ckpt"))
      (define validated (build-path dir "validated.ckpt"))
      (define averaging (ema-weight-averaging #:decay 0.5))
      (void (plain #:callbacks (list averaging (saving '#:on-train-epoch-end early #:at 0))))
      (void (validate (Averaged) (val) #:logger #f #:ckpt-path early
                      #:callbacks (list averaging
                                        (saving '#:on-validation-end validated #:at 0))))
      (check-equal? (latest-step early) batches-per-epoch)
      (check-equal? (latest-step validated) (* 3 batches-per-epoch))))

  (test-case "E16: contract blame"
    (for ([build (in-list (list (lambda () (ema-weight-averaging #:decay 1.5))
                                (lambda () (ema-weight-averaging #:update-every-n-steps 0))
                                (lambda () (ema-weight-averaging #:update-starting-at-step -1))))])
      (check-exn (blames-caller? "ema-weight-averaging-test.rkt") build))
    (check-exn (lambda (e)
                 (define message (exn-message e))
                 (and ((blames-caller? "ema-weight-averaging-test.rkt") e)
                      (regexp-match? #rx"^ema-weight-averaging: .*expected: .real-in 0 1" message)
                      (regexp-match? #rx"the range of" message)))
               (lambda ()
                 (plain #:callbacks (list (ema-weight-averaging #:decay (lambda (_step) 2)))))))

  (test-case "a decay procedure that raises leaves the exception checkpoint its training weights"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define raw #f)
      (define (decay step)
        (when (= step 8)
          (error "planned"))
        0.5)
      (define average (ema-weight-averaging #:decay decay))
      (define tr (seeded Averaged))
      (check-exn #rx"planned"
                 (lambda ()
                   (fitted tr (list (noting-weights (lambda (w) (set! raw w))) average
                                    (on-exception-checkpoint #:dirpath dir)))))
      (define tree (read-checkpoint (build-path dir "on_exception.ckpt")))
      (check-equal? (weights-of tr) raw)
      (check-equal? (comparable (hash-ref tree "current_model_state")) raw)
      (check-equal? (hash-ref tree "averaging_state") (hash "n_averaged" 8))))

  (test-case "two averaging callbacks in one fit are refused"
    (check-exn #rx"two stateful callbacks share the state key \"EMAWeightAveraging\""
               (lambda ()
                 (plain #:callbacks (list (ema-weight-averaging) (ema-weight-averaging)))))))
