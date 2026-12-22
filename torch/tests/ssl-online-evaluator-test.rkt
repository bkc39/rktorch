#lang racket/base

(module+ test
  (require (only-in racket/list last remove-duplicates)
           (only-in racket/match match match-define)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt"
                    * + autocast-enabled? cpu-device cuda-available? cuda-device current-generator
                    default-device device device-type dtype eye generator-state index-select item make-generator
                    maybe-grad mps-available? mps-device native-memory-use numel
                    reclaim-native-memory! rng-state tensor tensor->list to to-dtype
                    use-deterministic-algorithms! with-default-device with-no-grad)
           (only-in "../nn.rkt"
                    Linear accuracy adamw child-ref cross-entropy mse-loss optimizer-state-dict
                    parameters sgd state-dict)
           "../train.rkt"
           (only-in (submod "../train/logging.rkt" private) host-reads)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/online-world.rkt"
                    classes event-log featured head-of labels-of loader logged points push!
                    recording replay seed! trajectory-spy val-pairs z-dim)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" bounded-test within))

  (define (streams [dev (cpu-device)])
    (list (host-bytes (rng-state))
          (and (~> dev device-type (eq? 'cpu) not) (host-bytes (rng-state #:device dev)))
          (and (current-generator) (host-bytes (generator-state (current-generator))))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (define (online-key? key)
    (string-prefix? (symbol->string key) "online/"))

  (define (without-online rows)
    (for/list ([row (in-list rows)])
      (match-define (cons step metrics) row)
      (cons step (for/hasheq ([(key v) (in-hash metrics)] #:unless (online-key? key))
                   (values key v)))))

  (define (fingerprint callbacks #:accumulate a #:precision precision #:val? val? #:device dev)
    (seed! 0)
    (define sink (box '()))
    (define calls (box 0))
    (define tr (featured #:sink sink #:calls calls))
    (define g (make-generator 11))
    (define gradients '())
    (define spy
      (lambda-callback #:state-key "spy"
                       #:on-before-optimizer-step
                       (lambda (_r _opt)
                         (set! gradients
                               (cons (comparable (map maybe-grad (parameters tr))) gradients)))))
    (define l (collecting-logger))
    (define r
      (fit tr (loader 20 #:generator g) #:val (and val? (loader 10 #:shuffle? #f))
           #:max-epochs 3 #:accumulate-grad-batches a #:precision precision #:device dev
           #:logger l #:log-every-n-steps 1 #:callbacks (append callbacks (list spy))))
    (define rows (collecting-steps l))
    (values rows
            (hasheq 'state (comparable (state-dict tr))
                    'optimizers (for/list ([opt (in-list (run-optimizers r))])
                                  (comparable (optimizer-state-dict opt tr)))
                    'losses (unbox sink)
                    'calls (unbox calls)
                    'gradients gradients
                    'streams (streams dev)
                    'loader-generator (host-bytes (generator-state g))
                    'rows (without-online rows))))

  (define (precisions dev)
    (append '(32-true bf16-mixed) (if (eq? (device-type dev) 'cuda) '(16-mixed) '())))

  (define (check-transparent dev)
    (for* ([a (in-list '(1 2))] [precision (in-list (precisions dev))] [val? (in-list '(#f #t))])
      (define what (format "accumulation ~a, ~a, val ~a" a precision val?))
      (define-values (_bare-rows bare)
        (fingerprint '() #:accumulate a #:precision precision #:val? val? #:device dev))
      (define-values (rows headed)
        (fingerprint (list (ssl-online-evaluator z-dim #:classes classes
                                                 #:val-features (and val? val-pairs)))
                     #:accumulate a #:precision precision #:val? val? #:device dev))
      (check-not-equal? (logged rows 'online/train-acc) '() what)
      (check-equal? (pair? (logged rows 'online/val-acc)) val? what)
      (for ([(key v) (in-hash bare)])
        (check-equal? (hash-ref headed key) v (format "O1 ~a: ~a" key what)))))

  (test-case "O1, O3: a fit with the online head is the fit without it"
    (within 240 (lambda () (check-transparent (cpu-device)))))

  (test-case "O2: building the head draws from no stream, and its seed decides it"
    (seed! 3)
    (parameterize ([current-generator (make-generator 13)])
      (define before (streams))
      (define cb (ssl-online-evaluator z-dim #:classes classes #:seed 5))
      (check-equal? (streams) before)
      (check-equal? (layer-bytes (head-of cb))
                    (layer-bytes (head-of (ssl-online-evaluator z-dim #:classes classes #:seed 5))))
      (check-not-equal? (layer-bytes (head-of cb))
                        (layer-bytes (head-of (ssl-online-evaluator z-dim #:classes classes
                                                                    #:seed 6))))
      (check-equal? (layer-bytes (head-of cb))
                    (layer-bytes (parameterize ([current-generator (make-generator 5)])
                                   (Linear z-dim classes))))))

  (define (traced-fit #:accumulate a #:precision [precision '32-true] #:device [dev (cpu-device)])
    (seed! 0)
    (define log (event-log))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2
                                     #:features (recording log)))
    (fit (featured) (loader 24) #:max-epochs 3 #:accumulate-grad-batches a #:precision precision
         #:device dev #:logger #f #:callbacks (list cb (trajectory-spy log cb)))
    (unbox log))

  (bounded-test "O4: after every window the head is a hand-written Linear, adam and cross-entropy"
    (for ([a (in-list '(1 2 4))])
      (define events (traced-fit #:accumulate a))
      (check-equal? (replay events #:lr 0.05 #:seed 2 #:accumulate a)
                    (* 3 (ceiling (/ 6 a))))))

  (define-trainer Frozen (net)
    (define-init () (set! net (Linear 4 z-dim)))
    (define-optimizers (sgd (parameters net) #:lr 0.0))
    (define-training-step (x y _i)
      (define z (net x))
      (values (mse-loss z (* 0 z)) z)))

  (define (flat-head cb)
    (map tensor->list (parameters (head-of cb))))

  (define (close? a b tol)
    (cond
      [(pair? a)
       (and (pair? b) (= (length a) (length b)) (andmap (lambda (x y) (close? x y tol)) a b))]
      [else (~> (- a b) abs (< tol))]))

  (define (frozen-run a batch-size)
    (seed! 0)
    (define tr (Frozen))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2))
    (define heads '())
    (define spy
      (lambda-callback #:on-train-batch-end
                       (lambda (r . _)
                         (when (run-stepped? r)
                           (set! heads (cons (flat-head cb) heads))))))
    (fit tr (loader 16 #:shuffle? #f #:batch-size batch-size) #:max-epochs 2
         #:accumulate-grad-batches a #:logger #f #:callbacks (list cb spy))
    (define loss
      (with-no-grad
        (~> (points 16 7) ((child-ref tr "net")) ((head-of cb))
            (cross-entropy (tensor (labels-of 16)))
            item)))
    (values (reverse heads) loss))

  (bounded-test "O5: with a frozen trainer, accumulating 2 batches of b is one batch of 2b"
    (define-values (accumulated accumulated-loss) (frozen-run 2 2))
    (define-values (whole whole-loss) (frozen-run 1 4))
    (check-equal? (length accumulated) (length whole))
    (for ([x (in-list accumulated)] [y (in-list whole)] [i (in-naturals)])
      (check-true (close? x y 1e-6) (format "the head after step ~a" i)))
    (check-= accumulated-loss whole-loss 1e-6))

  (bounded-test "O6: the head's parameters are its own, not the trainer's"
    (define cb (ssl-online-evaluator z-dim #:classes classes))
    (check-equal? (for/sum ([p (in-list (parameters (head-of cb)))]) (numel p))
                  (+ (* z-dim classes) classes))
    (check-equal? (length (parameters cb)) 2)
    (define tr (featured))
    (define before (map car (state-dict tr)))
    (fit tr (loader 8) #:max-epochs 1 #:logger #f #:callbacks (list cb))
    (check-equal? (map car (state-dict tr)) before)
    (for ([p (in-list (parameters (head-of cb)))])
      (check-false (memq p (parameters tr)))
      (check-false (memq p (map cdr (state-dict tr))))))

  (define (skipper log)
    (lambda-callback #:state-key "skipper"
                     #:on-train-batch-start
                     (lambda (r . _)
                       (match (list (run-epoch r) (run-batch-index r))
                         ['(1 0) (push! log '(skip)) (skip-step! r)]
                         ['(1 3) (skip-epoch! r)]
                         [_ (void)]))))

  (define (gappy epoch batch)
    (and (= epoch 0) (memv batch '(1 2 3)) #t))

  (bounded-test "O7: a #f loss, skip-step!, a featureless window and skip-epoch! step nothing"
    (seed! 0)
    (define log (event-log))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2
                                     #:features (recording log)))
    (fit (featured #:drop gappy) (loader 24) #:max-epochs 3 #:accumulate-grad-batches 2
         #:logger #f #:callbacks (list (skipper log) cb (trajectory-spy log cb)))
    (define events (unbox log))
    (define snapshots
      (for/list ([e (in-list (reverse events))] #:when (eq? (car e) 'step))
        (cdr e)))
    (check-equal? (length snapshots) 7 "3 windows, 1 before skip-epoch!, then 3")
    (match-define (list w0 w1 w2 w3 _ ...) snapshots)
    (check-equal? w1 w0 "the featureless window")
    (check-equal? w3 w2 "the skip-step! window")
    (check-equal? (replay events #:lr 0.05 #:seed 2 #:accumulate 2) 7))

  (bounded-test "O8: under bf16-mixed the head is float32 and runs outside autocast"
    (define seen '())
    (define log (event-log))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2
                                     #:features (lambda (extra x y i)
                                                  (set! seen (cons (list (autocast-enabled? 'cpu)
                                                                         (dtype extra))
                                                                   seen))
                                                  ((recording log) extra x y i))))
    (seed! 0)
    (fit (featured) (loader 24) #:max-epochs 1 #:precision 'bf16-mixed #:logger #f
         #:callbacks (list cb (trajectory-spy log cb)))
    (check-equal? (remove-duplicates seen) '((#f bfloat16)))
    (check-equal? (map dtype (parameters (head-of cb))) '(float32 float32))
    (check-equal? (replay (unbox log) #:lr 0.05 #:seed 2 #:accumulate 1) 6))

  (define (by-hand pairs head)
    (with-no-grad
      (for/fold ([acc #f] [loss #f] [w 0]
                 #:result (list (/ (item acc) w) (/ (item loss) w)))
                ([p (in-list (reverse pairs))])
        (match-define (cons out y) p)
        (define logits (head (to-dtype out 'float32)))
        (define n (numel y))
        (define a (* (accuracy logits y #:validate-args? #f) n))
        (define l (* (cross-entropy logits y) n))
        (values (if acc (+ acc a) a) (if loss (+ loss l) l) (+ w n)))))

  (bounded-test "O9: validation scores the head without stepping it, weighted by batch size"
    (define pairs '())
    (define expected '())
    (define before #f)
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05
                                     #:val-features (lambda (out x y i)
                                                      (set! pairs (cons (cons out y) pairs))
                                                      (val-pairs out x y i))))
    (define spy
      (lambda-callback #:state-key "val-spy"
                       #:on-validation-start (lambda (_r)
                                               (set! pairs '())
                                               (set! before (layer-bytes (head-of cb))))
                       #:on-validation-end
                       (lambda (r)
                         (check-equal? (layer-bytes (head-of cb)) before)
                         (unless (eq? (run-stage r) 'sanity-check)
                           (set! expected (cons (by-hand pairs (head-of cb)) expected))))))
    (define l (collecting-logger))
    (seed! 0)
    (fit (featured) (loader 24) #:val (loader 10 #:shuffle? #f) #:max-epochs 2 #:logger l
         #:callbacks (list cb spy))
    (define rows (collecting-steps l))
    (check-equal? (length expected) 2)
    (check-true (close? (logged rows 'online/val-acc) (map car (reverse expected)) 1e-6))
    (check-true (close? (logged rows 'online/val-loss) (map cadr (reverse expected)) 1e-6))
    (define plain (collecting-logger))
    (fit (featured) (loader 24) #:val (loader 10) #:max-epochs 1 #:logger plain
         #:callbacks (list (ssl-online-evaluator z-dim #:classes classes)))
    (check-equal? (logged (collecting-steps plain) 'online/val-acc) '())
    (check-equal? (logged (collecting-steps plain) 'online/val-loss) '()))

  (define-trainer Separable (net)
    (define-init () (set! net (Linear 4 1)))
    (define-optimizers (adamw (parameters net) #:lr 0.01))
    (define-training-step (x y _i)
      (values (mse-loss (net x) (* 0 (net x)))
              (* 3.0 (index-select (eye classes) 0 y)))))

  (bounded-test "O10: on separable features the head ends at accuracy 1"
    (define l (collecting-logger))
    (seed! 0)
    (fit (Separable) (loader 16) #:max-epochs 25 #:logger l #:log-every-n-steps 1
         #:callbacks (list (ssl-online-evaluator classes #:classes classes #:lr 0.1)))
    (define accuracies (logged (collecting-steps l) 'online/train-acc))
    (check-equal? (length accuracies) 100)
    (check-equal? (last accuracies) 1.0))

  (bounded-test "O11: the head adds no host read to a step"
    (define (reads callbacks)
      (seed! 0)
      (define before (host-reads))
      (fit (featured) (loader 24) #:max-epochs 2 #:logger (collecting-logger)
           #:log-every-n-steps 2 #:callbacks callbacks)
      (- (host-reads) before))
    (define bare (reads '()))
    (check-true (positive? bare))
    (check-equal? (reads (list (ssl-online-evaluator z-dim #:classes classes))) bare))

  (define (bytes-on kind)
    (reclaim-native-memory!)
    (for/sum ([entry (in-list (native-memory-use))]
              #:when (~> (car entry) device-type (eq? kind)))
      (cdr entry)))

  (define (check-steady dev)
    (define reads '())
    (define gauge
      (lambda-callback #:state-key "gauge"
                       #:on-train-epoch-end
                       (lambda (_r) (set! reads (cons (bytes-on (device-type dev)) reads)))))
    (seed! 0)
    (fit (featured) (loader 24) #:val (loader 8) #:max-epochs 3 #:device dev #:logger #f
         #:callbacks (list (ssl-online-evaluator z-dim #:classes classes #:val-features val-pairs)
                           gauge))
    (match-define (list third second _) reads)
    (check-equal? third second))

  (bounded-test "O12: native memory after the third epoch is that after the second"
    (check-steady (cpu-device)))

  (define-trainer Alternating (net)
    #:automatic-optimization? #f
    (define-init () (set! net (Linear 4 z-dim)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x _y _i)
      (define z (net x))
      (define loss (mse-loss z (* 0 z)))
      (manual-backward! run loss)
      (when (odd? (run-batch-index run))
        (match-define (list opt) (run-optimizers run))
        (manual-step! run opt)
        (manual-zero-grads! run opt))
      (values loss z)))

  (bounded-test "O16: under manual optimization the head steps where the trainer stepped"
    (seed! 0)
    (define log (event-log))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2
                                     #:features (recording log)))
    (define seen '())
    (define spy
      (lambda-callback #:on-train-batch-end
                       (lambda (r . _)
                         (set! seen (cons (cons (run-stepped? r) (layer-bytes (head-of cb)))
                                          seen)))))
    (fit (Alternating) (loader 24) #:max-epochs 2 #:logger #f
         #:callbacks (list cb (trajectory-spy log cb) spy))
    (define batches (reverse seen))
    (check-equal? (map car batches) (for/list ([i (in-range 12)]) (odd? i)))
    (for ([before (in-list batches)] [after (in-list (cdr batches))] [i (in-naturals 1)])
      (check-equal? (not (equal? (cdr before) (cdr after))) (car after)
                    (format "the head moved at batch ~a" i)))
    (check-equal? (replay (unbox log) #:lr 0.05 #:seed 2 #:accumulate 1) 6))

  (define-trainer Overflowing (net)
    (define-init () (set! net (Linear 4 z-dim)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x _y _i)
      (define z (net x))
      (define loss (mse-loss z (* 0 z)))
      (values (if (= (run-batch-index run) 2) (* loss +inf.0) loss) z)))

  (define (check-rejected-step dev)
    (seed! 0)
    (define log (event-log))
    (define tr (Overflowing))
    (define cb (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed 2
                                     #:features (recording log)))
    (define nets '())
    (define spy
      (lambda-callback #:on-train-batch-end
                       (lambda (_r . _)
                         (set! nets (cons (layer-bytes (child-ref tr "net")) nets)))))
    (fit tr (loader 24) #:max-epochs 1 #:precision '16-mixed #:device dev #:logger #f
         #:callbacks (list cb (trajectory-spy log cb) spy))
    (match-define (list _ ... third second _) nets)
    (check-equal? third second "the scaler rejected the third batch's step")
    (check-equal? (replay (unbox log) #:lr 0.05 #:seed 2 #:accumulate 1 #:device dev) 6))

  (define accelerators
    (append (if (cuda-available?) (list (cuda-device)) '())
            (if (mps-available?) (list (mps-device)) '())))

  (when (null? accelerators)
    (displayln
     (string-append "[ssl-online-evaluator-test] skipped on CPU: O1, O2, O4, O8, O12, O17 and O19"
                    " on an accelerator")))

  (for ([dev (in-list accelerators)])
    (test-case (format "O2: under a default device of ~a the head is drawn on the CPU" dev)
      (define (head) (head-of (ssl-online-evaluator z-dim #:classes classes #:seed 5)))
      (define-values (drawn after)
        (with-default-device dev
          (values (head) (default-device))))
      (check-equal? (map (lambda (p) (device-type (device p))) (parameters drawn)) '(cpu cpu))
      (check-equal? (layer-bytes drawn) (layer-bytes (head)))
      (check-equal? (device-type after) (device-type dev) "the caller's default device is restored"))
    (bounded-switches-test (format "O1: on ~a a fit with the online head is the fit without it" dev)
      #:seconds 540
      (when (eq? (device-type dev) 'cuda)
        (use-deterministic-algorithms! #t))
      (check-transparent dev))
    (bounded-test (format "O4, O8: on ~a the head follows the hand-written loop at each precision"
                          dev)
      (for ([precision (in-list (precisions dev))])
        (define events (traced-fit #:accumulate 2 #:precision precision #:device dev))
        (check-equal? (replay events #:lr 0.05 #:seed 2 #:accumulate 2 #:device dev) 9
                      (format "~a" precision))))
    (bounded-test (format "O12: on ~a native memory is steady from the third epoch" dev)
      (check-steady dev))
    (bounded-test (format "O19: a fit without #:device puts the head on the trainer's ~a" dev)
      (seed! 0)
      (define tr (featured))
      (to tr dev)
      (define cb (ssl-online-evaluator z-dim #:classes classes #:val-features val-pairs))
      (define l (collecting-logger))
      (fit tr (loader 24) #:val (loader 8) #:max-epochs 2 #:logger l #:log-every-n-steps 1
           #:callbacks (list cb))
      (check-equal? (map (lambda (p) (device-type (device p))) (parameters (head-of cb)))
                    (list (device-type dev) (device-type dev)))
      (check-equal? (length (logged (collecting-steps l) 'online/train-acc)) 12)
      (check-equal? (length (logged (collecting-steps l) 'online/val-acc)) 2))
    (if (eq? (device-type dev) 'cuda)
        (bounded-test (format "O17: on ~a the head steps where the scaler rejected the step" dev)
          (check-rejected-step dev))
        (printf "[ssl-online-evaluator-test] skipped on ~a: O17, whose gradient scaler is CUDA's\n"
                dev))))
