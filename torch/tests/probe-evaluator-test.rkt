#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list append-map make-list take)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/dataset.rkt" define-dataset)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    * + - / arange autocast-enabled? cpu-device cuda-available? cuda-device
                    current-generator device-type dtype generator-state index-select
                    lt make-generator manual-seed! maybe-grad mps-available? mps-device narrow
                    native-memory-use randn reclaim-native-memory! reshape rng-state select shape
                    tensor tensor->list tensor? to to-dtype use-deterministic-algorithms!
                    with-autocast)
           (only-in "../nn.rkt"
                    BatchNorm1d Dropout Flatten Linear Sequential adamw children cross-entropy
                    layer-mode optimizer-state-dict parameters state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords call-with-logged-warnings call-with-quiet-stderr
                    collecting-logger collecting-steps step-each! warnings-matching)
           (only-in "private/within.rkt" bounded-test within))

  (define classes 4)

  (define (labels-of n)
    (for/list ([i (in-range n)]) (modulo i classes)))

  (define (pictures n generator [labels (labels-of n)])
    (define centres (randn classes 1 2 2 #:generator (make-generator 5)))
    (+ (index-select centres 0 (tensor labels))
       (* 0.5 (randn n 1 2 2 #:generator generator))))

  (define (labelled n seed)
    (tensor-dataset (pictures n (make-generator seed)) (tensor (labels-of n))))

  (define images (labelled 48 6))

  (define-dataset rng-drawing (inner place)
    #:init (seed dev)
    (set! inner (to (pictures 48 (make-generator seed)) dev))
    (set! place dev)
    #:length 48
    #:ref (i)
    (values (+ (select inner 0 i) (* 0.1 (randn 1 2 2 #:device place)) (* 0.1 (random)))
            (tensor (modulo i classes))))

  (define-trainer Noisy (net head sink)
    (define-init (s)
      (set! net (Sequential (Flatten) (Linear 4 8) (BatchNorm1d 8) (Dropout #:p 0.5)))
      (set! head (Linear 8 classes))
      (set! sink s))
    (define-forward (x) (net x))
    (define-optimizers (adamw (parameters net) #:lr 0.1))
    (define-training-step (x y i)
      (define loss (~> (net x) head (cross-entropy y)))
      (set-box! sink (cons (list (host-bytes loss) (tensor->list i)) (unbox sink)))
      loss)
    (define-validation-step (x y _i) (log! 'val-loss (~> (net x) head (cross-entropy y))))
    (define-test-step (x y _i) (log! 'test-loss (~> (net x) head (cross-entropy y))))
    (define-predict-step (x _y _i) (net x)))

  (define (indexed-loader n #:generator [g #f] #:shuffle? [shuffle? #t])
    (dataloader (tensor-dataset (pictures n (make-generator 7)) (tensor (labels-of n)) (arange n))
                #:batch-size 4 #:shuffle? shuffle? #:generator g))

  (define tiny-protocol
    '((#:k . 5) (#:max-iter . 10) (#:pool . #f) (#:select-per-class . 4)
      (#:weight-decays . (1e-4 1e-2))))

  (define ((with-defaults defaults proc) kws vals . positional)
    (define given (map cons kws vals))
    (define defaulted (filter (lambda (d) (~> (car d) (assq given) not)) defaults))
    (apply apply-keywords proc (append given defaulted) positional))

  (define tiny-evaluator
    (make-keyword-procedure (with-defaults tiny-protocol probe-evaluator)))

  (define tiny-fit
    (make-keyword-procedure
     (lambda (kws vals [tr (Noisy (box '()))])
       ((with-defaults '((#:logger . #f)) fit) kws vals tr (indexed-loader 16)))))

  (define (direct-scores features #:split-seed [seed 0] #:k [k 5] #:temperature [t 0.07])
    (define-values (fit-set select-set) (probe-split features #:select-per-class 4 #:seed seed))
    (define p (linear-probe fit-set select-set #:weight-decays '(1e-4 1e-2) #:max-iter 10))
    (hasheq 'train-acc (probe-accuracy p fit-set)
            'val-acc (probe-accuracy p select-set)
            'knn-train-acc (knn-accuracy fit-set #:k k #:temperature t)
            'knn-val-acc (knn-accuracy fit-set select-set #:k k #:temperature t)
            'weight-decay (linear-probe-weight-decay p)))

  (define accuracy-names '(train-acc val-acc knn-train-acc knn-val-acc))

  (define (modes layer)
    (cons (layer-mode layer) (append-map modes (children layer))))

  (define (streams r)
    (list (host-bytes (rng-state))
          (host-bytes (rng-state #:device (run-device r)))
          (and (current-generator) (host-bytes (generator-state (current-generator))))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (define (seed! n)
    (manual-seed! n)
    (random-seed n))

  (define (fit-fingerprint callbacks #:val? val? #:stream stream #:device [dev (cpu-device)])
    (define g (and (eq? stream 'loader-generator) (make-generator 11)))
    (seed! 0)
    (define sink (box '()))
    (define tr (Noisy sink))
    (parameterize ([current-generator (and (eq? stream 'current-generator)
                                           (make-generator 13 #:device dev))])
      (define epoch-ends (box '()))
      (define watcher
        (lambda-callback
         #:on-train-epoch-end
         (lambda (r)
           (define gradients (map maybe-grad (parameters tr)))
           (check-equal? (andmap tensor? gradients) (not val?) "only validation clears the gradients")
           (set-box! epoch-ends
                     (cons (list (modes tr) (streams r) (comparable gradients))
                           (unbox epoch-ends))))))
      (define r
        (fit tr (indexed-loader 16 #:generator g) #:val (and val? (indexed-loader 8))
             #:max-epochs 3 #:logger #f #:device dev #:callbacks (append callbacks (list watcher))))
      (values
       (and (run-metric r 'probe/val-acc) #t)
       (hasheq 'state (comparable (state-dict tr))
               'optimizers (for/list ([opt (in-list (run-optimizers r))])
                             (comparable (optimizer-state-dict opt tr)))
               'steps (unbox sink)
               'epoch-ends (unbox epoch-ends)
               'modes (modes tr)
               'streams (streams r)
               'loader-generator (and g (host-bytes (generator-state g)))))))

  (define (check-transparent dev)
    (define datasets
      (hasheq 'plain (lambda () images) 'rng-drawing (lambda () (rng-drawing 6 dev))))
    (for* ([val? (in-list '(#f #t))]
           [stream (in-list '(global loader-generator current-generator))])
      (define-values (_probed? bare)
        (fit-fingerprint '() #:val? val? #:stream stream #:device dev))
      (for* ([n (in-list '(1 2))] [(name make-dataset) (in-hash datasets)])
        (define-values (probed? probed)
          (fit-fingerprint (list (tiny-evaluator (make-dataset) #:every-n-epochs n))
                           #:val? val? #:stream stream #:device dev))
        (check-true probed? "the callback probed")
        (for ([(key v) (in-hash bare)])
          (check-equal? (hash-ref probed key) v
                        (format "~a: n ~a, val ~a, ~a, ~a" key n val? stream name))))))

  (test-case "P1: a fit with the probe is the fit without it"
    (within 240 (lambda () (check-transparent (cpu-device)))))

  (define (check-logged r prefix want)
    (for ([(key v) (in-hash want)])
      (define name (format "~a~a" prefix key))
      (check-equal? (run-metric r (string->symbol name)) v name)))

  (define (check-floor r floor want)
    (check-logged r (format "probe/~a/" floor) (hash-remove want 'weight-decay))
    (check-false (run-metric r (string->symbol (format "probe/~a/weight-decay" floor)))))

  (bounded-test "P2: the logged values are the direct functions' on the trainer"
    (define seen '())
    (define spy
      (lambda-callback
       #:on-train-epoch-end
       (lambda (r)
         (define want (~> (run-trainer r) (probe-dataset images #:pool #f) direct-scores))
         (check-logged r "probe/" want)
         (set! seen (cons want seen)))))
    (seed! 0)
    (tiny-fit #:max-epochs 2 #:callbacks (list (tiny-evaluator images) spy))
    (match-define (list second first) seen)
    (check-not-equal? second first "the probed values move between the epochs"))

  (define-trainer Tokens (embed)
    (define-init () (set! embed (Linear 2 8)))
    (define-forward (x)
      (~> (reshape x -1 2 2) (* (car (shape x))) embed))
    (define-optimizers (adamw (parameters embed) #:lr 0.02))
    (define-training-step (x y _i) (~> (reshape x -1 2 2) embed (select 1 0) (cross-entropy y))))

  (bounded-test "P2: #:pool, #:batch-size, #:split-seed and #:temperature reach the probe functions"
    (define mostly-0 (for/list ([i (in-range 96)]) (if (< i 48) 0 (modulo i classes))))
    (define given (pictures 96 (make-generator 6) mostly-0))
    (define labels (tensor mostly-0))
    (define dataset (tensor-dataset given labels))
    (define (token-scores tr #:pool [pool 'cls] #:batch-size [batch-size 64]
                          #:split-seed [seed 3] #:temperature [t 10.0])
      (direct-scores (probe-dataset tr dataset #:pool pool #:batch-size batch-size)
                     #:split-seed seed #:k 79 #:temperature t))
    (seed! 0)
    (define tr (Tokens))
    (define untrained (token-scores tr))
    (define r
      (fit tr (indexed-loader 16) #:max-epochs 1 #:logger #f
           #:callbacks (list (probe-evaluator dataset #:batch-size 64 #:split-seed 3 #:k 79
                                              #:temperature 10.0 #:select-per-class 4
                                              #:weight-decays '(1e-4 1e-2) #:max-iter 10))))
    (define trained (token-scores tr))
    (check-logged r "probe/" trained)
    (check-floor r 'random-init untrained)
    (check-floor r 'pixels
                 (~> (reshape given 96 4)
                     (tensors->probe-dataset labels)
                     (direct-scores #:split-seed 3 #:k 79 #:temperature 10.0)))
    (for ([other (in-list (list (token-scores tr #:pool 'mean)
                                (token-scores tr #:batch-size 1024)
                                (token-scores tr #:split-seed 0)))])
      (check-not-equal? other trained "the setting moves the scores"))
    (define sharp (token-scores tr #:temperature 0.07))
    (for ([key (in-list '(knn-train-acc knn-val-acc))])
      (check-not-equal? (hash-ref sharp key) (hash-ref trained key)
                        (format "#:temperature moves ~a" key))))

  (bounded-test "P2: #:classes reaches probe-dataset"
    (for ([n (in-list (list (sub1 classes) (add1 classes)))]
          [message (in-list (list #rx"a label is outside \\[0, classes\\)"
                                  #rx"a class has fewer rows than select-per-class"))])
      (check-exn message
                 (lambda ()
                   (tiny-fit #:max-epochs 1
                             #:callbacks (list (tiny-evaluator images #:classes n)))))))

  (bounded-test "P3: the pixels floor is the flattened images, uint8 ones divided by 255"
    (define floating (pictures 48 (make-generator 6)))
    (define byte-pictures (to-dtype (* 20 (+ floating 6.0)) 'uint8))
    (define labels (tensor (labels-of 48)))
    (for ([(given want) (in-hash (hash floating floating
                                       byte-pictures (/ (to-dtype byte-pictures 'float32) 255)))])
      (define r
        (tiny-fit #:max-epochs 1
                  #:callbacks (list (tiny-evaluator (tensor-dataset given labels)
                                                    #:forward (lambda (tr _x) (tr floating))
                                                    #:floors '(pixels)))))
      (check-floor r 'pixels
                   (~> (reshape want 48 4) (tensors->probe-dataset labels) direct-scores))))

  (bounded-test "P3: random-init is the trainer as the fit found it"
    (seed! 0)
    (define tr (Noisy (box '())))
    (define before (direct-scores (probe-dataset tr images #:pool #f)))
    (define r (tiny-fit tr #:max-epochs 2 #:callbacks (list (tiny-evaluator images))))
    (check-floor r 'random-init before)
    (check-not-equal? (direct-scores (probe-dataset tr images #:pool #f)) before))

  (define (logged-keys rows)
    (for*/hash ([row (in-list rows)] [(key v) (in-hash (cdr row))]
                #:when (regexp-match? #rx"^probe/" (symbol->string key)))
      (values (symbol->string key) v)))

  (bounded-test "P4: a gap is the value minus its floor, per floor asked for"
    (for ([floors (in-list '((random-init pixels) (random-init) (pixels) ()))])
      (define l (collecting-logger))
      (seed! 0)
      (tiny-fit #:max-epochs 1 #:logger l
                #:callbacks (list (tiny-evaluator images #:floors floors)))
      (define logged (logged-keys (collecting-steps l)))
      (define gap-keys
        (for*/list ([floor (in-list floors)] [score (in-list '(val-acc knn-val-acc))])
          (define gap (format "probe/~a-over-~a" score floor))
          (check-equal? (hash-ref logged gap)
                        (- (hash-ref logged (format "probe/~a" score))
                           (hash-ref logged (format "probe/~a/~a" floor score))))
          gap))
      (define floor-keys
        (for*/list ([floor (in-list floors)] [score (in-list accuracy-names)])
          (format "probe/~a/~a" floor score)))
      (define probe-keys
        (for/list ([score (in-list (cons 'weight-decay accuracy-names))])
          (format "probe/~a" score)))
      (check-equal? (sort (hash-keys logged) string<?)
                    (sort (append gap-keys floor-keys probe-keys) string<?))))

  (define ((counting-forward count) tr x)
    (set-box! count (add1 (unbox count)))
    (tr x))

  (define (probed-epochs callbacks-of go)
    (define count (box 0))
    (define epochs '())
    (define evaluator-callbacks (callbacks-of (counting-forward count)))
    (define before
      (lambda-callback #:state-key "before" #:on-train-epoch-end (lambda (_r) (set-box! count 0))))
    (define after
      (lambda-callback #:state-key "after"
                       #:on-train-epoch-end
                       (lambda (r)
                         (when (positive? (unbox count))
                           (set! epochs (cons (run-epoch r) epochs))))))
    (go (append (list before) evaluator-callbacks (list after)))
    (reverse epochs))

  (define (stopping-in epoch)
    (lambda-callback #:state-key "stopper"
                     #:on-train-batch-end
                     (lambda (r . _)
                       (when (equal? (list (run-epoch r) (run-batch-index r)) (list epoch 1))
                         (request-stop! r)))))

  (define stopping-at-the-end-of-epoch-1
    (lambda-callback #:state-key "late stopper"
                     #:on-train-epoch-end
                     (lambda (r) (when (= (run-epoch r) 1) (request-stop! r)))))

  (define skipping-epoch-0
    (lambda-callback #:state-key "skipper"
                     #:on-train-batch-start
                     (lambda (r . _)
                       (when (equal? (list (run-epoch r) (run-batch-index r)) '(0 1))
                         (skip-epoch! r)))))

  (define-trainer TwoSteps (net)
    #:automatic-optimization? #f
    (define-init () (set! net (Sequential (Flatten) (Linear 4 classes))))
    (define-forward (x) (net x))
    (define-optimizers
      (values (adamw (parameters net) #:lr 0.02) (adamw (parameters net) #:lr 0.02)))
    (define-training-step (x y _i)
      (step-each! run (run-optimizers run) (lambda () (cross-entropy (net x) y)))
      #f))

  (struct cadence (what n epochs steps fit))

  (define cadences
    (list
     (cadence "5 epochs" 2 '(1 3 4) '(7 15 19)
              (lambda (l cbs) (tiny-fit #:max-epochs 5 #:logger l #:callbacks cbs)))
     (cadence "4 epochs" 2 '(1 3) '(7 15)
              (lambda (l cbs) (tiny-fit #:max-epochs 4 #:logger l #:callbacks cbs)))
     (cadence "5 epochs accumulating 3 of 4 batches" 2 '(1 3 4) '(3 7 9)
              (lambda (l cbs)
                (tiny-fit #:max-epochs 5 #:accumulate-grad-batches 3 #:logger l #:callbacks cbs)))
     (cadence "#:max-steps inside epoch 2" 5 '(2) '(9)
              (lambda (l cbs)
                (tiny-fit #:max-epochs 5 #:max-steps 10 #:logger l #:callbacks cbs)))
     (cadence "#:max-steps alone" 5 '(2) '(9)
              (lambda (l cbs) (tiny-fit #:max-steps 10 #:logger l #:callbacks cbs)))
     (cadence "a stop asked for in epoch 1" 5 '(1) '(5)
              (lambda (l cbs)
                (tiny-fit #:max-epochs 5 #:logger l #:callbacks (cons (stopping-in 1) cbs))))
     (cadence "an epoch skipped after one batch" 5 '(2) '(8)
              (lambda (l cbs)
                (tiny-fit #:max-epochs 3 #:logger l #:callbacks (cons skipping-epoch-0 cbs))))
     (cadence "accumulation scheduled from epoch 1" 5 '(2) '(5)
              (lambda (l cbs)
                (tiny-fit #:max-epochs 3 #:logger l
                          #:callbacks (cons (gradient-accumulation-scheduler (hash 1 4)) cbs))))
     (cadence "two manual steps a batch up to #:max-steps" 5 '(1) '(4)
              (lambda (l cbs) (tiny-fit (TwoSteps) #:max-steps 10 #:logger l #:callbacks cbs)))
     (cadence "a stop asked for after the callback, at the end of epoch 1" 5 '() '()
              (lambda (l cbs)
                (tiny-fit #:max-epochs 5 #:logger l
                          #:callbacks (append cbs (list stopping-at-the-end-of-epoch-1)))))
     (cadence "two manual steps a batch, past the estimated steps from epoch 1" 5 '(1 2 3) '(7 11 15)
              (lambda (l cbs) (tiny-fit (TwoSteps) #:max-epochs 4 #:logger l #:callbacks cbs)))
     (cadence "#:max-steps after a skipped epoch" 5 '(2 3) '(8 9)
              (lambda (l cbs)
                (tiny-fit #:max-steps 10 #:logger l #:callbacks (cons skipping-epoch-0 cbs))))
     (cadence "a fast dev run" 5 '(0) '()
              (lambda (l cbs)
                (tiny-fit #:max-epochs 5 #:fast-dev-run #t #:logger l #:callbacks cbs)))))

  (bounded-test "P5: probes run at every nth epoch and at the last, and only there"
    (for ([c (in-list cadences)])
      (match-define (cadence what n epochs steps run-fit) c)
      (define l (collecting-logger))
      (check-equal? (probed-epochs
                     (lambda (forward)
                       (list (tiny-evaluator images #:every-n-epochs n #:floors '()
                                             #:forward forward)))
                     (lambda (cbs) (run-fit l cbs)))
                    epochs what)
      (check-equal? (for/list ([row (in-list (collecting-steps l))]
                               #:when (hash-has-key? (cdr row) 'probe/val-acc))
                      (list (hash-ref (cdr row) 'epoch) (car row)))
                    (for/list ([e (in-list epochs)] [s (in-list steps)]) (list e s))
                    (format "~a: the rows" what))))

  (bounded-test "P6: no probe runs in test, predict or the sanity check"
    (define count (box 0))
    (define evaluator (tiny-evaluator images #:forward (counting-forward count)))
    (define tr (Noisy (box '())))
    (test tr (indexed-loader 8) #:logger #f #:callbacks (list evaluator))
    (predict tr (indexed-loader 8) #:callbacks (list evaluator))
    (check-equal? (unbox count) 0)
    (define at-sanity-end #f)
    (define r
      (tiny-fit tr #:val (indexed-loader 8) #:max-epochs 1 #:num-sanity-val-steps 2
                #:callbacks
                (list evaluator
                      (lambda-callback
                       #:on-sanity-check-end (lambda (_r) (set! at-sanity-end (unbox count)))))))
    (check-equal? at-sanity-end 0)
    (check-equal? (unbox count) 2 "the random-init floor and one probe"))

  (define (check-precision dev)
    (for ([(precision autocast) (in-dict `((32-true . #f) (bf16-mixed . bfloat16)
                                           ,@(if (eq? (device-type dev) 'cuda)
                                                 '((16-mixed . float16))
                                                 '())))])
      (define seen '())
      (define (watched tr x)
        (define out (tr x))
        (set! seen (cons (list (autocast-enabled? dev) (dtype out)) seen))
        out)
      (define checked 0)
      (define spy
        (lambda-callback
         #:on-train-epoch-end
         (lambda (r)
           (define tr (run-trainer r))
           (define features
             (probe-dataset tr images #:pool #f
                            #:forward
                            (lambda (x)
                              (if autocast
                                  (with-autocast #:device dev #:dtype autocast (tr x))
                                  (tr x)))))
           (check-eq? (dtype (probe-dataset-features features)) 'float32)
           (check-logged r "probe/" (direct-scores features))
           (set! checked (add1 checked)))))
      (tiny-fit (Headless) #:max-epochs 1 #:precision precision #:device dev
                #:callbacks (list (tiny-evaluator images #:forward watched) spy))
      (check-equal? checked 1)
      (check-equal? seen
                    (make-list 2 (list (and autocast #t) (or autocast 'float32)))
                    (format "~a" precision))))

  (define-trainer Headless (net)
    (define-init () (set! net (Sequential (Flatten) (Linear 4 classes))))
    (define-forward (x) (net x))
    (define-optimizers (adamw (parameters net) #:lr 0.02))
    (define-training-step (x y _i) (cross-entropy (net x) y)))

  (bounded-test "P7: the forward runs at the fit's precision and its features are float32"
    (check-precision (cpu-device)))

  (define informative '(0 32 8 40 16 24))

  (define quality-images
    (tensor-dataset (tensor (for/list ([i (in-range 48)])
                              (cons (exact->inexact i)
                                    (for/list ([c (in-range classes)])
                                      (if (= c (modulo i classes)) 1.0 0.0)))))
                    (tensor (labels-of 48))))

  (define ((graded-forward epoch) _tr x)
    (define known?
      (~> (narrow x 1 0 1) (lt (list-ref informative (unbox epoch))) (to-dtype 'float32)))
    (define noise (randn (car (shape x)) classes #:generator (make-generator 3)))
    (+ (* 9.0 known? (narrow x 1 1 classes)) (* (- 1.0 known?) noise)))

  (define (checkpointed #:every [n 2] #:val [val #f] #:fit-args [fit-args '()]
                        #:epochs [epochs 6] . saver-args)
    (with-temporary-directory (dir #:template "probe-saver-~a")
      (define epoch (box 0))
      (define l (collecting-logger))
      (define saver
        (keyword-apply model-checkpoint
                       (map car saver-args) (map cdr saver-args) '()
                       #:dirpath dir #:filename "{epoch}" #:auto-insert-metric-name? #f
                       #:monitor 'probe/val-acc #:mode 'max))
      (define clock
        (lambda-callback #:state-key "clock"
                         #:on-train-epoch-start (lambda (r) (set-box! epoch (run-epoch r)))))
      (define-values (_r warnings)
        (call-with-logged-warnings
         (lambda ()
           (call-with-quiet-stderr
            (lambda ()
              (keyword-apply tiny-fit (map car fit-args) (map cdr fit-args) '()
                             #:max-epochs epochs #:logger l #:val val
                             #:callbacks
                             (list clock
                                   (tiny-evaluator quality-images #:every-n-epochs n
                                                   #:forward (graded-forward epoch)
                                                   #:floors '())
                                   saver)))))))
      (define kept
        (for/hash ([(path score) (in-hash (model-checkpoint-best-k-models saver))])
          (match-define (list _ digits) (regexp-match #rx"([0-9]+)[.]ckpt$" path))
          (values (string->number digits) score)))
      (define probed
        (for/hash ([row (in-list (collecting-steps l))]
                   #:when (hash-has-key? (cdr row) 'probe/val-acc))
          (values (hash-ref (cdr row) 'epoch) (hash-ref (cdr row) 'probe/val-acc))))
      (values kept probed warnings)))

  (define (best-of probed k)
    (for/hash ([entry (in-list (~> (hash->list probed) (sort > #:key cdr) (take k)))])
      (values (car entry) (cdr entry))))

  (define (val-loader) (indexed-loader 8 #:shuffle? #f))

  (bounded-test "P8: a model-checkpoint at the probe's cadence keeps the best probed epochs"
    (for ([val (in-list (list #f (val-loader)))])
      (define-values (kept probed warnings)
        (checkpointed #:val val '(#:every-n-epochs . 2) '(#:save-top-k . 2)))
      (check-equal? (sort (hash-keys probed) <) '(1 3 5))
      (check-equal? (length (hash-values probed)) 3)
      (check-equal? kept (best-of probed 2))
      (check-equal? (sort (hash-keys kept) <) '(1 3))
      (check-equal? (warnings-matching #rx"probe/val-acc" warnings) '())))

  (bounded-test "P8: a last epoch off the paired cadence is probed and not saved"
    (define-values (kept probed _warnings)
      (checkpointed #:epochs 5 '(#:every-n-epochs . 2) '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys probed) <) '(1 3 4))
    (check-equal? (sort (hash-keys kept) <) '(1 3)))

  (bounded-test "P8: between probes an unpaired model-checkpoint reads the last value"
    (define-values (kept probed warnings) (checkpointed '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys kept) <) '(1 2 3 4 5))
    (for ([(epoch score) (in-hash kept)])
      (check-equal? score (hash-ref probed (if (odd? epoch) epoch (sub1 epoch)))
                    (format "epoch ~a" epoch)))
    (check-equal? (length (warnings-matching #rx"probe/val-acc" warnings)) 1))

  (bounded-test "P8: an unpaired model-checkpoint raises in a validating fit before any probe"
    (check-exn #rx"probe/val-acc"
               (lambda () (checkpointed #:val (val-loader) '(#:save-top-k . -1)))))

  (bounded-test "P8: #:save-on-train-epoch-end #t reads the epoch's own probe"
    (define-values (kept probed _warnings)
      (checkpointed #:every 1 #:val (val-loader) #:epochs 4
                    #:fit-args '((#:check-val-every-n-epoch . 2))
                    '(#:save-on-train-epoch-end . #t) '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys kept) <) '(0 1 2 3))
    (check-equal? kept probed))

  (bounded-test "P9: evaluators of two names log side by side, and one name twice is a clash"
    (define (named name) (tiny-evaluator images #:name name))
    (define r (tiny-fit #:max-epochs 1 #:callbacks (list (named 'teacher) (named 'student))))
    (for* ([name (in-list '(teacher student))]
           [key (in-list '(val-acc random-init/val-acc val-acc-over-pixels))])
      (check-pred real? (run-metric r (string->symbol (format "~a/~a" name key))))
      (check-false (run-metric r (string->symbol (format "probe/~a" key)))))
    (check-exn #rx"two stateful callbacks share the state key \"probe-evaluator/teacher\""
               (lambda ()
                 (tiny-fit #:max-epochs 1 #:callbacks (list (named 'teacher) (named 'teacher))))))

  (bounded-test "P10: a callback reused in a second fit measures that fit's floors"
    (define evaluator (tiny-evaluator images))
    (match-define (list first second)
      (for/list ([seed (in-range 2)])
        (seed! seed)
        (define tr (Noisy (box '())))
        (define before (direct-scores (probe-dataset tr images #:pool #f)))
        (define r (tiny-fit tr #:max-epochs 1 #:callbacks (list evaluator)))
        (check-floor r 'random-init before)
        before))
    (check-not-equal? first second))

  (define (bytes-on kind)
    (reclaim-native-memory!)
    (for/sum ([entry (in-list (native-memory-use))]
              #:when (~> (car entry) device-type (eq? kind)))
      (cdr entry)))

  (define (check-baseline dev)
    (define kind (device-type dev))
    (define reads '())
    (define (gauge where)
      (define (read! _r) (set! reads (cons (bytes-on kind) reads)))
      (lambda-callback #:state-key where #:on-train-start read! #:on-train-epoch-end read!))
    (define r
      (tiny-fit #:max-epochs 2 #:device dev
                #:callbacks (list (gauge "before") (tiny-evaluator images) (gauge "after"))))
    (check-pred real? (run-metric r 'probe/val-acc-over-pixels))
    (match-define (list end2 start2 end1 start1 floors-end floors-start) reads)
    (check-equal? floors-end floors-start "the floors")
    (check-equal? end1 start1 "epoch 0's probe")
    (check-equal? end2 start2 "epoch 1's probe"))

  (bounded-test "P11: native memory is back at its baseline after the floors and each probe"
    (check-baseline (cpu-device)))

  (bounded-test "P12: a probe that raises leaves the random streams as they were"
    (for ([floors (in-list '((random-init) ()))])
      (define before #f)
      (define note
        (lambda-callback #:on-train-start (lambda (r) (set! before (streams r)))
                         #:on-train-epoch-end (lambda (r) (set! before (streams r)))))
      (define failed #f)
      (define after
        (lambda-callback #:state-key "after"
                         #:on-exception (lambda (r _e) (set! failed (streams r)))))
      (define tr (Noisy (box '())))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (tiny-fit tr #:max-epochs 1
                             #:callbacks
                             (list note
                                   (tiny-evaluator images #:floors floors
                                                   #:forward (lambda (_tr _x)
                                                               (randn 3)
                                                               (random)
                                                               (error 'forward "planned failure")))
                                   after))))
      (check-equal? failed before)
      (check-equal? (modes tr) (modes (Noisy (box '()))))))

  (test-case "P13: a bad argument blames the caller"
    (for ([call (in-list (list (lambda () (probe-evaluator '(1 2)))
                               (lambda () (probe-evaluator images #:every-n-epochs 0))
                               (lambda () (probe-evaluator images #:k 0))
                               (lambda () (probe-evaluator images #:temperature 0))
                               (lambda () (probe-evaluator images #:weight-decays '()))
                               (lambda ()
                                 (probe-evaluator images #:floors '(random-init random-init)))
                               (lambda () (probe-evaluator images #:floors '(noise)))
                               (lambda () (probe-evaluator images #:forward (lambda (x) x)))))]
          [i (in-naturals)])
      (check-exn (blames-caller? "probe-evaluator-test") call (format "case ~a" i))))

  (define-trainer Forwardless (net)
    (define-init () (set! net (Linear 4 classes)))
    (define-optimizers (adamw (parameters net) #:lr 0.02))
    (define-training-step (x y _i) (~> (reshape x -1 4) net (cross-entropy y))))

  (bounded-test "P14: no #:forward and no define-forward raises at setup"
    (define evaluator (tiny-evaluator images))
    (tiny-fit #:max-epochs 1 #:callbacks (list evaluator))
    (define started? #f)
    (check-exn #rx"^probe-evaluator: the trainer has no define-forward"
               (lambda ()
                 (tiny-fit (Forwardless) #:max-epochs 1
                           #:callbacks
                           (list evaluator
                                 (lambda-callback
                                  #:on-fit-start (lambda (_r) (set! started? #t)))))))
    (check-false started?))

  (bounded-test "P14: with a floor, a split or #:k the images cannot satisfy raises before any step"
    (define too-many-neighbours #rx"^probe-evaluator: #:k is not below the fit split's rows")
    (for ([cb (in-list (list (tiny-evaluator images #:select-per-class 13)
                             (tiny-evaluator images #:select-per-class 12)
                             (tiny-evaluator images #:k 32)))]
          [message (in-list (list #rx"fewer rows than select-per-class"
                                  too-many-neighbours
                                  too-many-neighbours))])
      (define sink (box '()))
      (check-exn message
                 (lambda ()
                   (tiny-fit (Noisy sink) #:max-epochs 1 #:callbacks (list cb))))
      (check-equal? (unbox sink) '()))
    (check-not-exn
     (lambda () (tiny-fit #:max-epochs 1 #:callbacks (list (tiny-evaluator images #:k 31))))))

  (define accelerators
    (append (if (cuda-available?) (list (cuda-device)) '())
            (if (mps-available?) (list (mps-device)) '())))

  (when (null? accelerators)
    (displayln "[probe-evaluator-test] skipped on CPU: P1, P7 and P11 on an accelerator"))

  (for ([dev (in-list accelerators)])
    (bounded-switches-test (format "P1: on ~a a fit with the probe is the fit without it" dev)
      #:seconds 540
      (when (eq? (device-type dev) 'cuda)
        (use-deterministic-algorithms! #t))
      (check-transparent dev))
    (bounded-test (format "P7: on ~a the forward runs at the fit's precision" dev)
      (check-precision dev))
    (bounded-test (format "P11: on ~a native memory is back at its baseline" dev)
      (check-baseline dev))))
