#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" tensor-dataset)
           (only-in "../main.rkt"
                    * + - / cuda-available? cuda-device make-generator mps-available? mps-device
                    reshape select shape tensor to to-dtype)
           (only-in "../nn.rkt" Flatten Linear Sequential adamw cross-entropy parameters)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/probe-world.rkt"
                    check-logged classes direct-scores images indexed-loader labels-of Noisy
                    pictures seed! tiny-evaluator tiny-fit)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps step-each!)
           (only-in "private/within.rkt" bounded-test))

  (define accuracy-names '(train-acc val-acc knn-train-acc knn-val-acc))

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
          (check-= (hash-ref logged gap)
                   (- (hash-ref logged (format "probe/~a" score))
                      (hash-ref logged (format "probe/~a/~a" floor score)))
                   1e-6)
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

  (define-trainer Plateau (net)
    (define-init () (set! net (Sequential (Flatten) (Linear 4 classes))))
    (define-forward (x) (net x))
    (define-optimizers (adamw (parameters net) #:lr 0.02))
    (define-training-step (x y _i) (cross-entropy (net x) y))
    (define-validation-step (_x _y _i) (log! 'flat 1.0)))

  (define (stopping-early-fit l cbs stop)
    (tiny-fit (Plateau) #:val (indexed-loader 8) #:max-epochs 5 #:logger l
              #:callbacks (cons stop cbs)))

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
     (cadence "early-stopping at the end of epoch 1's validation" 5 '(1) '(7)
              (lambda (l cbs)
                (stopping-early-fit l cbs (early-stopping 'flat #:patience 1
                                                          #:check-on-train-epoch-end #f))))
     (cadence "early-stopping at the end of epoch 1" 5 '() '()
              (lambda (l cbs) (stopping-early-fit l cbs (early-stopping 'flat #:patience 1))))
     (cadence "two manual steps a batch up to #:max-epochs" 5 '(3) '(15)
              (lambda (l cbs) (tiny-fit (TwoSteps) #:max-epochs 4 #:logger l #:callbacks cbs)))
     (cadence "an epoch skipped, up to #:max-steps" 5 '(3) '(9)
              (lambda (l cbs)
                (tiny-fit #:max-steps 10 #:logger l #:callbacks (cons skipping-epoch-0 cbs))))
     (cadence "accumulation scheduled from epoch 1, up to #:max-steps" 5 '(3) '(6)
              (lambda (l cbs)
                (tiny-fit #:max-steps 7 #:logger l
                          #:callbacks (cons (gradient-accumulation-scheduler (hash 1 4)) cbs))))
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
    (displayln "[probe-evaluator-test] skipped on CPU: P15 on an accelerator"))

  (for ([dev (in-list accelerators)])
    (bounded-test (format "P15: a fit without #:device probes on the trainer's ~a" dev)
      (seed! 0)
      (define tr (Noisy (box '())))
      (to tr dev)
      (define r (tiny-fit tr #:max-epochs 1 #:callbacks (list (tiny-evaluator images))))
      (for ([name (in-list '(probe/val-acc probe/random-init/val-acc probe/pixels/val-acc))])
        (check-true (real? (run-metric r name)) (symbol->string name))))))
