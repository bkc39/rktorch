#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list append* append-map make-list remove-duplicates)
           (only-in racket/match match-define)
           (only-in racket/math sqr)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../foreign/raw/collector.rkt" collect-and-wait!)
           (only-in "../main.rkt" * + grad manual-seed! randn sum to)
           (only-in "../nn.rkt"
                    Linear Parameter Sequential adamw children learning-rate mse-loss
                    named-parameters param-group parameters rmsprop sgd)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-hook)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/flat.rkt" flat)
           (only-in "private/monitor-world.rkt" Handmade monitor-row norms)
           (only-in "private/op-calls.rkt" host-read-crossings-of op-calls-of)
           (only-in "private/plain-sgd.rkt" plain-sgd)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps step-each!)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "update-monitor-test"))

  (test-case "T4b-L1: a bad argument blames the caller"
    (for ([make (in-list (list (lambda () (update-monitor #:every-n-steps 0))
                               (lambda () (update-monitor #:every-n-steps 1.5))
                               (lambda () (update-monitor #:block-of "net"))
                               (lambda () (parameter-block 'net))))])
      (check-exn blames-this-test? make))
    (check-true (update-monitor? (update-monitor #:every-n-steps #f)))
    (check-false (update-monitor? 5)))

  (test-case "a parameter's block is its name through the first numeric part, or its parent's"
    (for ([(name block) (in-hash (hash "student.blocks.3.attn.qkv.weight" "student.blocks.3"
                                       "student.norm.weight" "student.norm"
                                       "net.0.1.weight" "net.0"
                                       "0.weight" "0"
                                       "layer1.weight" "layer1"
                                       "net.10" "net.10"
                                       "scale" "scale"
                                       "" ""))])
      (check-equal? (parameter-block name) block name)))

  (define (loader batches #:width [width 2])
    (dataloader (tensor-dataset (randn (* 2 batches) width) (randn (* 2 batches) 1))
                #:batch-size 2))

  (define-trainer Net (net optimizer step!)
    (define-init (n make #:in-step [in-step void])
      (set! net n)
      (set! optimizer make)
      (set! step! in-step))
    (define-optimizers (optimizer net))
    (define-training-step (x y)
      (step! run)
      (define loss (mse-loss (net x) y))
      (log! 'loss loss)
      loss)
    (define-validation-step (_x _y) (void)))

  (define ((plain #:lr [lr 0.1]) net) (sgd (parameters net) #:lr lr))

  (define (fit-rows trainer batches callbacks
                    #:epochs [epochs 1] #:every [every 1] #:accumulate [accumulate 1]
                    #:clip [clip #f] #:val [val #f] #:width [width 2])
    (define l (collecting-logger))
    (void (fit trainer (loader batches #:width width) #:max-epochs epochs #:logger l
               #:log-every-n-steps every #:accumulate-grad-batches accumulate
               #:gradient-clip-val clip #:val val #:num-sanity-val-steps 0
               #:callbacks callbacks))
    (collecting-steps l))

  (define (norm-rows rows)
    (for/list ([(step metrics) (in-dict rows)] #:when (hash-has-key? metrics 'loss))
      (cons step (norms metrics))))

  (define (weights-of net) (append-map flat (parameters net)))

  (define (norm xs) (sqrt (for/sum ([x (in-list xs)]) (sqr x))))

  (define (check-near actual expected tolerance what)
    (check-true (<= (abs (- actual expected)) (* tolerance (abs expected)))
                (format "~a: ~a against ~a" what actual expected)))

  (define (watcher seen look)
    (lambda-callback #:on-before-optimizer-step
                     (lambda (r opt) (set-box! seen (cons (look r opt) (unbox seen))))))

  (bounded-test "T4b-L4: the norms are of the step's own weights, gradients and rates"
    (for* ([accumulate (in-list '(1 2))] [clip (in-list '(#f 0.01))])
      (manual-seed! 1)
      (define net (Linear 2 1))
      (match-define (list weight bias) (parameters net))
      (define (two-rates _net)
        (sgd (list (param-group (list weight) #:lr 0.5) (param-group (list bias) #:lr 0.02))
             #:lr 0.1))
      (define seen (box '()))
      (define rows
        (fit-rows (Net net two-rates)
                  6
                  (list (param-group-scheduler 'lr (lambda (t) (/ 0.5 (add1 t))) #:groups '(0))
                        (update-monitor)
                        (watcher seen
                                 (lambda (_r opt)
                                   (for/list ([p (in-list (list weight bias))] [i (in-naturals)])
                                     (list (flat p) (flat (grad p))
                                           (learning-rate opt #:group i))))))
                  #:accumulate accumulate #:clip clip))
      (check-equal? (length rows) (/ 6 accumulate))
      (for ([row (in-list (norm-rows rows))] [parts (in-list (reverse (unbox seen)))])
        (match-define (list (list weights gradients rates) ...) parts)
        (define scaled
          (for*/list ([(g lr) (in-parallel gradients rates)] [x (in-list g)]) (* lr x)))
        (define metrics (cdr row))
        (define (check-key key expected)
          (check-near (hash-ref metrics key) expected 1e-6 (format "~a, clip ~a" key clip)))
        (define weight-norm (norm (append* weights)))
        (check-key 'param-norm/net weight-norm)
        (check-key 'grad-norm/net (norm (append* gradients)))
        (check-key 'update-ratio/net (/ (norm scaled) weight-norm)))))

  (bounded-test "T4b-L5: for plain SGD the ratio is the step's relative size"
    (manual-seed! 2)
    (define net (Linear 2 1))
    (define before (box '()))
    (define after (box '()))
    (define rows
      (fit-rows (Net net (plain))
                4
                (list (update-monitor)
                      (watcher before (lambda _ (weights-of net)))
                      (lambda-callback
                       #:on-train-batch-end
                       (lambda _ (set-box! after (cons (weights-of net) (unbox after))))))))
    (check-equal? (length rows) 4)
    (for ([row (in-list rows)]
          [old (in-list (reverse (unbox before)))]
          [new (in-list (reverse (unbox after)))])
      (check-near (hash-ref (cdr row) 'update-ratio/net)
                  (/ (norm (map - new old)) (norm old))
                  1e-5
                  "update-ratio")))

  (bounded-test "T4b-L6: the last window, and one just before validation, have their norms"
    (for ([accumulate (in-list '(1 2 3))])
      (define rows
        (norm-rows (fit-rows (Net (Linear 2 1) (plain)) 4 (list (update-monitor))
                             #:epochs 2 #:accumulate accumulate #:val (loader 1))))
      (check-equal? (map car rows)
                    (for/list ([step (in-range (* 2 (ceiling (/ 4 accumulate))))]) step))
      (for ([row (in-list rows)])
        (check-equal? (hash-count (cdr row)) 3 (format "~s" row)))))

  (define (deep-net layers)
    (apply Sequential (for/list ([_ (in-range layers)]) (Linear 2 2))))

  (define (first-norms trainer monitor)
    (match-define (list (cons _ metrics)) (fit-rows trainer 1 (list monitor)))
    (norms metrics))

  (define (blocks-of metrics prefix)
    (sort (for/list ([key (in-hash-keys (monitor-row metrics prefix))])
            (substring (symbol->string key) (string-length prefix)))
          string<?))

  (bounded-test "T4b-L7: the blocks partition the optimizer's parameters"
    (define net (Sequential (Linear 2 3) (Linear 3 3) (Linear 3 1)))
    (define tr (Net net (plain)))
    (define names (map car (named-parameters tr)))
    (define total (norm (weights-of net)))
    (define metrics (first-norms tr (update-monitor)))
    (for ([prefix (in-list '("param-norm/" "grad-norm/" "update-ratio/"))])
      (check-equal? (blocks-of metrics prefix) (remove-duplicates (map parameter-block names))))
    (check-near (~> metrics (monitor-row "param-norm/") hash-values norm) total 1e-6 "total"))

  (define-trainer Partly (used unused outside)
    (define-init ()
      (set! used (Linear 2 1))
      (set! unused (Linear 2 1))
      (set! outside (Linear 2 1)))
    (define-optimizers (sgd (append (parameters used) (parameters unused)) #:lr 0.1))
    (define-training-step (x y) (mse-loss (+ (used x) (outside x)) y)))

  (bounded-test "T4b-L7: a parameter outside the optimizer, or mapped to #f, is left out"
    (define (weights-only name)
      (and (regexp-match? #rx"weight$" name) name))
    (check-equal? (blocks-of (first-norms (Partly) (update-monitor #:block-of weights-only))
                             "param-norm/")
                  '("unused.weight" "used.weight")))

  (bounded-test "a parameter without a gradient counts in param-norm only"
    (define (partly-norms monitor)
      (manual-seed! 5)
      (first-norms (Partly) monitor))
    (define metrics (partly-norms (update-monitor)))
    (check-equal? (blocks-of metrics "param-norm/") '("unused" "used"))
    (check-equal? (blocks-of metrics "grad-norm/") '("used"))
    (check-equal? (blocks-of metrics "update-ratio/") '("used"))
    (define whole (partly-norms (update-monitor #:block-of (lambda (_) "all"))))
    (check-near (hash-ref whole 'param-norm/all)
                (~> metrics (monitor-row "param-norm/") hash-values norm)
                1e-6
                "param-norm")
    (check-equal? (hash-ref whole 'grad-norm/all) (hash-ref metrics 'grad-norm/used)))

  (define-trainer Mixed (single double half brain)
    (define-init ()
      (define (values-in dtype) (Parameter (randn 16 #:dtype dtype)))
      (set! single (values-in 'float32))
      (set! double (values-in 'float64))
      (set! half (values-in 'float16))
      (set! brain (values-in 'bfloat16)))
    (define-optimizers (sgd (list single double half brain) #:lr 0.5))
    (define-training-step (_x _y)
      (for/fold ([total 0.0]) ([p (in-list (list single double half brain))])
        (define wide (to p 'float32))
        (+ total (sum (* wide wide wide))))))

  (bounded-test "parameters of several dtypes have float32's norms, apart and in one block"
    (define (check-norms block-of blocks-from)
      (manual-seed! 6)
      (define tr (Mixed))
      (define seen (box '()))
      (define (values-of _r _opt)
        (for/list ([(name p) (in-dict (named-parameters tr))]) (list name (flat p) (flat (grad p)))))
      (match-define (list (cons _ metrics))
        (fit-rows tr 1 (list (watcher seen values-of) (update-monitor #:block-of block-of))))
      (match-define (list (list (list names weights gradients) ...)) (unbox seen))
      (for ([(block weights+gradients) (in-dict (blocks-from names weights gradients))])
        (match-define (list weight-norm gradient-norm) (map norm weights+gradients))
        (define (check-key prefix expected)
          (check-near (hash-ref metrics (string->symbol (string-append prefix block)))
                      expected 1e-6 (string-append prefix block)))
        (check-key "param-norm/" weight-norm)
        (check-key "grad-norm/" gradient-norm)
        (check-key "update-ratio/" (/ (* 0.5 gradient-norm) weight-norm))))
    (check-norms values (lambda (names weights gradients) (map list names weights gradients)))
    (check-norms (lambda (_) "all")
                 (lambda (_names weights gradients)
                   (list (list "all" (append* weights) (append* gradients))))))

  (define-trainer Several (net) #:automatic-optimization? #f
    (define-init (n) (set! net n))
    (define-optimizers
      (match-define (list a b c) (children net))
      (values (adamw (parameters a) #:lr 0.1)
              (adamw (parameters b) #:lr 0.1)
              (rmsprop (parameters c) #:lr 0.1)))
    (define-training-step (x y)
      (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
      #f))

  (bounded-test "an optimizer without a learning rate has norms and no ratio"
    (define metrics (first-norms (Handmade) (update-monitor)))
    (check-equal? (sort (hash-keys metrics) symbol<?) '(grad-norm/net param-norm/net)))

  (struct callable-sgd plain-sgd (run)
    #:property prop:procedure 0)

  (define-trainer HandmadePair (net) #:automatic-optimization? #f
    (define-init () (set! net (deep-net 2)))
    (define-optimizers
      (match-define (list a b) (children net))
      (values (callable-sgd (parameters a) 0.1 (lambda () #f)) (plain-sgd (parameters b) 0.1)))
    (define-training-step (x y)
      (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
      #f))

  (bounded-test "an optimizer of one's own is named by its struct type, applicable or not"
    (check-equal? (blocks-of (first-norms (HandmadePair) (update-monitor)) "param-norm/")
                  '("callable-sgd/net.0" "plain-sgd/net.1")))

  (bounded-test "T4b-L7: several optimizers prefix their blocks with their names"
    (define net (deep-net 3))
    (define tr (Several net))
    (define metrics (first-norms tr (update-monitor)))
    (check-equal? (blocks-of metrics "grad-norm/")
                  '("AdamW-1/net.1" "AdamW/net.0" "RMSprop/net.2")))

  (define (counting-crossings monitor counts count-of)
    (define hook (callback-hook monitor 'on-before-optimizer-step))
    (lambda-callback
     #:on-before-optimizer-step
     (lambda (r opt)
       (define crossings (count-of (lambda () (hook monitor r opt))))
       (set-box! counts (cons crossings (unbox counts))))))

  (define (crossings-per-window net monitor #:batches batches #:every every
                                #:count-of [count-of op-calls-of])
    (define counts (box '()))
    (void (fit-rows (Net net (plain #:lr 0.001))
                    batches
                    (list (counting-crossings monitor counts count-of))
                    #:every every))
    (reverse (unbox counts)))

  (bounded-test "T4b-L8: it computes for the rows published, or at every nth window"
    (define (computed monitor)
      (for/list ([crossings (in-list (crossings-per-window (Linear 2 1) monitor
                                                           #:batches 100 #:every 10))]
                 [step (in-naturals 1)]
                 #:unless (zero? crossings))
        step))
    (check-equal? (computed (update-monitor)) (for/list ([k (in-range 1 11)]) (* 10 k)))
    (check-equal? (length (computed (update-monitor #:every-n-steps 1))) 100)
    (check-equal? (computed (update-monitor #:every-n-steps 30)) '(30 60 90)))

  (bounded-test "T4b-L8: a parameter adds two shape reads and no other native call"
    (define (calls layers)
      (crossings-per-window (deep-net layers)
                            (update-monitor #:block-of (lambda (_) "all"))
                            #:batches 3 #:every 1))
    (define added-parameters (* 2 (- 8 2)))
    (check-equal? (cdr (map - (calls 8) (calls 2))) (make-list 2 (* 2 added-parameters))))

  (bounded-test "T4b-L8: it reads no tensor on the host"
    (for ([monitor (in-list (list (update-monitor) (update-monitor #:block-of (lambda (_) "all"))))])
      (check-equal? (crossings-per-window (deep-net 2) monitor #:batches 3 #:every 1
                                          #:count-of host-read-crossings-of)
                    '(0 0 0))))

  (define (live-bytes)
    (check-true (collect-and-wait!) "collection drained")
    (cond
      [(assoc (cpu-device) (native-memory-use)) => cdr]
      [else 0]))

  (bounded-test "T4b-L10: 200 steps hold the bytes 20 steps hold"
    (define readings '())
    (define reader
      (lambda-callback #:on-train-batch-end
                       (lambda (r . _)
                         (when (memv (run-batch-index r) '(20 199))
                           (set! readings (cons (live-bytes) readings))))))
    (void (fit-rows (Net (deep-net 3) (plain)) 200 (list (update-monitor) reader)))
    (match-define (list late early) readings)
    (check-equal? late early))

  (bounded-test "T4b-L17: the default and #:every-n-steps 1 publish the same rows"
    (for* ([every (in-list '(1 3))] [accumulate (in-list '(1 2))])
      (define (rows monitor)
        (manual-seed! 3)
        (fit-rows (Net (deep-net 2) (plain)) 9 (list monitor)
                  #:epochs 2 #:every every #:accumulate accumulate))
      (define published (rows (update-monitor)))
      (check-true (for/and ([row (in-list (norm-rows published))])
                    (= 6 (hash-count (cdr row)))))
      (check-equal? published
                    (rows (update-monitor #:every-n-steps 1))
                    (format "every ~a, accumulating ~a" every accumulate))))

  (bounded-test "#:every-n-steps 2 skips a window, and a window's norms stay until the next row"
    (define (rows-of net every callbacks)
      (norm-rows (fit-rows (Net net (plain)) 6
                           (cons (update-monitor #:every-n-steps 2) callbacks)
                           #:every every)))
    (check-equal? (map (lambda (row) (hash-count (cdr row))) (rows-of (Linear 2 1) 1 '()))
                  '(0 3 0 3 0 3))
    (define net (Linear 2 1))
    (define seen (box '()))
    (define (gradient-norm _r _opt)
      (~> net parameters (map grad _) (append-map flat _) norm))
    (match-define (list (cons 2 carried) (cons 5 own))
      (rows-of net 3 (list (watcher seen gradient-norm))))
    (match-define (list _ second _ _ _ sixth) (reverse (unbox seen)))
    (check-near (hash-ref carried 'grad-norm/net) second 1e-6 "carried")
    (check-near (hash-ref own 'grad-norm/net) sixth 1e-6 "own"))

  (define (stopping-rows #:in-step [in-step void] #:callbacks [callbacks '()])
    (norm-rows (fit-rows (Net (Linear 2 1) (plain) #:in-step in-step) 6
                         (cons (update-monitor) callbacks)
                         #:every 50)))

  (define (stop-at-2 r . _)
    (when (= 2 (run-batch-index r))
      (request-stop! r)))

  (bounded-test "T4b-L18: a stop asked for in the step has norms, one in the batch's end has none"
    (match-define (list (cons asked-in-step metrics)) (stopping-rows #:in-step stop-at-2))
    (check-equal? asked-in-step 2)
    (check-equal? (hash-count metrics) 3)
    (define late
      (stopping-rows #:callbacks (list (lambda-callback #:on-train-batch-end stop-at-2))))
    (check-equal? late (list (cons 2 (hasheq)))))

  (bounded-test "a step dropped before the hook logs nothing, and one dropped inside it logs"
    (define (skip-at-1 r . _)
      (when (= 1 (run-batch-index r))
        (skip-step! r)))
    (define (norm-counts #:in-step [in-step void] #:callbacks [callbacks '()])
      (for/list ([row (in-list (norm-rows (fit-rows (Net (Linear 2 1) (plain) #:in-step in-step) 3
                                                    (cons (update-monitor) callbacks))))])
        (hash-count (cdr row))))
    (check-equal? (norm-counts #:in-step skip-at-1) '(3 0 3))
    (check-equal? (norm-counts #:callbacks
                               (list (lambda-callback #:on-before-optimizer-step skip-at-1)))
                  '(3 3 3))))
