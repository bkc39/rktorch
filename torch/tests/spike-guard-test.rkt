#lang racket/base

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre expr str))
           (only-in racket/flonum flsingle)
           (only-in racket/list append-map make-list take)
           (only-in racket/match match match-define)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" * + item randn rng-state sum tensor tensor->list to-dtype)
           (only-in "../nn.rkt"
                    Dropout Linear Sequential adamw mse-loss optimizer-state-dict parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in (submod "../train/logging.rkt" private) host-reads)
           (only-in "private/blame.rkt" blames-caller? refused-by?)
           (only-in "private/checkpoint-kit.rkt" directory-names)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/op-calls.rkt" host-read-crossings-of)
           (only-in "private/spike-world.rkt"
                    fit-scripted good Scripted spike spike-entry step-parameters)
           (only-in "private/stopping-world.rkt" fixture)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords call-with-logged-warnings callback-state collecting-logger
                    collecting-steps step-each! toy-loader warnings-matching)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "spike-guard-test"))

  (define-syntax-parse-rule (check-blamed who:str call:expr)
    (let ([thunk (lambda () call)])
      (check-exn blames-this-test? thunk who)
      (check-exn (refused-by? "spike-guard-test" who) thunk who)))

  (test-case "T4a-L1: a bad argument blames the caller and names the constructor"
    (check-blamed "spike-guard" (spike-guard #:window 0))
    (check-blamed "spike-guard" (spike-guard #:warmup -1))
    (check-blamed "spike-guard" (spike-guard #:mode 'least))
    (check-blamed "spike-guard" (spike-guard #:atol -0.1))
    (check-blamed "spike-guard" (spike-guard #:rtol +nan.0))
    (check-blamed "spike-guard" (spike-guard #:check-finite? 'yes))
    (check-blamed "spike-guard" (spike-guard #:max-consecutive-skips 0))
    (check-blamed "spike-guard" (spike-guard #:dirpath 'here)))

  (test-case "T4a-L1: replay-spike and each reader given 5 blame the caller"
    (check-blamed "replay-spike" (replay-spike 5 "x"))
    (check-blamed "replay-spike" (replay-spike (Scripted '((1.0))) 5))
    (check-blamed "spike-guard-spikes" (spike-guard-spikes 5))
    (check-blamed "spike-guard-last-record" (spike-guard-last-record 5)))

  (define-trainer Manual (net trained)
    #:automatic-optimization? #f
    (define-init (b) (set! net (Linear 2 1)) (set! trained b))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (set-box! trained #t)
      (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
      #f))

  (bounded-test "T4a-L2: under manual optimization it raises before the first batch"
    (define trained (box #f))
    (check-exn #rx"^spike-guard: .*automatic optimization"
               (lambda ()
                 (fit (Manual trained) (toy-loader 4) #:max-epochs 1 #:logger #f
                      #:callbacks (list (spike-guard)))))
    (check-false (unbox trained)))

  (define (guard-of options . more)
    (apply-keywords spike-guard
                    (append (for/list ([(name v) (in-hash options)])
                              (cons (string->keyword (symbol->string name)) v))
                            more)))

  (define (spike-batches guard)
    (map cadr (spike-guard-spikes guard)))

  (bounded-test "T4a-L18: its first spike is the batch at which Lightning's SpikeDetection raises"
    (for ([row (in-list (hash-ref fixture 'spike))])
      (define guard (guard-of (hash-ref row 'options)))
      (define-values (_tr _r) (fit-scripted (list (hash-ref row 'losses)) (list guard)))
      (check-equal? (match (spike-batches guard)
                      ['() #f]
                      [(cons first _) first])
                    (hash-ref row 'spike)
                    (format "~s" row))))

  (define specials (list +nan.0 +inf.0 -inf.0))

  (define (pick choices) (list-ref choices (random (length choices))))

  (define (random-loss)
    (if (zero? (random 8)) (pick specials) (~> (random 40) (- 8) (/ 4.0))))

  (define (model-spikes losses mode window warmup atol rtol check-finite?)
    (define worse? (if (eq? mode 'min) > <))
    (define (spikes? x good-losses seen)
      (match good-losses
        [_ #:when (not (rational? x)) check-finite?]
        [(cons last-good _)
         #:when (>= seen warmup)
         (define recent (take good-losses (min window (length good-losses))))
         (define mean (/ (apply + recent) (length recent)))
         (define distance (abs (- x mean)))
         (and (worse? x last-good)
              (or (not atol) (>= distance atol))
              (or (not rtol) (>= distance (abs (* rtol mean)))))]
        [_ #f]))
    (for/fold ([good-losses '()] [spikes '()] #:result (reverse spikes))
              ([loss (in-list losses)] [i (in-naturals)])
      (define x (if (rational? loss) (inexact->exact loss) loss))
      (cond
        [(spikes? x good-losses i) (values good-losses (cons i spikes))]
        [(rational? x) (values (cons x good-losses) spikes)]
        [else (values good-losses spikes)])))

  (bounded-test "T4a-L19: every verdict follows the recurrence, over 200 random sequences"
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed 19)
      (for ([_ (in-range 200)])
        (define losses (for/list ([_ (in-range 12)]) (random-loss)))
        (define mode (pick '(min max)))
        (define window (pick '(1 2)))
        (define warmup (pick '(0 1 3)))
        (define atol (pick '(#f 0.0 0.5 2.0)))
        (define rtol (pick '(#f 0.0 0.5 1.0 2.0)))
        (define guard
          (spike-guard #:mode mode #:window window #:warmup warmup #:atol atol #:rtol rtol
                       #:max-consecutive-skips #f))
        (define-values (_tr _r) (fit-scripted (list losses) (list guard)))
        (check-equal? (spike-batches guard)
                      (model-spikes losses mode window warmup
                                    (and atol (inexact->exact atol))
                                    (and rtol (inexact->exact rtol)) #t)
                      (format "~s" (list losses mode window warmup atol rtol))))))

  (define (parameters-of r) (layer-bytes (run-trainer r)))

  (define (after-each-window script a callbacks [snapshot parameters-of])
    (define taken (box '()))
    (define-values (_tr r)
      (fit-scripted script #:accumulate a
                    (append callbacks (list (step-parameters snapshot taken)))))
    (values (reverse (unbox taken)) r))

  (bounded-test "T4a-L20: a skipped window changes no parameter and no optimizer state, and counts"
    (define (snapshot r)
      (match-define (list opt) (run-optimizers r))
      (match-define (hash* ["state" state] ["param_groups" (list (hash* ["lr" lr]))])
        (optimizer-state-dict opt (run-trainer r)))
      (list (parameters-of r) (comparable state) lr (run-global-step r)))
    (define-values (taken _r)
      (after-each-window (list (list good spike good)) 1 (list (spike-guard)) snapshot))
    (match-define (list (list net-0 state-0 lr-0 step-0) (list net-1 state-1 lr-1 step-1)
                        (list net-2 state-2 lr-2 step-2))
      taken)
    (check-equal? net-1 net-0)
    (check-equal? state-1 state-0)
    (check-not-equal? net-2 net-1)
    (check-not-equal? state-2 state-1)
    (check-equal? (list lr-0 lr-1 lr-2) '(0.05 0.025 0.0125))
    (check-equal? (list step-0 step-1 step-2) '(1 2 3)))

  (bounded-test "T4a-L21: a spike anywhere in a window drops the whole window"
    (for* ([a (in-list '(1 2 3))]
           [at (in-range a (* 2 a))])
      (define guard (spike-guard))
      (define losses (for/list ([i (in-range (* 3 a))]) (if (= i at) spike good)))
      (define-values (taken _r) (after-each-window (list losses) a (list guard)))
      (match-define (list first second third) taken)
      (define what (format "accumulating ~a, a spike at ~a" a at))
      (check-equal? second first what)
      (check-not-equal? third second what)
      (check-equal? (spike-guard-spikes guard) (list (list 0 at spike)) what)))

  (bounded-test "T4a-L22: a non-finite loss in the first batch of any epoch is skipped"
    (for ([loss (in-list specials)])
      (define guard (spike-guard))
      (define-values (taken _r)
        (after-each-window (list (list loss good) (list loss good)) 1 (list guard)))
      (match-define (list first second third _) taken)
      (define-values (untouched _run) (after-each-window '((#f)) 1 '()))
      (check-equal? (list first) untouched)
      (check-equal? third second)
      (check-equal? (spike-guard-spikes guard) (list (list 0 0 loss) (list 1 0 loss)))))

  (test-case "T4a-L25: fit refuses a record as #:ckpt-path"
    (with-temporary-directory (dir #:template "refused-~a")
      (define guard (spike-guard #:dirpath dir))
      (define script (list (list good spike good)))
      (define-values (_tr _r) (fit-scripted script (list guard)))
      (define path (spike-guard-last-record guard))
      (check-exn (lambda (e)
                   (and (regexp-match? #rx"cannot be resumed.*phase: \"other\"" (exn-message e))
                        (regexp-match? (regexp-quote path) (exn-message e))))
                 (lambda () (fit-scripted script '() #:ckpt-path path)))))

  (define-trainer Drawing (net)
    (define-init () (set! net (Sequential (Linear 2 8) (Dropout #:p 0.5) (Linear 8 1))))
    (define-optimizers (adamw (parameters net) #:lr 0.01))
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (log! 'loss loss)
      loss))

  (define (drawn callbacks a)
    (define logger (collecting-logger))
    (define reads (host-reads))
    (random-seed 0)
    (define-values (tr _r)
      (fit-scripted (make-list 2 (make-list 6 good)) callbacks #:accumulate a #:logger logger
                    #:trainer (lambda (_script) (Drawing))))
    (hasheq 'parameters (layer-bytes tr)
            'cpu-rng (host-bytes (rng-state))
            'racket-rng (pseudo-random-generator->vector (current-pseudo-random-generator))
            'metric-reads (- (host-reads) reads)
            'rows (collecting-steps logger)))

  (bounded-test "T4a-L26: on a run without spikes the guard changes nothing"
    (with-temporary-directory (dir #:template "quiet-~a")
      (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
        (for ([a (in-list '(1 2))])
          (define without (drawn '() a))
          (define guards
            (list (spike-guard #:rtol 1e6) (spike-guard #:rtol 1e6 #:dirpath dir)))
          (for ([guard (in-list guards)])
            (define with-guard (drawn (list guard) a))
            (for ([(key v) (in-hash without)])
              (check-equal? (hash-ref with-guard key) v (format "accumulating ~a: ~a" a key)))
            (check-equal? (spike-guard-spikes guard) '())
            (check-false (spike-guard-last-record guard)))))
      (check-equal? (directory-names dir) '())))

  (define (in-windows a windows)
    (append-map (lambda (loss) (append (make-list (sub1 a) good) (list loss))) windows))

  (define one-item (host-read-crossings-of (lambda () (item (tensor 1.0)))))
  (define one-list (host-read-crossings-of (lambda () (tensor->list (tensor '(1.0 2.0))))))

  (define (check-host-reads losses a crossings #:guard [guard (spike-guard)])
    (define what (format "accumulating ~a" a))
    (define (reads callbacks)
      (host-read-crossings-of
       (lambda () (fit-scripted (list losses) callbacks #:accumulate a))))
    (check-equal? (reads '()) 0 what)
    (check-equal? (reads (list guard)) crossings what))

  (bounded-test "T4a-L27: one host read a window"
    (check-true (< 0 one-item one-list))
    (for ([a (in-list '(1 2 3))]
          [one-read (in-list (list one-item one-list one-list))])
      (check-host-reads (in-windows a (list good spike spike good spike good)) a (* 6 one-read))))

  (bounded-test "T4a-L27: one file for each run of skips"
    (for ([a (in-list '(1 2 3))])
      (with-temporary-directory (dir #:template "files-~a")
        (define guard (spike-guard #:dirpath dir))
        (define losses (in-windows a (list good spike spike good spike good)))
        (define-values (_tr _r) (fit-scripted (list losses) (list guard) #:accumulate a))
        (define (name window)
          (format "spike-epoch=0-batch=~a.ckpt" (+ (* a window) (sub1 a))))
        (check-equal? (directory-names dir) (sort (list (name 1) (name 4)) string<?))
        (check-equal? (spike-guard-last-record guard) (path->string (build-path dir (name 4)))))))

  (bounded-test "a batch without a loss is not judged, and a window without one is not read"
    (define guard (spike-guard))
    (check-host-reads (list good good #f #f #f spike good good) 2 (* 3 one-list) #:guard guard)
    (check-equal? (spike-guard-spikes guard) (list (list 0 5 spike))))

  (bounded-test "the losses of a window another callback skips are not judged with the next window's"
    (define skipping
      (lambda-callback #:on-after-backward (lambda (r)
                                             (when (= (run-batch-index r) 3)
                                               (skip-step! r)))))
    (for ([order (in-list (list values reverse))])
      (define guard (spike-guard))
      (define-values (_tr _r)
        (fit-scripted (list (list good good +nan.0 good good good)) (order (list guard skipping))
                      #:accumulate 2))
      (check-equal? (spike-guard-spikes guard) '())))

  (define-trainer Doubles (net losses)
    (define-init (script)
      (match-define (list given) script)
      (set! net (Linear 2 1))
      (set! losses given))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x _y)
      (~> (net x) sum (* 0.0) (to-dtype 'float64) (+ (list-ref losses (run-batch-index run))))))

  (bounded-test "a float64 loss is judged and reported as a float64"
    (for ([a (in-list '(1 2))])
      (define guard (spike-guard))
      (define-values (_tr r)
        (fit-scripted '((0.1 0.1 50.1 0.1)) (list guard) #:accumulate a #:trainer Doubles))
      (check-equal? (spike-guard-spikes guard) '((0 2 50.1)))
      (check-equal? (hash-ref (callback-state guard r) "values") '(0.1 0.1 0.1))))

  (define (steps-before-raising limit losses)
    (define guard (spike-guard #:max-consecutive-skips limit))
    (define taken (box '()))
    (define raised
      (with-handlers ([exn:fail? exn-message])
        (define-values (_tr _r)
          (fit-scripted (list losses)
                        (list guard (step-parameters run-global-step taken))))
        #f))
    (when raised
      (check-regexp-match #rx"^spike-guard: .*#:max-consecutive-skips" raised))
    (list (and raised #t) (length (unbox taken)) (length (spike-guard-spikes guard))))

  (bounded-test "T4a-L28: it raises at the limit's skip in a row, and a good window starts again"
    (define nans (make-list 12 +nan.0))
    (check-equal? (steps-before-raising 1 nans) '(#t 0 1))
    (check-equal? (steps-before-raising 3 nans) '(#t 2 3))
    (check-equal? (steps-before-raising 10 nans) '(#t 9 10))
    (check-equal? (steps-before-raising #f nans) '(#f 12 12))
    (check-equal? (steps-before-raising 3 (list good spike +nan.0 good +nan.0 +nan.0 good +nan.0))
                  '(#f 8 5))
    (check-equal? (steps-before-raising 2 (list good spike #f spike)) '(#f 4 2)))

  (test-case "the default limit is 10"
    (define guard (spike-guard))
    (check-exn #rx"^spike-guard: "
               (lambda () (fit-scripted (list (make-list 12 +nan.0)) (list guard))))
    (check-equal? (length (spike-guard-spikes guard)) 10))

  (bounded-test "a second fit counts the windows skipped in a row from zero"
    (define guard (spike-guard #:max-consecutive-skips 2))
    (check-exn #rx"^spike-guard: "
               (lambda () (fit-scripted (list (list good spike spike)) (list guard))))
    (define-values (_tr _r) (fit-scripted (list (list spike good)) (list guard)))
    (check-equal? (spike-guard-spikes guard)
                  (list (list 0 1 spike) (list 0 2 spike) (list 0 0 spike))))

  (bounded-test "each skipped window warns once, naming the loss and its batch"
    (define-values (_result warnings)
      (call-with-logged-warnings
       (lambda ()
         (define-values (_tr r)
           (fit-scripted (list (list good good 50.1 spike good good)) (list (spike-guard))
                         #:accumulate 2))
         r)))
    (match-define (list warning) (warnings-matching #rx"spike-guard: " warnings))
    (check-regexp-match #rx"batch 2" warning)
    (check-regexp-match (~> 50.1 flsingle number->string regexp-quote) warning))

  (bounded-test "a loss worse than the last by any amount spikes with neither tolerance"
    (define guard (spike-guard #:atol #f #:rtol #f))
    (define-values (_tr r) (fit-scripted (list (list 1.0 0.5 0.75 0.5 0.25)) (list guard)))
    (check-equal? (spike-guard-spikes guard) '((0 2 0.75)))
    (check-equal? (callback-state guard r)
                  (hash "last_value" 0.25
                        "values" '(1.0 0.5 0.5 0.25)
                        "seen" 5
                        "consecutive_skips" 0
                        "spikes" '((0 2 0.75))
                        "last_record" #f))))
