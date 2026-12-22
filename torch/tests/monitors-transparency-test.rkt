#lang racket/base

(module+ test
  (require (only-in racket/list first)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" manual-seed! numel randn rng-state)
           (only-in "../nn.rkt"
                    Dropout Linear Sequential adamw mse-loss optimizer-state-dict parameters)
           "../train.rkt"
           (only-in (submod "../train/logging.rkt" private) host-reads)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args fixture-world world world-callbacks)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" bounded-test))

  (define-trainer Noisy (net temperature)
    (define-init ()
      (set! net (Sequential (Linear 4 8) (Dropout #:p 0.5) (Linear 8 1)))
      (set! temperature 1.0))
    (define-hparams temperature)
    (define-optimizers (adamw (parameters net) #:lr 0.01))
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (log! 'loss loss)
      (log! 'loss-mean loss #:on-step? #f #:on-epoch? #t)
      loss))

  (define (all-monitors)
    (list (hparam-monitor) (update-monitor) (throughput-monitor #:window-size 2)))

  (define monitor-prefixes
    '("lr-" "hparam/" "param-norm/" "grad-norm/" "update-ratio/" "train/"))

  (define (monitor-key? key)
    (define name (symbol->string key))
    (for/or ([prefix (in-list monitor-prefixes)]) (string-prefix? name prefix)))

  (define (own-rows l)
    (for*/list ([row (in-list (collecting-steps l))]
                [own (in-value (for/hasheq ([(k v) (in-hash (cdr row))]
                                            #:unless (monitor-key? k))
                                 (values k v)))]
                #:unless (hash-empty? own))
      (cons (car row) own)))

  (define (fit-noisy callbacks #:batches [batches 6] #:epochs [epochs 2] #:every [every 1]
                     #:accumulate [accumulate 1])
    (manual-seed! 0)
    (define tr (Noisy))
    (define l (collecting-logger))
    (define data (tensor-dataset (randn (* 2 batches) 4) (randn (* 2 batches) 1)))
    (define r
      (fit tr (dataloader data #:batch-size 2 #:shuffle? #t) #:max-epochs epochs #:logger l
           #:log-every-n-steps every #:accumulate-grad-batches accumulate
           #:gradient-clip-val 0.1 #:callbacks callbacks))
    (values tr r l))

  (define (outcome callbacks accumulate)
    (define-values (tr r l) (fit-noisy callbacks #:accumulate accumulate))
    (hasheq 'parameters (layer-bytes tr)
            'optimizer (~> (run-optimizers r) first (optimizer-state-dict tr) comparable)
            'rng (host-bytes (rng-state))
            'rows (own-rows l)))

  (bounded-test "T4b-L9: weights, optimizer state, RNG and other rows are the same on and off"
    (for ([accumulate (in-list '(1 2))])
      (define off (outcome '() accumulate))
      (define on (outcome (all-monitors) accumulate))
      (for ([(key v) (in-hash off)])
        (check-equal? (hash-ref on key) v (format "~a, accumulating ~a" key accumulate)))))

  (bounded-test "T4b-L8: no monitor adds a host read"
    (define (reads callbacks)
      (define before (host-reads))
      (fit-noisy callbacks #:batches 100 #:epochs 1 #:every 10)
      (- (host-reads) before))
    (define bare (reads '()))
    (check-equal? bare 11)
    (for ([monitor (in-list (list* (update-monitor #:every-n-steps 1) (all-monitors)))])
      (check-equal? (reads (list monitor)) bare (format "~a" monitor))))

  (define ((monitored-world monitors) dir)
    (define w (fixture-world dir))
    (struct-copy world w [callbacks (append (world-callbacks w) (monitors))]))

  (define throughput-keys
    '(train/time train/batches train/samples train/lengths train/live_bytes train/gc_ms
                 train/host_share train/device/batches_per_sec train/device/samples_per_sec
                 train/device/items_per_sec))

  (define (check-monitors-resume monitors #:ignore-keys [ignored '()])
    (define make-world (monitored-world monitors))
    (check-resume make-world #:split '(2) #:total 3 #:fit-args fixture-fit-args
                  #:ignore-keys ignored)
    (check-resume make-world #:split-step 3 #:total 3 #:fit-args fixture-fit-args
                  #:ignore-keys ignored))

  (bounded-test "T4b-L14: hparam-monitor and update-monitor resume with the straight fit's rows"
    (check-monitors-resume (lambda ()
                             (list (hparam-monitor #:log-momentum? #t #:log-weight-decay? #t)
                                   (update-monitor)))))

  (bounded-test "T4b-L15: throughput-monitor's own keys are all a resume changes"
    (check-monitors-resume (lambda ()
                             (list (throughput-monitor #:length-fn (lambda (x . _) (numel x))
                                                       #:window-size 2)))
                           #:ignore-keys throughput-keys)))
