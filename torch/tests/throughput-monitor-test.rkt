#lang racket/base

(module+ test
  (require (only-in racket/list append-map third)
           (only-in racket/match match-define match-lambda)
           rackunit
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../main.rkt" numel shape)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/monitor-world.rkt" fit-keywords fixture monitor-row single)
           (only-in "private/stopping-world.rkt" call-with-manual-clock)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords collecting-logger collecting-steps toy-loader)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "throughput-monitor-test"))

  (test-case "T4b-L1: a bad argument blames the caller"
    (for ([make (in-list (list (lambda () (throughput-monitor #:window-size 1))
                               (lambda () (throughput-monitor #:window-size 2.0))
                               (lambda () (throughput-monitor #:batch-size-fn 4))
                               (lambda () (throughput-monitor #:length-fn 4))))])
      (check-exn blames-this-test? make))
    (check-true (throughput-monitor? (throughput-monitor)))
    (check-false (throughput-monitor? 5)))

  (define-trainer Timed (net advance! between inside validation log-loss?)
    (define-init (a #:between [b 0.25] #:inside [i 1.0] #:validation [v 3.0]
                    #:log-loss? [log? #f])
      (set! net (Linear 2 1))
      (set! advance! a)
      (set! between b)
      (set! inside i)
      (set! validation v)
      (set! log-loss? log?))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-hook (on-before-batch-transfer . batch)
      (advance! between)
      (apply values batch))
    (define-training-step (x y)
      (advance! inside)
      (define loss (mse-loss (net x) y))
      (when log-loss?
        (log! 'loss loss))
      loss)
    (define-validation-step (_x _y) (advance! validation)))

  (struct slow-sink (rows advance! seconds)
    #:methods gen:training-logger
    [(define (logger-log-hyperparams! _l _params) (void))
     (define (logger-log-metrics! l metrics _step)
       (set-box! (slow-sink-rows l) (cons metrics (unbox (slow-sink-rows l))))
       ((slow-sink-advance! l) (slow-sink-seconds l)))
     (define (logger-finalize! _l _status) (void))])

  (define (timed-rows monitor #:batches [batches 6] #:epochs [epochs 1] #:every [every 1]
                      #:val [val #f] #:log-loss? [log-loss? #f] #:publishing [publishing 0]
                      #:sanity [sanity 0])
    (call-with-manual-clock
     (lambda (advance!)
       (define rows (box '()))
       (void (fit (Timed advance! #:log-loss? log-loss?) (toy-loader (* 2 batches))
                  #:max-epochs epochs #:log-every-n-steps every #:val val
                  #:num-sanity-val-steps sanity
                  #:logger (slow-sink rows advance! publishing) #:callbacks (list monitor)))
       (for/list ([metrics (in-list (reverse (unbox rows)))]
                  #:when (hash-has-key? metrics 'train/batches))
         metrics))))

  (define extra-keys '(train/host_share train/live_bytes train/gc_ms))

  (define (without-extras metrics)
    (for/fold ([kept (hash-remove metrics 'epoch)]) ([key (in-list extra-keys)])
      (hash-remove kept key)))

  (bounded-test "T4b-L11: the rows are ThroughputMonitor's"
    (for ([(name case) (in-hash (hash-ref fixture 'throughput))])
      (define l (collecting-logger))
      (call-with-manual-clock
       (lambda (advance!)
         (apply-keywords fit
                         (list* (cons '#:logger l)
                                (cons '#:val (and (hash-ref case 'validated?) (toy-loader 4)))
                                (cons '#:num-sanity-val-steps 0)
                                (list '#:callbacks
                                      (throughput-monitor
                                       #:length-fn (and (hash-ref case 'lengths?)
                                                        (lambda (x _y) (numel x)))
                                       #:window-size (hash-ref case 'window-size)))
                                (fit-keywords case))
                         (Timed advance!)
                         (toy-loader (* 2 (hash-ref (hash-ref case 'fit) 'batches))))))
      (check-equal? (for/list ([row (in-list (collecting-steps l))]
                               #:when (hash-has-key? (cdr row) 'train/batches))
                      (cons (car row) (without-extras (cdr row))))
                    (for/list ([row (in-list (hash-ref case 'rows))]
                               #:when (hash-has-key? (third row) 'train/batches))
                      (match-define (list _ step metrics) row)
                      (cons step (for/hasheq ([(k v) (in-hash metrics)]) (values k (single v)))))
                    (format "~a" name))))

  (define rate-keys
    '(train/device/batches_per_sec train/device/samples_per_sec train/host_share))

  (define (rates metrics)
    (for/list ([key (in-list rate-keys)]) (hash-ref metrics key #f)))

  (bounded-test "T4b-L11: closed-form rates and shares, absent until the window fills"
    (check-equal? (map rates (timed-rows (throughput-monitor #:window-size 4)))
                  (append (for/list ([_ (in-range 3)]) '(#f #f #f))
                          (for/list ([_ (in-range 3)])
                            (list (single 0.8) (single 1.6) (single 0.2))))))

  (bounded-test "T4b-L11: validation, its sanity check and its epoch's end take no training time"
    (define rows
      (timed-rows (throughput-monitor #:window-size 2) #:batches 2 #:epochs 3
                  #:val (toy-loader 4) #:sanity 1))
    (check-equal? (map (lambda (metrics) (hash-ref metrics 'train/time)) rows)
                  '(1.25 2.5 3.75 5.0 6.25 7.5))
    (check-equal? (map (lambda (metrics) (hash-ref metrics 'train/host_share #f)) rows)
                  (cons #f (for/list ([_ (in-range 5)]) (single 0.2)))))

  (bounded-test "T4b-L12: the time a row takes to publish is not the host's share"
    (define (shares publishing)
      (map (lambda (metrics) (hash-ref metrics 'train/host_share #f))
           (timed-rows (throughput-monitor #:window-size 4) #:batches 12 #:every 2
                       #:log-loss? #t #:publishing publishing)))
    (check-equal? (shares 10) (shares 0))
    (check-equal? (shares 10) (cons #f (for/list ([_ (in-range 5)]) (single 0.2)))))

  (bounded-test "a window whose every batch followed a published row has no host share"
    (define rows
      (timed-rows (throughput-monitor #:window-size 2) #:log-loss? #t #:publishing 10))
    (check-equal? (map (lambda (metrics) (hash-ref metrics 'train/host_share #f)) rows)
                  (for/list ([_ (in-range 6)]) #f))
    (check-true (for/and ([metrics (in-list (cdr rows))])
                  (hash-has-key? metrics 'train/device/batches_per_sec))))

  (bounded-test "the functions take the batch's values"
    (define rows
      (timed-rows (throughput-monitor #:batch-size-fn (lambda (_x y) (* 5 (car (shape y))))
                                      #:length-fn (lambda (x _y) (numel x)))
                  #:batches 2))
    (check-equal? (map (lambda (metrics) (monitor-row metrics "train/samples")) rows)
                  (list (hasheq 'train/samples 10.0) (hasheq 'train/samples 20.0)))
    (check-equal? (map (lambda (metrics) (monitor-row metrics "train/lengths")) rows)
                  (list (hasheq 'train/lengths 4.0) (hasheq 'train/lengths 8.0))))

  (define (cpu-bytes)
    (cond
      [(assoc (cpu-device) (native-memory-use)) => cdr]
      [else 0]))

  (bounded-test "T4b-L13: train/live_bytes is what native-memory-use reports in the hook"
    (define readings (box '()))
    (define (reader)
      (lambda-callback #:on-train-batch-end
                       (lambda _ (set-box! readings (cons (cpu-bytes) (unbox readings))))))
    (define l (collecting-logger))
    (void (fit (Timed void) (toy-loader 8) #:max-epochs 1 #:log-every-n-steps 1 #:logger l
               #:callbacks (list (reader) (throughput-monitor) (reader))))
    (define logged
      (for/list ([row (in-list (collecting-steps l))]
                 #:when (hash-has-key? (cdr row) 'train/live_bytes))
        (hash-ref (cdr row) 'train/live_bytes)))
    (check-equal? (length logged) 4)
    (for/fold ([pairs (reverse (unbox readings))] #:result (void)) ([bytes (in-list logged)])
      (match-define (list* before after more) pairs)
      (check-true (positive? bytes))
      (check-true (<= (single (min before after)) bytes (single (max before after)))
                  (format "~a between ~a and ~a" bytes before after))
      more))

  (bounded-test "T4b-L13: train/gc_ms is within the collector's time over the fit, each epoch"
    (define before (current-gc-milliseconds))
    (define l (collecting-logger))
    (void (fit (Timed void) (toy-loader 4) #:max-epochs 3 #:logger l
               #:callbacks (list (throughput-monitor)
                                 (lambda-callback #:on-train-batch-end
                                                  (lambda _ (collect-garbage 'minor))))))
    (define growth (- (current-gc-milliseconds) before))
    (define logged
      (append-map (match-lambda
                    [(cons _ metrics) (hash-values (monitor-row metrics "train/gc_ms"))])
                  (collecting-steps l)))
    (check-equal? (length logged) 3)
    (check-true (andmap (lambda (ms) (>= ms 0)) logged))
    (check-true (<= (apply + logged) growth) (format "~a of ~a" logged growth)))

  (bounded-test "a second fit counts from zero"
    (define monitor (throughput-monitor #:window-size 4))
    (define first-rows (timed-rows monitor))
    (check-equal? (map rates (timed-rows monitor)) (map rates first-rows))))
