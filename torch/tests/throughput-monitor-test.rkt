#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list append-map last make-list third)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../main.rkt" manual-seed! numel shape)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/monitor-world.rkt" fit-keywords fixture monitor-row single)
           (only-in "private/stopping-world.rkt" call-with-manual-clock)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords collecting-logger collecting-metrics collecting-steps toy-loader)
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

  (define-trainer Timed (net advance! between inside validation log-loss? log-val-loss?)
    (define-init (a #:between [b 0.25] #:inside [i 1.0] #:validation [v 3.0]
                    #:log-loss? [log? #f] #:log-val-loss? [log-val? #f])
      (set! net (Linear 2 1))
      (set! advance! a)
      (set! between b)
      (set! inside i)
      (set! validation v)
      (set! log-loss? log?)
      (set! log-val-loss? log-val?))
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
    (define-validation-step (x y)
      (advance! validation)
      (when log-val-loss?
        (log! 'val-loss (mse-loss (net x) y)))))

  (struct slow-sink (rows advance! seconds)
    #:methods gen:training-logger
    [(define (logger-log-hyperparams! _l _params) (void))
     (define (logger-log-metrics! l metrics _step)
       (set-box! (slow-sink-rows l) (cons metrics (unbox (slow-sink-rows l))))
       ((slow-sink-advance! l) (slow-sink-seconds l)))
     (define (logger-finalize! _l _status) (void))])

  (define (timed-rows monitor #:batches [batches 6] #:epochs [epochs 1] #:every [every 1]
                      #:val [val #f] #:log-loss? [log-loss? #f] #:log-val-loss? [log-val-loss? #f]
                      #:publishing [publishing 0] #:sanity [sanity 0]
                      #:beside [beside (lambda (_advance!) '())])
    (call-with-manual-clock
     (lambda (advance!)
       (define rows (box '()))
       (void (fit (Timed advance! #:log-loss? log-loss? #:log-val-loss? log-val-loss?)
                  (toy-loader (* 2 batches))
                  #:max-epochs epochs #:log-every-n-steps every #:val val
                  #:num-sanity-val-steps sanity
                  #:logger (slow-sink rows advance! publishing)
                  #:callbacks (cons monitor (beside advance!))))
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
                         (~> (hash-ref case 'fit) (hash-ref 'batches) (* 2) toy-loader))))
      (check-equal? (for/list ([(step metrics) (in-dict (collecting-steps l))]
                               #:when (hash-has-key? metrics 'train/batches))
                      (cons step (without-extras metrics)))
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
                  (append (make-list 3 '(#f #f #f))
                          (make-list 3 (list (single 0.8) (single 1.6) (single 0.2))))))

  (define (host-share metrics)
    (hash-ref metrics 'train/host_share #f))

  (bounded-test "T4b-L11: validation, its sanity check and its epoch's end take no training time"
    (define rows
      (timed-rows (throughput-monitor #:window-size 2) #:batches 2 #:epochs 3
                  #:val (toy-loader 4) #:sanity 1))
    (check-equal? (map (lambda (metrics) (hash-ref metrics 'train/time)) rows)
                  '(1.25 2.5 3.75 5.0 6.25 7.5))
    (check-equal? (map host-share rows) (cons #f (make-list 5 (single 0.2)))))

  (bounded-test "T4b-L11: a validation takes no time from a row published before it"
    (define (published-rows val)
      (manual-seed! 1)
      (map without-extras
           (timed-rows (throughput-monitor #:window-size 10) #:batches 5 #:epochs 3 #:every 5
                       #:val val #:log-loss? #t #:publishing 20)))
    (define rows (published-rows #f))
    (check-equal? (published-rows (toy-loader 4)) rows)
    (check-equal? (map (lambda (metrics) (hash-ref metrics 'train/time)) rows)
                  '(6.25 52.5 98.75)))

  (bounded-test "a validation that reads a metric leaves the next batch's loading in the share"
    (define rows
      (timed-rows (throughput-monitor #:window-size 2) #:batches 1 #:epochs 3
                  #:val (toy-loader 4) #:log-val-loss? #t))
    (check-equal? (map host-share rows) (cons #f (make-list 2 (single 0.2)))))

  (bounded-test "the host's share and the rates include a checkpoint's save"
    (define (saving-slowly advance!)
      (lambda-callback #:on-save-checkpoint (lambda _ (advance! 5.0))))
    (define (rates-beside beside)
      (~> (timed-rows (throughput-monitor #:window-size 5) #:batches 4 #:epochs 2
                      #:val (toy-loader 4) #:beside beside)
          last
          rates))
    (with-temporary-directory (dir #:template "throughput-monitor-~a")
      (check-equal? (rates-beside (lambda (advance!)
                                    (list (saving-slowly advance!) (model-checkpoint #:dirpath dir))))
                    (map single '(0.4 0.8 0.6))))
    (check-equal? (rates-beside (lambda (advance!) (list (saving-slowly advance!))))
                  (map single '(0.8 1.6 0.2))))

  (bounded-test "a later callback's metric read takes the next batch out of the share"
    (define (shares beside)
      (map host-share
           (timed-rows (throughput-monitor #:window-size 4) #:every 6 #:log-loss? #t
                       #:beside beside)))
    (define (reading _advance!)
      (list (lambda-callback #:on-train-batch-end (lambda (r . _) (void (run-metric r 'loss))))))
    (check-equal? (shares (lambda (_advance!) '())) (list (single 0.2)))
    (check-equal? (shares reading) '(#f)))

  (bounded-test "T4b-L12: the time a row takes to publish is not the host's share"
    (define (shares publishing)
      (map host-share
           (timed-rows (throughput-monitor #:window-size 4) #:batches 12 #:every 2
                       #:log-loss? #t #:publishing publishing)))
    (check-equal? (shares 10) (shares 0))
    (check-equal? (shares 10) (cons #f (make-list 5 (single 0.2)))))

  (bounded-test "a window whose every batch followed a published row has no host share"
    (define rows
      (timed-rows (throughput-monitor #:window-size 2) #:log-loss? #t #:publishing 10))
    (check-equal? (map host-share rows) (make-list 6 #f))
    (check-true (for/and ([metrics (in-list (cdr rows))])
                  (hash-has-key? metrics 'train/device/batches_per_sec))))

  (bounded-test "the functions take the batch's values"
    (define rows
      (timed-rows (throughput-monitor #:batch-size-fn (lambda (_x y) (~> (shape y) car (* 5)))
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
      (for/list ([metrics (in-list (collecting-metrics l))]
                 #:when (hash-has-key? metrics 'train/live_bytes))
        (hash-ref metrics 'train/live_bytes)))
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
      (append-map (lambda (metrics) (hash-values (monitor-row metrics "train/gc_ms")))
                  (collecting-metrics l)))
    (check-equal? (length logged) 3)
    (check-true (andmap (lambda (ms) (>= ms 0)) logged))
    (check-true (<= (apply + logged) growth) (format "~a of ~a" logged growth)))

  (bounded-test "a second fit counts from zero"
    (define monitor (throughput-monitor #:window-size 4))
    (define first-rows (timed-rows monitor))
    (check-equal? (map rates (timed-rows monitor)) (map rates first-rows))))
