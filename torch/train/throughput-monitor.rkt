#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c unconstrained-domain->)
         (only-in racket/dict dict-ref in-dict)
         (only-in racket/match match match-define)
         (only-in "../foreign.rkt" native-memory-use)
         (only-in "private/book.rkt" host-reads)
         (only-in "private/clock.rkt" current-clock)
         (only-in "private/state.rkt" run-batch-size)
         (only-in "run.rkt" run-device)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init log! run))

(struct mark (time batches samples lengths loading counted))

(struct meter (origin ended reads mark))

(define (fresh-meter)
  (define now ((current-clock)))
  (meter now now (host-reads) (mark 0.0 0 0 0 0.0 0.0)))

(define (without-pause m started)
  (define now ((current-clock)))
  (struct-copy meter m
               [origin (+ (meter-origin m) (- now started))]
               [ended now]
               [reads (host-reads)]))

(define (loading-time m)
  (and (= (host-reads) (meter-reads m))
       (- ((current-clock)) (meter-ended m))))

(define (batch-ended m loading samples lengths)
  (define now ((current-clock)))
  (match-define (meter origin ended _ (mark _ batches seen-samples seen-lengths loaded counted)) m)
  (define-values (more-loading more-counted)
    (if loading (values loading (- now ended)) (values 0.0 0.0)))
  (meter origin now (host-reads)
         (mark (/ (- now origin) 1000.0) (add1 batches) (+ seen-samples samples)
               (+ seen-lengths lengths) (+ loaded more-loading) (+ counted more-counted))))

(define (totals m length-fn)
  (match-define (mark time batches samples lengths _ _) m)
  (define counts (hasheq 'train/time time 'train/batches batches 'train/samples samples))
  (if length-fn (hash-set counts 'train/lengths lengths) counts))

(define (rates oldest newest length-fn)
  (define (over field) (- (field newest) (field oldest)))
  (define (rate field) (/ (over field) (over mark-time)))
  (define counted (over mark-counted))
  (for/hasheq ([(key value) (in-dict
                             (list (cons 'train/device/batches_per_sec (rate mark-batches))
                                   (cons 'train/device/samples_per_sec (rate mark-samples))
                                   (cons 'train/device/items_per_sec
                                         (and length-fn (rate mark-lengths)))
                                   (cons 'train/host_share
                                         (and (positive? counted)
                                              (/ (over mark-loading) counted)))))]
               #:when value)
    (values key value)))

(define (live-bytes device)
  (dict-ref (native-memory-use) device 0))

(define-callback throughput-monitor
  (batch-size-fn length-fn window-size meter window loading paused collected)
  #:contract
  (->* ()
       (#:batch-size-fn (or/c #f (unconstrained-domain-> exact-nonnegative-integer?))
        #:length-fn (or/c #f (unconstrained-domain-> exact-nonnegative-integer?))
        #:window-size (and/c exact-integer? (>=/c 2)))
       callback?)
  #:kind plain
  (define-init (#:batch-size-fn [size-of #f] #:length-fn [length-of #f]
                #:window-size [size 100])
    (set! batch-size-fn size-of)
    (set! length-fn length-of)
    (set! window-size size)
    (set! meter #f)
    (set! window #f)
    (set! loading #f)
    (set! paused #f)
    (set! collected 0))
  (define-hook (on-train-start)
    (set! meter (fresh-meter))
    (set! window (make-vector window-size #f))
    (set! loading #f)
    (set! collected (current-gc-milliseconds)))
  (define-hook (on-train-epoch-start)
    (set! collected (current-gc-milliseconds)))
  (define-hook (on-train-batch-start . _batch)
    (set! loading (loading-time meter)))
  (define-hook (on-train-batch-end _loss _extra . batch)
    (define samples (if batch-size-fn (apply batch-size-fn batch) (run-batch-size run)))
    (define lengths (if length-fn (apply length-fn batch) 0))
    (set! meter (batch-ended meter loading samples lengths))
    (define newest (meter-mark meter))
    (define batches (mark-batches newest))
    (vector-set! window (modulo (sub1 batches) window-size) newest)
    (for ([(key v) (in-hash (totals newest length-fn))])
      (log! key v))
    (log! 'train/live_bytes (live-bytes (run-device run)))
    (when (>= batches window-size)
      (define oldest (vector-ref window (modulo batches window-size)))
      (for ([(key v) (in-hash (rates oldest newest length-fn))])
        (log! key v))))
  (define-hook (on-validation-start)
    (set! paused ((current-clock))))
  (define-hook (on-validation-end)
    (when meter
      (set! meter (without-pause meter paused))))
  (define-hook (on-train-epoch-end)
    (log! 'train/gc_ms (- (current-gc-milliseconds) collected))))
