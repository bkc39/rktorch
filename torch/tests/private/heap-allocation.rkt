#lang racket/base

(require (only-in ffi/unsafe/atomic call-as-atomic)
         (only-in threading ~>)
         (only-in "../../foreign.rkt" native-memory-unaccounted native-memory-use)
         (only-in "../../foreign/raw/collector.rkt" drain-finalizers! wake-after-collection!)
         (only-in (submod "../../runtime/reaper.rkt" private) reaper-statistics reaper-threads))

(provide median-allocation
         peak-growth)

(define runs 15)

(define (phantom-bytes)
  (for/sum ([entry (in-list (append (native-memory-use) (native-memory-unaccounted)))])
    (cdr entry)))

;; A reaper counts its park before it waits and its wake after it returns, so
;; one already posted still counts as parked: its mark, which the waker clears,
;; tells them apart. The first yield runs a canary the collection left pending.
(define (reapers-parked?)
  (define stats (reaper-statistics))
  (define k (length (reaper-threads)))
  (and (= (hash-ref stats 'parked) k)
       (= (- (hash-ref stats 'parks) (hash-ref stats 'wakes)) k)))

(define (await-parked-reapers)
  (define deadline (+ (current-inexact-milliseconds) 2000))
  (let wait ()
    (sleep 0)
    (unless (or (reapers-parked?) (> (current-inexact-milliseconds) deadline))
      (wait))))

;; Earlier runs' garbage is released, main's latch is spent (or its first
;; accounting in the window would wake a reaper), and every reaper parked
;; again, before the window opens: the heap counts every thread's allocation,
;; and a woken reaper's is not this run's. The phantoms move when the tallies
;; flush, so each reading flushes them before it reads the heap.
(define (settle-heap! [mode 'minor])
  (collect-garbage mode)
  (drain-finalizers!)
  (wake-after-collection!)
  (await-parked-reapers))

(define (racket-heap-allocation thunk before)
  (before)
  (settle-heap!)
  (define start
    (call-as-atomic
     (lambda ()
       (define phantom (phantom-bytes))
       (- (current-memory-use 'cumulative) phantom))))
  (call-with-values thunk void)
  (call-as-atomic
   (lambda ()
     (define phantom (phantom-bytes))
     (- (current-memory-use 'cumulative) phantom start))))

;; Memory only falls at a collection, so the most the heap held during a
;; thunk is its use just before one of the collections it ran, or at its end.
;; The least of a few runs: a reaper releasing earlier garbage only adds.
(define (peak-growth thunk)
  (for/fold ([least +inf.0]) ([_ (in-range 3)])
    (define receiver (make-log-receiver (current-logger) 'debug 'GC))
    (settle-heap! 'major)
    (define base (current-memory-use))
    (thunk)
    (define end (current-memory-use))
    (define before-each-collection
      (for/list ([event (in-producer (lambda () (sync/timeout 0 receiver)) #f)])
        (~> (vector-ref event 2) struct->vector (vector-ref 2))))
    (min least (- (apply max end before-each-collection) base))))

(define (median-allocation thunk #:before [before void])
  (before)
  (call-with-values thunk void)
  (~> (for/list ([_ (in-range runs)])
        (racket-heap-allocation thunk before))
      (sort <)
      (list-ref (quotient runs 2))))

(module+ test
  (require (only-in rackunit check-true)
           (only-in "../../foreign.rkt" zeros))

  (define kept '())
  (define (keeping-zeros . dims)
    (median-allocation (lambda () (set! kept (cons (apply zeros dims) kept)))))
  (define one-element (keeping-zeros 1))
  (define four-mib (keeping-zeros 1024 1024))
  (check-true (< (abs (- four-mib one-element)) 4096)
              (format "~a bytes keeping a 4 MiB tensor, ~a keeping one element"
                      four-mib one-element))
  (set! kept '())

  (define bytes-call (median-allocation (lambda () (make-bytes (* 1024 1024)))))
  (check-true (>= bytes-call (* 1024 1024))
              (format "~a bytes for a call that allocates 1 MiB" bytes-call)))
