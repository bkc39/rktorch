#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../foreign/device-type.rkt" device)
           (only-in "../foreign/raw/accounts.rkt" account-of tally-of)
           (only-in "../foreign/raw/collector.rkt" drain-finalizers!)
           (only-in "../foreign/raw/memory.rkt" record-allocation! unaccount!)
           (only-in "../foreign/raw/phantoms.rkt" charge-epoch)
           (only-in "../foreign/raw/pressure.rkt" collect-under-pressure!)
           (only-in (submod "../foreign/raw/pressure.rkt" private) floor-of-product)
           (only-in "../foreign/raw/regions.rkt" with-uninterruptible)
           (only-in "../foreign/raw/tallies.rkt" tally-checked! tally-live! tally-op!/held)
           (only-in "../foreign/structs.rkt" tensor-handle)
           (only-in "../main.rkt" + grad-fn zeros)
           (only-in "private/heap-allocation.rkt" median-allocation)
           (only-in "private/wedge.rkt" deadline-scale))

  (define nothing 2)
  (define pressure-check-bound 24)
  (define ledger-round-trip-bound 1750)
  (define scalar-add-bound 5500)
  (define reaper-release-bound 1500)
  (define grad-fn-bound 1500)

  (define calls 256)
  (define cpu (device 'cpu 0))
  (define same-cpu (device 'cpu 0))

  (define ((repeat f n))
    (for ([_ (in-range n)]) (f)))

  (define ((held thunk))
    (with-uninterruptible (thunk)))

  (define (bytes-per-call f #:around [around values] [n 4096])
    (exact->inexact
     (/ (- (median-allocation (around (repeat f n)))
           (median-allocation (around (repeat void n))))
        n)))

  (define (bytes-per-released-tensor f)
    (define (run)
      ((repeat f calls))
      (collect-garbage 'minor)
      (drain-finalizers!))
    (exact->inexact (/ (median-allocation run) calls)))

  (define (bytes-per-release f)
    (define kept (box '()))
    (define (drop!)
      (set-box! kept '())
      (collect-garbage)
      (drain-finalizers!))
    (define (keep!)
      (set-box! kept (for/list ([_ (in-range calls)]) (f))))
    (exact->inexact
     (/ (- (median-allocation drop! #:before keep!) (median-allocation drop!))
        calls)))

  (void (+ (zeros 1) 1.0))
  (define tally (tally-of (account-of cpu)))
  (define epoch (charge-epoch))
  (define charged (tensor-handle (zeros 1)))
  (unaccount! charged)
  (define x (zeros 1))
  (define (add!) (+ x 1.0))
  (define tracked (+ (zeros 1 #:requires-grad? #t) 1.0))

  (define sites
    `(("a charge and its release on a thread's tally allocate nothing"
       ,(lambda () (bytes-per-call (lambda ()
                                     (tally-live! tally 64 1 64 epoch)
                                     (tally-live! tally -64 -1 -64 epoch))))
       ,nothing)
      ("a checked charge on a thread's tally allocates nothing"
       ,(lambda () (bytes-per-call (lambda () (tally-checked! tally 64))))
       ,nothing)
      ("a tally op in its caller's region allocates nothing"
       ,(lambda () (bytes-per-call (lambda () (tally-op!/held tally 0)) #:around held))
       ,nothing)
      ("a known device's account is found without allocating"
       ,(lambda () (bytes-per-call (lambda () (account-of same-cpu))))
       ,nothing)
      ("the pressure check under the gate allocates almost nothing"
       ,(lambda () (bytes-per-call (lambda () (collect-under-pressure! cpu))))
       ,pressure-check-bound)
      ("a ledger charge and its release on main, flushes included, stay small"
       ,(lambda () (bytes-per-call (lambda () (record-allocation! charged 4 cpu) (unaccount! charged))))
       ,ledger-round-trip-bound)
      ("a scalar add, from its call to its release on a reaper, stays small"
       ,(lambda () (bytes-per-released-tensor add!))
       ,scalar-add-bound)
      ("the name of a tensor's grad-fn allocates little more than its text"
       ,(lambda () (bytes-per-call (lambda () (grad-fn tracked))))
       ,grad-fn-bound)
      ("a dead tensor's release on a reaper stays small"
       ,(lambda () (bytes-per-release add!))
       ,reaper-release-bound)))

  (define instrumented? (> (deadline-scale) 1))

  (for ([site (in-list sites)])
    (match-define (list name measure bound) site)
    (test-case name
      (cond
        [instrumented?
         (printf "[heap-per-op-test] skipped under instrumentation: ~a\n" name)]
        [else
         (define bytes (measure))
         (check-true (<= bytes bound) (format "~a bytes per call, bound ~a" bytes bound))])))

  (test-case "the high-water share of a capacity is the floor of their product"
    (for* ([fraction (in-list '(1/1000 1/3 1/2 7/10 4/5 999/1000 1 0.8 0.5))]
           [capacity (in-list (list 0 1 7 4096 (* 80 1024 1024 1024) (expt 2 70)))])
      (check-equal? (floor-of-product fraction capacity) (floor (* fraction capacity))
                    (format "~a of ~a" fraction capacity)))))
