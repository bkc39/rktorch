#lang racket/base

(module+ test
  (require rackunit
           (only-in "../foreign/device-type.rkt" device)
           (only-in "../foreign/raw/accounts.rkt" account-of tally-of)
           (only-in "../foreign/raw/collector.rkt" drain-finalizers!)
           (only-in "../foreign/raw/memory.rkt" record-allocation! unaccount!)
           (only-in "../foreign/raw/phantoms.rkt" charge-epoch)
           (only-in "../foreign/raw/pressure.rkt" collect-under-pressure!)
           (only-in "../foreign/raw/tallies.rkt" tally-checked! tally-live! tally-op!)
           (only-in "../foreign/structs.rkt" tensor-handle)
           (only-in "../main.rkt" + zeros)
           (only-in "private/heap-allocation.rkt" median-allocation)
           (only-in "private/wedge.rkt" deadline-scale))

  (define calls 256)
  (define cpu (device 'cpu 0))
  (define same-cpu (device 'cpu 0))

  (define (window-bytes f n)
    (median-allocation (lambda () (for ([_ (in-range n)]) (f)))))

  (define (bytes-per-call f [n 4096])
    (exact->inexact (/ (- (window-bytes f n) (window-bytes void n)) n)))

  (define (bytes-per-released-tensor f)
    (define (run)
      (for ([_ (in-range calls)]) (f))
      (collect-garbage 'minor)
      (drain-finalizers!))
    (exact->inexact (/ (median-allocation run) calls)))

  (define (check-bytes name bound b)
    (check-true (<= b bound) (format "~a: ~a bytes per call, bound ~a" name b bound)))

  (define instrumented? (> (deadline-scale) 1))

  (unless instrumented?
    (void (+ (zeros 1) 1.0))

    (test-case "a charge and its release on a thread's tally allocate nothing"
      (define p (tally-of (account-of cpu)))
      (define epoch (charge-epoch))
      (check-bytes "charge" 2 (bytes-per-call (lambda () (tally-live! p 64 1 64 epoch))))
      (check-bytes "release" 2 (bytes-per-call (lambda () (tally-live! p -64 -1 -64 epoch))))
      (check-bytes "checked" 2 (bytes-per-call (lambda () (tally-checked! p 64))))
      (check-bytes "op" 2 (bytes-per-call (lambda () (tally-op! p 0)))))

    (test-case "an account lookup hashes nothing, and the pressure check under the gate allocates almost nothing"
      (check-bytes "account-of" 2 (bytes-per-call (lambda () (account-of same-cpu))))
      (check-bytes "pressure check" 24 (bytes-per-call (lambda () (collect-under-pressure! cpu)))))

    (test-case "a ledger charge and its release on main, flushes included, stay under 1700 bytes"
      (define h (tensor-handle (zeros 1)))
      (unaccount! h)
      (check-bytes "charge and release" 1700
                   (bytes-per-call (lambda () (record-allocation! h 4 cpu) (unaccount! h)))))

    (test-case "K4: a scalar add, from its call to its release on a reaper, stays under 4600 bytes"
      (define x (zeros 1))
      (define (add!) (+ x 1.0))
      (define whole (bytes-per-released-tensor add!))
      (check-bytes "scalar add" 4600 whole)
      (check-bytes "its release on a reaper" 1100 (- whole (bytes-per-call add!))))))
