#lang racket/base

(module+ test
  (require rackunit
           (only-in "../foreign.rkt" mps-available?)
           (only-in "../foreign/raw/cas.rkt" cas-add!)
           (only-in "../runtime/reaper.rkt" reap-when-dead! reaped)
           (only-in "private/wedge.rkt" status-and-stderr-of)
           (only-in "private/within.rkt" within))

  (define objects 2000)
  (define release-ms 0.05)

  (define (spin ms)
    (define end (+ (current-inexact-milliseconds) ms))
    (let loop ()
      (when (< (current-inexact-milliseconds) end)
        (loop))))

  (test-case "a plumber flush returns only once what the last collection found is released"
    (within
     60
     (lambda ()
       (define released (box 0))
       (define kind (reaped 'slow (lambda (_v)
                                    (spin release-ms)
                                    (cas-add! released 1))))
       (for ([i (in-range objects)])
         (reap-when-dead! kind (make-vector 1 i)))
       (collect-garbage)
       (plumber-flush-all (current-plumber))
       (check-equal? (unbox released) objects))))

  (define exit-over-mps-garbage-program
    '(begin
       (require (only-in torch mps-device tensor to))
       (define kept (for/list ([i (in-range 5000)]) (to (tensor (list i)) (mps-device))))
       (eprintf "made ~a\n" (length kept))
       (set! kept #f)
       (collect-garbage)
       (exit 0)))

  (test-case "a process that exits over freshly collected MPS tensors exits cleanly"
    (cond
      [(mps-available?)
       (for ([_ (in-range 3)])
         (define-values (status stderr)
           (status-and-stderr-of exit-over-mps-garbage-program #:within 120))
         (check-equal? (list status stderr) (list 0 "made 5000\n")))]
      [else (displayln "skipped: no MPS on this host")])))
