#lang racket/base

;; raco cover runs every test file in one process, so the latch this file
;; sets is cleared before the next one runs.
(module+ test
  (require (for-syntax racket/base)
           (only-in ffi/unsafe _intptr cast)
           rackunit
           syntax/parse/define
           (only-in "../foreign.rkt" ones tensor-shape)
           (only-in "../foreign/raw/fault.rkt"
                    crossing-hook latched native-faulted reset-native-fault-latch!
                    with-crossing-hook)
           (only-in "../foreign/raw/memory.rkt" reaccount!)
           (only-in "../foreign/raw/syntax.rkt" _Tensor)
           (only-in "../foreign/structs.rkt" tensor-impl)
           (only-in "../generated.rkt" t!))

  (define arities
    (list (latched (lambda () (list)))
          (latched (lambda (a) (list a)))
          (latched (lambda (a b) (list a b)))
          (latched (lambda (a b c) (list a b c)))
          (latched (lambda (a b c d) (list a b c d)))
          (latched (lambda (a b c d e) (list a b c d e)))
          (latched (lambda (a b c d e f) (list a b c d e f)))
          (latched (lambda (a b c d e f g) (list a b c d e f g)))))

  (define (call-each)
    (for/list ([p (in-list arities)] [n (in-naturals)])
      (apply p (build-list n values))))

  (define (bad) (cast 8 _intptr _Tensor))

  (define (disabled doing)
    (regexp (format "^rktorch: native code faulted earlier, while ~a" doing)))

  (define passed-through (for/list ([n (in-range 8)]) (build-list n values)))

  (define-syntax-parse-rule (with-latch-cleared-after body:expr ...+)
    (dynamic-wind void (lambda () body ...) reset-native-fault-latch!))

  (test-case "the crossing hook sees every latched call while it is set"
    (define crossings 0)
    (with-crossing-hook (lambda () (set! crossings (add1 crossings)))
      (check-equal? (call-each) passed-through)
      (check-equal? crossings 8)
      (ones 2 2)
      (check-true (> crossings 8) "a real binding crosses through the latch"))
    (check-false (unbox crossing-hook) "the hook is restored")
    (define seen crossings)
    (call-each)
    (check-equal? crossings seen))

  (test-case "with-crossing-hook restores the hook it replaced, even on a raise"
    (define (outer) (void))
    (with-crossing-hook outer
      (check-exn #rx"boom" (lambda () (with-crossing-hook void (error "boom"))))
      (check-eq? (unbox crossing-hook) outer))
    (check-false (unbox crossing-hook)))

  (test-case "the first fault in the printer disables every native call after it"
    (with-latch-cleared-after
      (check-equal? (call-each) passed-through
                    "before any fault the latch passes every argument through")
      (check-false (native-faulted))
      (check-equal? (format "~a" (tensor-impl (bad) '(2 2)))
                    "#<tensor:2x2>"
                    "the printer falls back to the shape")
      (check-equal? (native-faulted) "printing a tensor")
      (for ([p (in-list arities)] [n (in-naturals)])
        (check-exn (disabled "printing a tensor")
                   (lambda () (apply p (build-list n values)))))
      (check-exn (disabled "printing a tensor") (lambda () (ones 2 2))
                 "a real binding raises without entering native code")))

  (test-case "the printer falls back to the last known shape after an in-place reshape too"
    (with-latch-cleared-after
      (t! (ones 2 3))
      (check-equal? (format "~a" (tensor-impl (bad) '(2 2))) "#<tensor:2x2>")
      (check-equal? (native-faulted) "printing a tensor")))

  (test-case "a fault while accounting a tensor disables the library too"
    (with-latch-cleared-after
      (check-false (native-faulted))
      (check-not-exn (lambda () (reaccount! (bad)))
                     "the accounting swallows the fault")
      (check-equal? (native-faulted) "accounting a tensor")
      (check-exn (disabled "accounting a tensor") (lambda () (ones 2 2)))))

  (test-case "clearing the latch lets native calls through again"
    (check-false (native-faulted))
    (check-equal? (call-each) passed-through)
    (check-equal? (tensor-shape (ones 2 2)) '(2 2))))
