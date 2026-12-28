#lang racket/base

(require (only-in rackunit define-check fail-check with-check-info)
         (only-in "diagnostic.rkt" diagnostic)
         (only-in "native-heap.rkt" small-block-bytes)
         (only-in "race-harness.rkt" settle!))

(provide check-nothing-stays)

(define-check (check-nothing-stays calls byte-limit thunk)
  (thunk)
  (settle!)
  (define entries (diagnostic 'ledger-entries))
  (define native (small-block-bytes))
  (define collections (diagnostic 'pressure-collections))
  (for ([_ (in-range calls)]) (thunk))
  (define collected (- (diagnostic 'pressure-collections) collections))
  (settle!)
  (define grown (if native (- (small-block-bytes) native) 0))
  (with-check-info (['pressure-collections collected]
                    ['ledger-entries (- (diagnostic 'ledger-entries) entries)]
                    ['native-bytes grown])
    (unless (and (= entries (diagnostic 'ledger-entries)) (< grown byte-limit))
      (fail-check))))
