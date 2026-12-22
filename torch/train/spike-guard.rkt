#lang racket/base

(require (only-in racket/contract/base -> ->* >=/c and/c list/c listof or/c)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/types.rkt" trainer?)
         (only-in "trainer.rkt" define-callback define-init define-reader define-state-key))

(define-callback spike-guard (config)
  #:contract
  (->* ()
       (#:mode (or/c 'min 'max)
        #:window exact-positive-integer?
        #:warmup exact-nonnegative-integer?
        #:atol (or/c #f (and/c rational? (>=/c 0)))
        #:rtol (or/c #f (and/c rational? (>=/c 0)))
        #:check-finite? boolean?
        #:max-consecutive-skips (or/c #f exact-positive-integer?)
        #:dirpath (or/c #f path-string?))
       spike-guard?)
  #:kind plain
  (define-init (#:mode [mode 'min]
                #:window [window 10]
                #:warmup [warmup 1]
                #:atol [atol #f]
                #:rtol [rtol 2.0]
                #:check-finite? [check-finite? #t]
                #:max-consecutive-skips [limit 10]
                #:dirpath [dirpath #f])
    (set! config (list mode window warmup atol rtol check-finite? limit dirpath)))
  (define-state-key "SpikeGuard")
  (define-reader (spikes)
    #:contract (listof (list/c exact-nonnegative-integer? exact-nonnegative-integer? flonum?))
    '())
  (define-reader (last-record) #:contract (or/c #f string?) #f))

(define/contract-out (replay-spike _trainer _path) ;; noqa
  (-> trainer? path-string? (listof flonum?))
  '())

(module+ private
  (provide host-read-hook))

(define host-read-hook (make-parameter void))
