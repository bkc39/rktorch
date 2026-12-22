#lang racket/base

(require (only-in racket/contract/base ->* listof or/c)
         (only-in "run.rkt" interval/c)
         (only-in "trainer.rkt" callback? define-callback define-init))

(define-callback hparam-monitor (interval momentum? weight-decay? hparams)
  #:contract
  (->* ()
       (#:logging-interval (or/c #f interval/c)
        #:log-momentum? boolean?
        #:log-weight-decay? boolean?
        #:hparams (or/c 'all (listof symbol?)))
       callback?)
  #:kind plain
  (define-init (#:logging-interval [every #f] #:log-momentum? [log-momentum? #f]
                #:log-weight-decay? [log-weight-decay? #f] #:hparams [names 'all])
    (set! interval every)
    (set! momentum? log-momentum?)
    (set! weight-decay? log-weight-decay?)
    (set! hparams names)))
