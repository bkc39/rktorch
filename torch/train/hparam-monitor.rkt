#lang racket/base

(require (only-in racket/contract/base ->* listof or/c)
         (only-in racket/dict in-dict)
         (only-in racket/flonum flsingle)
         (only-in racket/match match-define struct*)
         (only-in threading ~>)
         (only-in "../nn/optim.rkt" adam? has-hyperparameter? param-group-count)
         (only-in "../nn/optim-hyperparameters.rkt" param-group-ref)
         (only-in "logging.rkt" logger-log-metrics!)
         (only-in "optimization.rkt" trainer-hparams)
         (only-in "private/optimizer-names.rkt" named-optimizer named-optimizers)
         (only-in "private/state.rkt" run-batches-stepped run-loggers)
         (only-in "private/types.rkt" trainer-hparam-names)
         (only-in "run.rkt" interval/c run-trainer)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init log! run))

(struct entry (key value interval))

(define (rate-sources opt momentum? weight-decay?)
  (filter values
          (list '("" . lr)
                (and momentum? (cons "-momentum" (if (adam? opt) 'beta1 'momentum)))
                (and weight-decay? '("-weight_decay" . weight-decay)))))

(define (rate-entries named momentum? weight-decay?)
  (match-define (struct* named-optimizer ([name name] [optimizer opt] [interval interval])) named)
  (define groups (if (has-hyperparameter? opt 'lr) (param-group-count opt) 0))
  (for*/list ([i (in-range groups)]
              [(suffix hyperparameter) (in-dict (rate-sources opt momentum? weight-decay?))])
    (define group (if (= groups 1) "" (format "/pg~a" (add1 i))))
    (entry (string->symbol (string-append "lr-" name group suffix))
           (param-group-ref opt i hyperparameter)
           interval)))

(define (hparam-entries tr names)
  (for/list ([(name value) (in-hash (trainer-hparams tr))]
             #:when (or (eq? names 'all) (memq name names)))
    (~> (format "hparam/~a" name) string->symbol (entry value #f))))

(define (check-hparams! tr names)
  (define known (trainer-hparam-names tr))
  (define unknown (and (pair? names) (findf (lambda (name) (not (memq name known))) names)))
  (when unknown
    (raise-arguments-error 'hparam-monitor
                           "the trainer has no define-hparams field of this name"
                           "name" unknown "hparams" known)))

(define (write-row! r entries)
  (define row
    (for/hasheq ([e (in-list entries)])
      (values (entry-key e) (~> e entry-value real->double-flonum flsingle))))
  (unless (hash-empty? row)
    (for ([l (in-list (run-loggers r))])
      (logger-log-metrics! l row (run-batches-stepped r)))))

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
    (set! hparams names))
  (define-hook (on-fit-start)
    (check-hparams! (run-trainer run) hparams))
  (define-hook (on-train-epoch-start)
    (define entries (entries-at 'epoch run interval momentum? weight-decay? hparams))
    (write-row! run entries)
    (for ([e (in-list entries)]
          #:when (eq? 'epoch (or interval (entry-interval e))))
      (log! (entry-key e) (entry-value e) #:logger? #f)))
  (define-hook (on-train-batch-start . _batch)
    (for ([e (in-list (entries-at 'step run interval momentum? weight-decay? hparams))])
      (log! (entry-key e) (entry-value e)))))

(define (entries-at moment r interval momentum? weight-decay? hparams)
  (define (due? e)
    (memq (or interval (entry-interval e)) (list #f moment)))
  (define rates
    (for*/list ([named (in-list (named-optimizers r))]
                [e (in-list (rate-entries named momentum? weight-decay?))])
      e))
  (filter due? (append rates (hparam-entries (run-trainer r) hparams))))
