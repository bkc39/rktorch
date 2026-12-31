#lang racket/base

(require (only-in racket/contract/base ->* listof or/c)
         (only-in racket/dict in-dict)
         (only-in racket/flonum flsingle)
         (only-in racket/list append-map)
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
         (only-in "trainer.rkt" callback? define-callback define-hook log! run))

(struct entry (key value interval))

(define (rate-sources opt #:momentum? momentum? #:weight-decay? weight-decay?)
  (filter values
          (list '("" . lr)
                (and momentum? (cons "-momentum" (if (adam? opt) 'beta1 'momentum)))
                (and weight-decay? '("-weight_decay" . weight-decay)))))

(define (rate-entries named #:momentum? momentum? #:weight-decay? weight-decay?)
  (match-define (struct* named-optimizer ([name name] [optimizer opt] [interval interval])) named)
  (define groups (if (has-hyperparameter? opt 'lr) (param-group-count opt) 0))
  (for*/list ([i (in-range groups)]
              [(suffix hyperparameter)
               (in-dict (rate-sources opt #:momentum? momentum? #:weight-decay? weight-decay?))])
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

(define-callback (hparam-monitor #:logging-interval [interval #f]
                                 #:log-momentum? [momentum? #f]
                                 #:log-weight-decay? [weight-decay? #f]
                                 #:hparams [hparams 'all])
  #:contract
  (->* ()
       (#:logging-interval (or/c #f interval/c)
        #:log-momentum? boolean?
        #:log-weight-decay? boolean?
        #:hparams (or/c 'all (listof symbol?)))
       callback?)
  #:kind plain
  (define (interval-of e)
    (or interval (entry-interval e)))
  (define (entries-at moment)
    (define rates
      (append-map (lambda (named)
                    (rate-entries named #:momentum? momentum? #:weight-decay? weight-decay?))
                  (named-optimizers run)))
    (filter (lambda (e) (memq (interval-of e) (list #f moment)))
            (append rates (hparam-entries (run-trainer run) hparams))))
  (define-hook (on-fit-start)
    (check-hparams! (run-trainer run) hparams))
  (define-hook (on-train-epoch-start)
    (define entries (entries-at 'epoch))
    (write-row! run entries)
    (for ([e (in-list entries)] #:when (eq? 'epoch (interval-of e)))
      (log! (entry-key e) (entry-value e) #:logger? #f)))
  (define-hook (on-train-batch-start . _batch)
    (for ([e (in-list (entries-at 'step))])
      (log! (entry-key e) (entry-value e)))))
