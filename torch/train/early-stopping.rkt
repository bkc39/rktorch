#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in racket/list index-of)
         (only-in racket/match == match match-define struct*)
         (only-in threading ~>)
         (only-in "private/checkpoint-names.rkt" python-repr)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/epoch-end.rkt" at-train-epoch-end?)
         (only-in "private/float32.rkt" rounding-of)
         (only-in "private/state.rkt" run-entry)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "run.rkt" request-stop! run-epoch run-metric run-metrics run-stage)
         (only-in "trainer.rkt"
                  define-callback define-hook define-init define-reader define-state-key run))

(define-logger rktorch-train)

(define reasons '(#f stopping-threshold divergence-threshold patience-exhausted non-finite))

(define-named-contract stop-reason/c (apply or/c reasons))

(struct criteria (monitor min-delta verbose? mode strict? check-finite? stopping divergence
                          on-epoch-end))

(struct standing (best wait patience stopped-epoch reason message))

(define (worst mode)
  (if (eq? mode 'min) +inf.0 -inf.0))

(define (state-key-of c)
  (string-append "EarlyStopping"
                 (python-repr (list (cons "monitor" (criteria-monitor c))
                                    (cons "mode" (criteria-mode c))))))

(define (three-places v)
  (if (rational? v) (real->decimal-string v 3) (python-repr v)))

(define (repr v)
  (python-repr (if (exact-integer? v) v (real->double-flonum v))))

(define (verdict c s v)
  (match-define (struct* criteria ([monitor monitor] [min-delta min-delta] [mode mode]
                                   [check-finite? check-finite?] [stopping stopping]
                                   [divergence divergence]))
    c)
  (match-define (struct* standing ([best best] [wait wait] [patience patience])) s)
  (define rounded (rounding-of v))
  (define-values (better? toward past before)
    (if (eq? mode 'min) (values < + "<" ">") (values > - ">" "<")))
  (define (stop reason message #:wait [wait wait])
    (values (struct-copy standing s
                         [wait wait]
                         [reason reason]
                         [message (string-append message " Signaling Trainer to stop.")])
            #t))
  (cond
    [(and check-finite? (not (rational? v)))
     (stop 'non-finite
           (format "Monitored metric ~a = ~a is not finite. Previous best value was ~a."
                   monitor (repr v) (three-places best)))]
    [(and stopping (better? v (rounded stopping)))
     (stop 'stopping-threshold
           (format "Stopping threshold reached: ~a = ~a ~a ~a."
                   monitor (repr v) past (repr stopping)))]
    [(and divergence (better? (rounded divergence) v))
     (stop 'divergence-threshold
           (format "Divergence threshold reached: ~a = ~a ~a ~a."
                   monitor (repr v) before (repr divergence)))]
    [(better? (~> min-delta rounded (toward v _) rounded) best)
     (values (struct-copy standing s [best v] [wait 0]) #f)]
    [(>= (add1 wait) patience)
     (stop 'patience-exhausted
           #:wait (add1 wait)
           (format "Monitored metric ~a did not improve in the last ~a records. Best score: ~a."
                   monitor (add1 wait) (three-places best)))]
    [else (values (struct-copy standing s [wait (add1 wait)]) #f)]))

(define (missing-monitor! c r)
  (define monitor (criteria-monitor c))
  (define logged (~> (run-metrics r) hash-keys (sort symbol<?)))
  (define message
    (format "the #:monitor key is not among the logged metrics; did the trainer log! '~a?" monitor))
  (cond
    [(criteria-strict? c)
     (raise-arguments-error 'early-stopping message
                            "key" monitor
                            "logged metrics" logged)]
    [(criteria-verbose? c)
     (warn-train! (format "early-stopping: ~a\n  logged metrics: ~s" message logged))]
    [else (void)]))

(define (report! c before after stop?)
  (match-define (struct* criteria ([monitor monitor] [min-delta min-delta] [verbose? verbose?])) c)
  (match-define (struct* standing ([best best] [message message])) after)
  (define previous (standing-best before))
  (cond
    [(not verbose?) (void)]
    [stop? (log-rktorch-train-info "early-stopping: ~a" message)]
    [(= best previous) (void)]
    [(rational? previous)
     (log-rktorch-train-info
      "early-stopping: ~a improved by ~a, #:min-delta is ~a; the best score is now ~a"
      monitor (~> (- best previous) abs three-places) min-delta (three-places best))]
    [else
     (log-rktorch-train-info "early-stopping: the first ~a is ~a" monitor (three-places best))]))

(define (judged c s r v)
  (define-values (next stop?) (verdict c s v))
  (report! c s next stop?)
  (cond
    [stop?
     (request-stop! r)
     (struct-copy standing next [stopped-epoch (run-epoch r)])]
    [else next]))

(define (checked c s r)
  (match (run-metric r (criteria-monitor c))
    [#f
     (missing-monitor! c r)
     s]
    [v (judged c s r v)]))

(define (state-of s)
  (match-define (standing best wait patience stopped-epoch reason message) s)
  (hash "wait_count" wait
        "stopped_epoch" stopped-epoch
        "best_score" best
        "patience" patience
        "stopping_reason" (index-of reasons reason)
        "stopping_reason_message" message))

(define (restored s state)
  (define given (standing-patience s))
  (define saved (hash-ref state "patience"))
  (unless (= saved given)
    (warn-train!
     (format "early-stopping: the checkpoint's patience, ~a, replaces #:patience ~a" saved given)))
  (standing (hash-ref state "best_score")
            (hash-ref state "wait_count")
            saved
            (hash-ref state "stopped_epoch")
            (list-ref reasons (hash-ref state "stopping_reason" 0))
            (hash-ref state "stopping_reason_message" #f)))

(define-callback early-stopping (config current)
  #:contract
  (->* (symbol?)
       (#:min-delta (and/c rational? (>=/c 0))
        #:patience exact-nonnegative-integer?
        #:verbose? boolean?
        #:mode (or/c 'min 'max)
        #:strict? boolean?
        #:check-finite? boolean?
        #:stopping-threshold (or/c #f rational?)
        #:divergence-threshold (or/c #f rational?)
        #:check-on-train-epoch-end (or/c 'auto boolean?))
       early-stopping?)
  #:kind monitor
  (define-init (monitor
                #:min-delta [min-delta 0.0]
                #:patience [patience 3]
                #:verbose? [verbose? #f]
                #:mode [mode 'min]
                #:strict? [strict? #t]
                #:check-finite? [check-finite? #t]
                #:stopping-threshold [stopping #f]
                #:divergence-threshold [divergence #f]
                #:check-on-train-epoch-end [on-epoch-end 'auto])
    (set! config (criteria monitor min-delta verbose? mode strict? check-finite? stopping divergence
                           on-epoch-end))
    (set! current (standing (worst mode) 0 patience 0 #f #f)))
  (define-state-key (state-key-of config))
  (define-hook (on-train-epoch-end)
    (when (at-train-epoch-end? (criteria-on-epoch-end config) run)
      (set! current (checked config current run))))
  (define-hook (on-validation-end)
    (unless (or (~> (run-entry run) (eq? 'fit) not)
                (eq? (run-stage run) 'sanity-check)
                (at-train-epoch-end? (criteria-on-epoch-end config) run))
      (set! current (checked config current run))))
  (define-hook (state-dict) (state-of current))
  (define-hook (load-state! state) (set! current (restored current state)))
  (define-reader (best-score)
    #:contract (or/c #f flonum?)
    (match (standing-best current)
      [(== (worst (criteria-mode config))) #f]
      [best best]))
  (define-reader (wait-count) #:contract exact-nonnegative-integer? (standing-wait current))
  (define-reader (stopped-epoch)
    #:contract (or/c #f exact-nonnegative-integer?)
    (and (standing-reason current) (standing-stopped-epoch current)))
  (define-reader (reason) #:contract stop-reason/c (standing-reason current))
  (define-reader (message) #:contract (or/c #f string?) (standing-message current)))
