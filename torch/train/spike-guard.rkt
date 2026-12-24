#lang racket/base

(require (only-in racket/contract/base -> ->* >=/c and/c list/c listof or/c)
         (only-in racket/list take-right)
         (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in "../foreign/raw/fault.rkt" native-fault?)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "checkpoint.rkt" save-checkpoint!)
         (only-in "private/averaging.rkt" training-weights)
         (only-in "private/checkpoint-paths.rkt" complete-directory free-path)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/float32.rkt" rounding-of)
         (only-in "private/spike-record.rkt"
                  empty-window replayed-losses window-losses window-record window-with-batch
                  window-with-loss)
         (only-in "private/state.rkt" run-averaging)
         (only-in "private/types.rkt" trainer-automatic? trainer?)
         (only-in "run.rkt"
                  run-accumulate-grad-batches run-batch-index run-epoch run-stepped? run-trainer
                  skip-step!)
         (only-in "trainer.rkt"
                  define-callback define-hook define-init define-reader define-state-key run))

(struct criteria (mode window warmup atol rtol check-finite? limit dirpath))

(struct counts (last-good recent seen consecutive spikes last-record))

(define (mean-of xs rounded)
  (~> xs (foldl (compose1 rounded +) 0.0 _) (/ (length xs)) rounded))

(define (outlier? c k loss)
  (match-define (struct* criteria ([mode mode] [atol atol] [rtol rtol])) c)
  (match-define (struct* counts ([last-good last-good] [recent recent])) k)
  (define no-worse? (if (eq? mode 'min) <= >=))
  (define rounded (rounding-of loss))
  (define mean (mean-of recent rounded))
  (define (size v) (abs (rounded v)))
  (define distance (size (- loss mean)))
  (and (not (no-worse? loss last-good))
       (or (not atol) (>= distance (rounded atol)))
       (or (not rtol) (>= distance (~> rtol rounded (* mean _) size)))))

(define (spike? c k loss)
  (match-define (struct* criteria ([warmup warmup] [check-finite? check-finite?])) c)
  (match-define (struct* counts ([last-good last-good] [seen seen])) k)
  (cond
    [(and check-finite? (not (rational? loss))) #t]
    [(or (not last-good) (< seen warmup)) #f]
    [else (outlier? c k loss)]))

(define (newest xs n)
  (if (> (length xs) n) (take-right xs n) xs))

(define (with-loss c k epoch index loss)
  (define counted (struct-copy counts k [seen (add1 (counts-seen k))]))
  (cond
    [(spike? c k loss)
     (struct-copy counts counted [spikes (cons (list epoch index loss) (counts-spikes k))])]
    [(rational? loss)
     (struct-copy counts counted
                  [last-good loss]
                  [recent (~> k counts-recent (append _ (list loss)) (newest (criteria-window c)))])]
    [else counted]))

(define (with-window c k epoch losses)
  (define judged
    (for/fold ([k k]) ([entry (in-list losses)])
      (match-define (cons index loss) entry)
      (with-loss c k epoch index loss)))
  (define spiked? (> (length (counts-spikes judged)) (length (counts-spikes k))))
  (struct-copy counts judged
               [consecutive (if spiked? (add1 (counts-consecutive k)) 0)]))

(define recorded-spike (make-parameter #f))

(define (recorded c r window losses k spike)
  (match-define (struct* criteria ([dirpath dir])) c)
  (match-define (struct* counts ([consecutive consecutive] [last-record last-record])) k)
  (cond
    [(and dir (= 1 consecutive))
     (define path (write-record! r dir (window-record window r losses) spike))
     (struct-copy counts k [last-record (or path last-record)])]
    [else k]))

(define (survivable? e)
  (and (exn:fail? e) (not (native-fault? e))))

(define (write-record! r dir entry spike)
  (match-define (list epoch index loss) spike)
  (with-handlers ([survivable?
                   (lambda (e)
                     (warn-train!
                      (format "spike-guard: no record of the loss ~a of epoch ~a, batch ~a: ~a"
                              loss epoch index (exn-message e)))
                     #f)])
    (define path
      (free-path r dir (format "spike-epoch=~a-batch=~a" epoch index) #f
                 #:taken #f #:auto-insert? #f #:version-counter? #t))
    (parameterize ([recorded-spike entry])
      (save-checkpoint! r path))
    path))

(define (first-new-spike before after)
  (~> after counts-spikes reverse (list-ref (length (counts-spikes before)))))

(define (report-skip! c k spike)
  (match-define (struct* criteria ([limit limit])) c)
  (match-define (struct* counts ([consecutive consecutive] [last-record last-record])) k)
  (match-define (list epoch index loss) spike)
  (when (and limit (>= consecutive limit))
    (raise-arguments-error 'spike-guard
                           "a loss spiked in #:max-consecutive-skips windows in a row"
                           "windows" consecutive
                           "loss" loss
                           "epoch" epoch
                           "batch index" index
                           "last record written" last-record))
  (warn-train!
   (format "spike-guard: the loss ~a of epoch ~a, batch ~a, is a spike; its window takes no step"
           loss epoch index)))

(define (check-automatic! r)
  (unless (trainer-automatic? (run-trainer r))
    (raise-arguments-error 'spike-guard "the trainer steps by hand; it needs automatic optimization"
                           "trainer" (run-trainer r))))

(define (window-start? r)
  (zero? (modulo (run-batch-index r) (run-accumulate-grad-batches r))))

(define (state-of k)
  (match-define (counts last-good recent seen consecutive spikes last-record) k)
  (hash "last_value" last-good
        "values" recent
        "seen" seen
        "consecutive_skips" consecutive
        "spikes" (reverse spikes)
        "last_record" last-record))

(define (restored state window)
  (match-define (hash* ["last_value" last-good] ["values" recent] ["seen" seen]
                       ["consecutive_skips" consecutive] ["spikes" spikes]
                       ["last_record" last-record])
    state)
  (counts last-good (newest recent window) seen consecutive (reverse spikes) last-record))

(define-callback spike-guard (config open live settled)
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
    (set! config (criteria mode window warmup atol rtol check-finite? limit
                           (and dirpath (complete-directory dirpath))))
    (set! open empty-window)
    (set! live (counts #f '() 0 0 '() #f))
    (set! settled live))
  (define-state-key "SpikeGuard")
  (define-hook (setup stage)
    (when (eq? stage 'fit)
      (set! live (struct-copy counts live [consecutive 0]))))
  (define-hook (on-train-start)
    (check-automatic! run)
    (set! open empty-window)
    (set! settled live))
  (define-hook (on-train-batch-start . batch)
    (when (window-start? run)
      (set! open empty-window))
    (when (criteria-dirpath config)
      (set! open (window-with-batch open run batch))))
  (define-hook (on-before-backward loss)
    (set! open (window-with-loss open run loss)))
  (define-hook (on-before-optimizer-step _opt)
    (define window open)
    (set! open empty-window)
    (match (window-losses window run)
      ['() (set! live (struct-copy counts live [consecutive 0]))]
      [losses
       (define judged (with-window config live (run-epoch run) losses))
       (cond
         [(zero? (counts-consecutive judged)) (set! live judged)]
         [else
          (skip-step! run)
          (define spike (first-new-spike live judged))
          (set! live (recorded config run window (map cdr losses) judged spike))
          (report-skip! config live spike)])]))
  (define-hook (on-train-batch-end _loss _extra . _batch)
    (when (run-stepped? run)
      (set! settled live)))
  (define-hook (on-train-end) (set! open empty-window))
  (define-hook (on-exception _exn) (set! open empty-window))
  (define-hook (on-save-checkpoint tree)
    (define entry (recorded-spike))
    (when entry
      (when (run-averaging run)
        (hash-set! tree "state_dict" (training-weights run)))
      (hash-set! tree "spike" entry)))
  (define-hook (state-dict) (state-of (if (run-stepped? run) live settled)))
  (define-hook (load-state! state)
    (set! open empty-window)
    (set! live (restored state (criteria-window config)))
    (set! settled live))
  (define-reader (spikes)
    #:contract (listof (list/c exact-nonnegative-integer? exact-nonnegative-integer? flonum?))
    (reverse (counts-spikes live)))
  (define-reader (last-record) #:contract (or/c #f string?) (counts-last-record live)))

(define/contract-out (replay-spike trainer path) ;; noqa
  (-> trainer? path-string? (listof flonum?))
  (replayed-losses trainer path))
