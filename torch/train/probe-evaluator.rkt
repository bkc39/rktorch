#lang racket/base

(require (only-in racket/contract/base
                  ->* >/c >=/c and/c listof non-empty-listof or/c procedure-arity-includes/c)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in "../data/dataset.rkt" dataset?)
         (only-in "../foreign.rkt" / dtype flatten length seed/c to-dtype)
         (only-in "../foreign/raw/regions.rkt" with-cleanup)
         (only-in "private/dispatch.rkt" warn-train!)
         (only-in "private/precision.rkt" call-in-precision)
         (only-in "private/restore.rkt" restore-rng-bundle! rng-bundle)
         (only-in "private/state.rkt" epoch-schedule-train-count run-schedule run-stop?)
         (only-in "private/types.rkt" callback? define-named-contract trainer-defines?)
         (only-in "probe.rkt"
                  knn-accuracy linear-probe linear-probe-weight-decay probe-accuracy probe-dataset
                  probe-pool/c probe-split)
         (only-in "run.rkt"
                  run-accumulate-grad-batches run-device run-epoch run-estimated-stepping-batches
                  run-global-step run-trainer)
         (only-in "trainer.rkt"
                  define-callback define-hook define-init define-state-key log! run))

(define (distinct? vs)
  (not (check-duplicates vs)))

(define-named-contract probe-floors/c
  (~> (or/c 'random-init 'pixels) listof (and/c distinct?)))

(struct protocol (dataset forward pool batch-size classes per-class split-seed weight-decays
                  max-iter k temperature))

(define (apply-trainer tr images)
  (tr images))

(define (check-forward! p tr)
  (unless (or (protocol-forward p) (trainer-defines? tr 'define-forward))
    (raise-arguments-error 'probe-evaluator
                           "the trainer has no define-forward, so #:forward is needed"
                           "trainer" tr)))

(define (pixels _tr images)
  (define x (to-dtype images 'float32))
  (flatten (if (eq? (dtype images) 'uint8) (/ x 255) x) 1))

(define (pixel-protocol p)
  (struct-copy protocol p [forward pixels] [pool #f]))

(define (check-neighbours! k fit)
  (define n (length fit))
  (unless (< k n)
    (raise-arguments-error 'probe-evaluator "#:k is not below the fit split's rows"
                           "k" k
                           "fit rows" n)))

(define (scores p r)
  (match-define (struct* protocol ([dataset dataset] [forward forward] [pool pool]
                                   [batch-size batch-size] [classes classes]
                                   [per-class per-class] [split-seed split-seed]
                                   [weight-decays weight-decays] [max-iter max-iter]
                                   [k k] [temperature temperature]))
    p)
  (define tr (run-trainer r))
  (define encoder (or forward apply-trainer))
  (define (encode images)
    (call-in-precision r (lambda () (encoder tr images))))
  (define-values (fit select)
    (~> (probe-dataset tr dataset #:forward encode #:pool pool #:batch-size batch-size
                       #:classes classes)
        (probe-split #:select-per-class per-class #:seed split-seed)))
  (check-neighbours! k fit)
  (define probe (linear-probe fit select #:weight-decays weight-decays #:max-iter max-iter))
  (hasheq 'train-acc (probe-accuracy probe fit)
          'val-acc (probe-accuracy probe select)
          'knn-train-acc (knn-accuracy fit #:k k #:temperature temperature)
          'knn-val-acc (knn-accuracy fit select #:k k #:temperature temperature)
          'weight-decay (linear-probe-weight-decay probe)))

(define (scores-keeping-rng p r)
  (define device (run-device r))
  (define before (rng-bundle device))
  (with-cleanup (scores p r)
    #:finally (restore-rng-bundle! before device)))

(define (floor-scores p r floor)
  (~> (match floor
        ['random-init p]
        ['pixels (pixel-protocol p)])
      (scores-keeping-rng r)
      (hash-remove 'weight-decay)))

(define (gaps found held floors)
  (for*/hasheq ([floor (in-list floors)]
                #:when (hash-has-key? held floor)
                [key (in-list '(val-acc knn-val-acc))])
    (values (string->symbol (format "~a-over-~a" key floor))
            (- (hash-ref found key) (hash-ref (hash-ref held floor) key)))))

(define (measurable-floors missing r)
  (cond
    [(and (memq 'random-init missing) (positive? (run-global-step r)))
     (warn-train! (format (string-append "probe-evaluator: the checkpoint holds no random-init"
                                         " floor and the fit is at global step ~a, so random-init"
                                         " and the gaps over it are not logged")
                          (run-global-step r)))
     (remq 'random-init missing)]
    [else missing]))

(define (steps-per-epoch r)
  (ceiling (/ (epoch-schedule-train-count (run-schedule r)) (run-accumulate-grad-batches r))))

(define (last-epoch? r epoch-steps)
  (define estimate (run-estimated-stepping-batches r))
  (or (run-stop? r)
      (>= (run-global-step r) estimate)
      (~> (run-epoch r) add1 (* epoch-steps) (>= estimate))))

(define-callback probe-evaluator (settings every floors prefix held epoch-steps)
  #:contract (->* (dataset?)
                  (#:forward (or/c #f (procedure-arity-includes/c 2))
                   #:pool probe-pool/c
                   #:batch-size exact-positive-integer?
                   #:classes (or/c #f exact-positive-integer?)
                   #:select-per-class exact-positive-integer?
                   #:split-seed seed/c
                   #:weight-decays (non-empty-listof (>=/c 0))
                   #:max-iter exact-positive-integer?
                   #:k exact-positive-integer?
                   #:temperature (>/c 0)
                   #:every-n-epochs exact-positive-integer?
                   #:floors probe-floors/c
                   #:name symbol?)
                  callback?)
  #:kind plain
  (define-init (dataset
                #:forward [forward #f]
                #:pool [pool 'cls]
                #:batch-size [batch-size 1024]
                #:classes [classes #f]
                #:select-per-class [per-class 500]
                #:split-seed [split-seed 0]
                #:weight-decays [weight-decays '(1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1)]
                #:max-iter [max-iter 1000]
                #:k [k 20]
                #:temperature [temperature 0.07]
                #:every-n-epochs [every-n-epochs 1]
                #:floors [wanted '(random-init pixels)]
                #:name [name 'probe])
    (set! settings (protocol dataset forward pool batch-size classes per-class split-seed
                             weight-decays max-iter k temperature))
    (set! every every-n-epochs)
    (set! floors wanted)
    (set! prefix name)
    (set! held (hasheq))
    (set! epoch-steps #f))
  (define-state-key (format "probe-evaluator/~a" prefix))
  (define-hook (setup stage)
    (when (eq? stage 'fit)
      (check-forward! settings (run-trainer run))
      (set! held (hasheq))))
  (define-hook (on-train-start)
    (set! epoch-steps (steps-per-epoch run))
    (for ([floor (in-list (~> (hash-keys held) (remq* floors) (measurable-floors run)))])
      (define found (floor-scores settings run floor))
      (set! held (hash-set held floor found))
      (for ([(key v) (in-hash found)])
        (~> (format "~a/~a/~a" prefix floor key) string->symbol (log! v)))))
  (define-hook (on-train-epoch-end)
    (when (or (~> (run-epoch run) add1 (modulo every) zero?) (last-epoch? run epoch-steps))
      (define found (scores-keeping-rng settings run))
      (for* ([metrics (in-list (list found (gaps found held floors)))]
             [(key v) (in-hash metrics)])
        (~> (format "~a/~a" prefix key) string->symbol (log! v)))))
  (define-hook (state-dict) held)
  (define-hook (load-state! state) (set! held state)))
