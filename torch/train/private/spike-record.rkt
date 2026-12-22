#lang racket/base

(require (only-in racket/function curry)
         (only-in racket/list filter-map)
         (only-in racket/match match match* match-define)
         (only-in threading ~>)
         (only-in "../../foreign.rkt"
                  * / cat copy! current-generator detach device dtype item ones reshape shape
                  tensor->list to-dtype with-no-grad)
         (only-in "../../nn/grad-scaler.rkt" grad-scaler-scale-loss)
         (only-in "../../nn/layer.rkt" named-buffers)
         (only-in "../run.rkt"
                  run-accumulate-grad-batches run-batch-index run-device run-epoch
                  run-estimated-stepping-batches run-global-step run-grad-scaler run-max-epochs
                  run-max-steps run-precision run-trainer)
         (only-in "copy.rkt" copy-of)
         (only-in "dispatch.rkt" call-trainer/values moved note-batch-size! trainer-device)
         (only-in "format.rkt" call-with-checkpoint-file)
         (only-in "precision.rkt" call-in-precision)
         (only-in "restore.rkt" restore-rng-bundle! rng-bundle saved-generator)
         (only-in "state.rkt"
                  epoch-schedule fresh-run set-run-accumulate! set-run-batch-index!
                  set-run-current-stage! set-run-finished?! set-run-precision! set-run-schedule!
                  set-run-step-pending?! set-run-stepping-batches! set-run-train-batch-index!))

(provide empty-window
         replayed-losses
         window-losses
         window-record
         window-with-batch
         window-with-loss)

(struct window (scaled-losses batches buffers))

(struct seen-loss (index scaled))

(struct seen-batch (index values rng))

(define empty-window (window '() '() #f))

(define (window-with-loss w r scaled)
  (define seen (seen-loss (run-batch-index r) (detach scaled)))
  (struct-copy window w [scaled-losses (cons seen (window-scaled-losses w))]))

(define (buffer-copies tr)
  (for/hash ([entry (in-list (named-buffers tr))])
    (match-define (cons name t) entry)
    (values name (copy-of t))))

(define (window-with-batch w r batch)
  (define buffers (or (window-buffers w) (buffer-copies (run-trainer r))))
  (define seen (seen-batch (run-batch-index r) batch (rng-bundle (run-device r))))
  (window (window-scaled-losses w) (cons seen (window-batches w)) buffers))

(define (widened t)
  (define flat (reshape t -1))
  (if (eq? (dtype t) 'float64) flat (to-dtype flat 'float32)))

(define (host-losses scaled accumulate [scaler #f])
  (match* (scaled accumulate scaler)
    [((list loss) 1 #f) (list (item loss))]
    [(_ _ _)
     (define all (cat (map widened scaled)))
     (define shares
       (if scaler
           (/ all (grad-scaler-scale-loss scaler (ones 1 #:device (device all))))
           all))
     (~> shares (* accumulate) tensor->list)]))

(define (window-losses w r)
  (match (reverse (window-scaled-losses w))
    ['() '()]
    [(list (seen-loss indices scaled) ...)
     (map cons
          indices
          (host-losses scaled (run-accumulate-grad-batches r) (run-grad-scaler r)))]))

(define (window-record w r losses)
  (match-define (list (seen-batch indices batches bundles) ...) (reverse (window-batches w)))
  (hash "losses" losses
        "batches" batches
        "batch_indices" indices
        "rng" bundles
        "buffers" (window-buffers w)
        "precision" (run-precision r)
        "epoch" (run-epoch r)
        "global_step" (run-global-step r)
        "accumulate" (run-accumulate-grad-batches r)
        "max_epochs" (run-max-epochs r)
        "max_steps" (run-max-steps r)
        "estimated_stepping_batches" (run-estimated-stepping-batches r)))

(define (recorded-spike path)
  (define tree
    (call-with-checkpoint-file 'replay-spike path (lambda (read-tree) (read-tree '("spike")))))
  (or (hash-ref tree "spike" #f)
      (raise-arguments-error 'replay-spike
                             "the checkpoint has no \"spike\" entry, so spike-guard did not write it"
                             "path" path)))

(define (named-shape entry)
  (match-define (cons name t) entry)
  (cons name (shape t)))

(define (named-shapes entries)
  (~> entries (map named-shape _) (sort string<? #:key car)))

(define (check-buffers! tr buffers path)
  (define own (~> tr named-buffers named-shapes))
  (define recorded (~> buffers hash->list named-shapes))
  (unless (equal? own recorded)
    (raise-arguments-error 'replay-spike "the trainer's buffers are not the recorded trainer's"
                           "trainer's buffers" own
                           "recorded buffers" recorded
                           "path" path)))

(define (load-buffers! tr buffers)
  (with-no-grad
    (for ([entry (in-list (named-buffers tr))])
      (match-define (cons name t) entry)
      (copy! t (hash-ref buffers name)))))

(define (replay-run tr spike)
  (match-define (hash* ["epoch" epoch] ["global_step" global-step] ["accumulate" accumulate]
                       ["precision" precision] ["estimated_stepping_batches" stepping-batches]
                       ["max_epochs" max-epochs] ["max_steps" max-steps])
    spike)
  (define r
    (fresh-run tr 'fit (trainer-device tr) #:epoch epoch #:global-step global-step))
  (set-run-current-stage! r 'train)
  (set-run-accumulate! r accumulate)
  (set-run-precision! r precision)
  (set-run-stepping-batches! r stepping-batches)
  (set-run-schedule! r (epoch-schedule #f #f #f #f max-epochs max-steps))
  (set-run-step-pending?! r #t)
  r)

(define (replay-batch! r index recorded bundle)
  (define batch (moved recorded (run-device r)))
  (set-run-batch-index! r index)
  (set-run-train-batch-index! r index)
  (note-batch-size! r batch)
  (parameterize ([current-generator (saved-generator bundle)])
    (restore-rng-bundle! bundle (run-device r))
    (match-define (list loss _ ...)
      (call-in-precision r (lambda () (call-trainer/values r 'training-step batch))))
    (and loss (~> loss (/ (run-accumulate-grad-batches r)) detach))))

(define (call-with-buffers-and-rng-kept r buffers thunk)
  (define tr (run-trainer r))
  (define here (run-device r))
  (define ambient (rng-bundle here))
  (dynamic-wind (lambda () (load-buffers! tr buffers))
                thunk
                (lambda ()
                  (load-buffers! tr buffers)
                  (restore-rng-bundle! ambient here)
                  (set-run-finished?! r #t))))

(define (replayed-losses tr path)
  (define spike (recorded-spike path))
  (match-define (hash* ["batches" batches] ["batch_indices" indices] ["rng" bundles]
                       ["buffers" buffers])
    spike)
  (check-buffers! tr buffers path)
  (define r (replay-run tr spike))
  (define scaled
    (call-with-buffers-and-rng-kept
     r buffers
     (lambda () (filter-map (curry replay-batch! r) indices batches bundles))))
  (host-losses scaled (run-accumulate-grad-batches r)))
