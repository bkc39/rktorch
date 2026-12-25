#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    * + copy! cpu-device cuda-device current-generator generator-state has-grad?
                    make-generator manual-seed! mean randn rng-state sum with-no-grad zeros)
           (only-in "../nn.rkt"
                    BatchNorm1d Buffer Dropout Linear Sequential grad-scaler
                    grad-scaler-state-dict mse-loss named-buffers parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/state.rkt" set-run-grad-scaler!)
           (only-in "private/checkpoint-kit.rkt" Small)
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/spike-world.rkt" spike-entry)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/within.rkt" bounded-test))

  (define epochs 2)
  (define batches 6)
  (define spike-at '(1 4))

  (define-trainer Spiky (net drift factor failing?)
    (define-init (#:factor [by 100.0] #:failing? [raises? #f] #:width [width 8])
      (set! net
            (Sequential (Linear 2 width) (BatchNorm1d width) (Dropout #:p 0.5) (Linear width 1)))
      (set! drift (Buffer (zeros 1)))
      (set! factor by)
      (set! failing? raises?))
    (define-optimizers (sgd (parameters net) #:lr 0.01))
    (define-training-step (x y)
      (define drawn (random 100))
      (when failing?
        (error 'training-step "planned failure"))
      (define counted
        (/ (+ (run-epoch run) (run-global-step run) (run-batch-index run) (run-max-epochs run)
              (or (run-max-steps run) 0) (run-estimated-stepping-batches run)
              (run-accumulate-grad-batches run) drawn)
           64.0))
      (define loss
        (~> (net x) (mse-loss y) (+ (sum drift)) (+ counted)
            (* (if (equal? (list (run-epoch run) (run-batch-index run)) spike-at) factor 1.0))))
      (with-no-grad (copy! drift (+ (* 0.5 drift) (mean x))))
      (log! 'loss loss)
      loss))

  (define (spiky-loader)
    (define g (make-generator 7))
    (define (rows . dims) (apply randn dims #:generator g))
    (dataloader (tensor-dataset (rows (* 4 batches) 2) (rows (* 4 batches) 1)) #:batch-size 4
                #:shuffle? #t))

  (define (watcher seen scaler)
    (lambda-callback #:on-train-batch-end
                     (lambda (r . _) (set-box! seen (cons (run-metric r 'loss) (unbox seen))))
                     #:on-fit-end
                     (lambda (r) (set-box! scaler (scaler-state r)))))

  (define (scaler-state r)
    (define s (run-grad-scaler r))
    (and s (grad-scaler-state-dict s)))

  (define (fit-spiky dir #:accumulate [a 1] #:factor [factor 100.0] #:device [device (cpu-device)]
                     #:precision [precision '32-true] #:callbacks [callbacks '()]
                     #:seen [seen (box '())] #:scaler [scaler (box #f)])
    (define guard (spike-guard #:dirpath dir))
    (manual-seed! 0)
    (random-seed 0)
    (void (fit (Spiky #:factor factor) (spiky-loader) #:max-epochs epochs #:max-steps 100
               #:logger #f #:accumulate-grad-batches a #:device device #:precision precision
               #:callbacks (append callbacks (list guard (watcher seen scaler)))))
    (check-equal? (length (spike-guard-spikes guard)) 1)
    (spike-guard-last-record guard))

  (define (recorded path) (hash-ref (spike-entry path) "losses"))

  (define (replayed path #:device [device #f])
    (replay-spike (load-from-checkpoint Spiky path #:device device) path))

  (bounded-test "T4a-L23: a recorded spike replays to the same losses"
    (for ([a (in-list '(1 3))])
      (with-temporary-directory (dir #:template "spike-~a")
        (define path (fit-spiky dir #:accumulate a))
        (for ([seed (in-list '(0 999))])
          (manual-seed! seed)
          (random-seed seed)
          (check-equal? (length (recorded path)) a)
          (check-equal? (replayed path) (recorded path) (format "accumulating ~a" a))))))

  (bounded-test "a record beside ema-weight-averaging replays, on the training weights"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define path (fit-spiky dir #:callbacks (list (ema-weight-averaging #:decay 0.5))))
      (check-equal? (replayed path) (recorded path))))

  (bounded-test "T4a-L23: the recorded losses are those the step returned"
    (with-temporary-directory (dir #:template "seen-~a")
      (define seen (box '()))
      (define path (fit-spiky dir #:accumulate 2 #:seen seen))
      (match-define (list second first _ ...) (unbox seen))
      (check-equal? (recorded path) (list first second))))

  (bounded-test "T4a-L23: a record replays whatever generator is current here or was there"
    (for* ([then (in-list (list #f (make-generator 5)))]
           [now (in-list (list #f (make-generator 6)))])
      (with-temporary-directory (dir #:template "generator-~a")
        (define path
          (parameterize ([current-generator then])
            (fit-spiky dir)))
        (parameterize ([current-generator now])
          (define tr (load-from-checkpoint Spiky path))
          (define before (and now (host-bytes (generator-state now))))
          (check-equal? (replay-spike tr path) (recorded path) (format "~a, then ~a" then now))
          (check-equal? (and now (host-bytes (generator-state now))) before)))))

  (define (random-state)
    (list (host-bytes (rng-state))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (bounded-test "T4a-L24: a replay changes nothing but the buffers, which it leaves as recorded"
    (with-temporary-directory (dir #:template "untouched-~a")
      (define path (fit-spiky dir #:accumulate 3))
      (define tr (load-from-checkpoint Spiky path))
      (define (weights) (map host-bytes (parameters tr)))
      (define before (list (weights) (random-state)))
      (void (replay-spike tr path))
      (check-equal? (list (weights) (random-state)) before)
      (check-false (ormap has-grad? (parameters tr)))
      (check-equal? (comparable (named-buffers tr))
                    (for/list ([entry (in-list (named-buffers tr))])
                      (match-define (cons name _) entry)
                      (cons name (~> path spike-entry (hash-ref "buffers") (hash-ref name)
                                     host-bytes))))))

  (bounded-test "a replay whose step raises puts the random state back"
    (with-temporary-directory (dir #:template "raising-~a")
      (define path (fit-spiky dir))
      (define tr (load-from-checkpoint Spiky path #:init-args (hasheq 'raises? #t)))
      (define before (random-state))
      (check-exn #rx"planned failure" (lambda () (replay-spike tr path)))
      (check-equal? (random-state) before)))

  (test-case "a checkpoint that is not a record, or of another trainer, is refused by name"
    (with-temporary-directory (dir #:template "refused-~a")
      (define path (build-path dir "plain.ckpt"))
      (define record (fit-spiky dir))
      (void (fit (Small) (spiky-loader) #:max-epochs 1 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-end (lambda (r) (save-checkpoint! r path))))))
      (check-exn #rx"^replay-spike: .*spike" (lambda () (replay-spike (Small) path)))
      (check-exn #rx"^replay-spike: .*buffers" (lambda () (replay-spike (Small) record)))
      (check-exn #rx"^replay-spike: .*trainer's buffers: [^\n]*running-mean\" 16"
                 (lambda () (replay-spike (Spiky #:width 16) record)))))

  (define (windows-stepped a)
    (~> (* epochs batches) (/ a) sub1))

  (define (check-scale-kept state a)
    (check-equal? (hash-ref state "scale") 65536.0)
    (check-equal? (hash-ref state "_growth_tracker") (windows-stepped a)))

  (bounded-test "T4a-L30 on the CPU: a grad scaler's factor is not in the losses, nor its scale moved"
    (for* ([a (in-list '(1 3))]
           [factor (in-list '(100.0 +inf.0))])
      (with-temporary-directory (dir #:template "scaled-~a")
        (define scaler (box #f))
        (define scaling
          (lambda-callback #:on-fit-start
                           (lambda (r) (set-run-grad-scaler! r (grad-scaler #:device 'cpu)))))
        (define path
          (fit-spiky dir #:accumulate a #:factor factor #:callbacks (list scaling)
                     #:scaler scaler))
        (check-equal? (replayed path) (recorded path) (format "accumulating ~a, ~a" a factor))
        (check-scale-kept (unbox scaler) a))))

  (define-trainer Packed (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.01))
    (define-hook (on-after-batch-transfer x y) (hash 'inputs (list x) 'target y))
    (define-training-step (batch)
      (~> batch (hash-ref 'inputs) car net (mse-loss (hash-ref batch 'target))
          (* (if (= 2 (run-batch-index run)) 100.0 1.0)))))

  (define (check-packed-replay device)
    (with-temporary-directory (dir #:template "packed-~a")
      (define guard (spike-guard #:dirpath dir #:rtol 5.0))
      (manual-seed! 0)
      (void (fit (Packed) (spiky-loader) #:max-epochs 1 #:logger #f #:device device
                 #:callbacks (list guard)))
      (define path (spike-guard-last-record guard))
      (check-equal? (replay-spike (load-from-checkpoint Packed path #:device device) path)
                    (recorded path))))

  (bounded-test "a batch packed into a hash replays"
    (check-packed-replay (cpu-device)))

  (bounded-switches-test "on CUDA a batch packed into a hash replays"
    #:seconds 120 #:on-cuda
    (check-packed-replay (cuda-device)))

  (bounded-switches-test "T4a-L30: on CUDA a record replays, and a skip leaves 16-mixed's scale"
    #:seconds 300 #:on-cuda
    (for* ([a (in-list '(1 3))]
           [factor (in-list '(100.0 +inf.0))]
           [precision (in-list '(32-true 16-mixed))])
      (with-temporary-directory (dir #:template "cuda-spike-~a")
        (define scales (make-hash))
        (define scale-watcher
          (lambda-callback
           #:on-train-batch-end
           (lambda (r . _)
             (hash-set! scales (list (run-epoch r) (run-batch-index r)) (scaler-state r)))))
        (define seen (box '()))
        (define path
          (fit-spiky dir #:accumulate a #:factor factor #:device (cuda-device)
                     #:precision precision #:seen seen #:callbacks (list scale-watcher)))
        (define what (format "accumulating ~a, ~a, ~a" a factor precision))
        (check-equal? (replayed path #:device (cuda-device)) (recorded path) what)
        (when (= a 1)
          (match-define (list _ spiked _ ...) (unbox seen))
          (check-equal? (recorded path) (list spiked) what))
        (when (eq? precision '16-mixed)
          (match-define (list epoch batch) spike-at)
          (define start (* a (quotient batch a)))
          (check-equal? (hash-ref scales (list epoch (+ start a -1)))
                        (hash-ref scales (list epoch (sub1 start)))
                        what))))))
