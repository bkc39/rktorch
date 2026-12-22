#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../main.rkt" manual-seed!)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-state-key)
           (only-in "private/blame.rkt" blamed blames-caller? contract-violation?)
           (only-in "private/checkpoint-kit.rkt" Small)
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-world world world-callbacks)
           (only-in "private/stopping-world.rkt"
                    call-with-manual-clock fit-hooks fixture run-timed)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-messages callback-state toy-loader warnings-matching)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "timer-test"))

  (define (refused-by? who)
    (contract-violation? (blamed "timer-test") (regexp (string-append "^" who ":"))))

  (test-case "T4a-L1: a bad argument blames the caller and names the constructor"
    (for ([make (in-list (list (lambda () (timer #:duration "1:00"))
                               (lambda () (timer #:duration "00:00:00:01 "))
                               (lambda () (timer #:duration #"00:00:00:01"))
                               (lambda () (timer #:duration -1))
                               (lambda () (timer #:duration +inf.0))
                               (lambda () (timer #:interval 'batch))))])
      (check-exn blames-this-test? make)
      (check-exn (refused-by? "timer") make)))

  (test-case "T4a-L1: each reader given 5 blames the caller"
    (for ([(name read) (in-hash (hash "timer-time-elapsed" timer-time-elapsed
                                      "timer-time-remaining" timer-time-remaining))])
      (check-exn blames-this-test? (lambda () (read 5)) name)
      (check-exn (refused-by? name) (lambda () (read 5)) name)))

  (define (check-finish cb r row)
    (define what (format "~s" row))
    (check-equal? (run-epoch r) (hash-ref row 'epoch) what)
    (check-equal? (run-global-step r) (hash-ref row 'step) what)
    (check-equal? (callback-state-key cb) (hash-ref row 'state-key) what)
    (check-= (timer-time-elapsed cb) (hash-ref row 'elapsed) 0 what)
    (define remaining (hash-ref row 'remaining))
    (if remaining
        (check-= (timer-time-remaining cb) remaining 0 what)
        (check-false (timer-time-remaining cb) what)))

  (bounded-test "T4a-L12, L13: it stops where Lightning's does, over durations and intervals"
    (for ([row (in-list (hash-ref fixture 'timer))])
      (call-with-manual-clock
       (lambda (advance!)
         (define-values (cb r) (run-timed row advance!))
         (check-finish cb r row)))))

  (define (row #:duration [duration #f] #:epochs [epochs 3] #:accumulate [accumulate 1]
               #:validation [validation 0] #:sanity [sanity 0])
    (hasheq 'duration duration 'interval 'step 'batches 4 'max-epochs epochs
            'accumulate accumulate 'validation validation 'sanity sanity))

  (bounded-test "T4a-L13: validation time counts and the sanity check's does not"
    (call-with-manual-clock
     (lambda (advance!)
       (define spent 0)
       (define-values (cb _r)
         (run-timed (row #:validation 10 #:sanity 1)
                    (lambda (s) (set! spent (+ spent s)) (advance! s))))
       (check-= spent (+ 10 (* 3 (+ 4 10))) 0)
       (check-= (timer-time-elapsed cb) (* 3 (+ 4 10)) 0))))

  (test-case "a timer no fit has run reads no time, and all of its duration left"
    (define cb (timer #:duration "01:02:03:04"))
    (check-= (timer-time-elapsed cb) 0 0)
    (check-= (timer-time-remaining cb) (+ (* 86400 1) (* 3600 2) (* 60 3) 4) 0))

  (define-trainer Napping (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (sleep 0.1)
      (mse-loss (net x) y))
    (define-test-step (_x _y) (sleep 0.1)))

  (bounded-test "on the machine's own clock it reads seconds, which a later test leaves alone"
    (define cb (timer))
    (define tr (Napping))
    (define begun (current-inexact-monotonic-milliseconds))
    (void (fit tr (toy-loader 4) #:max-epochs 1 #:logger #f #:callbacks (list cb)))
    (define fit-seconds (/ (- (current-inexact-monotonic-milliseconds) begun) 1000.0))
    (define elapsed (timer-time-elapsed cb))
    (check-true (<= 0.15 elapsed fit-seconds) (format "~a s of ~a s" elapsed fit-seconds))
    (void (test tr (toy-loader 4) #:logger #f #:callbacks (list cb)))
    (check-equal? (timer-time-elapsed cb) elapsed))

  (bounded-test "#:verbose?, the default, logs the stop"
    (define (messages cb)
      (define-values (_result logged)
        (call-with-logged-messages
         'info
         (lambda ()
           (call-with-manual-clock
            (lambda (advance!)
              (define-values (_cb r) (run-timed (row) advance! #:timer cb))
              (check-equal? (run-global-step r) 3))))))
      (warnings-matching #rx"timer: " logged))
    (check-equal? (messages (timer #:duration 3 #:verbose? #f)) '())
    (check-equal? (messages (timer #:duration 3))
                  '("rktorch-train: timer: 3.0 s of training reach #:duration, 3 s; the fit stops")))

  (define ((timed-world advance! made steps) dir)
    (define limit (timer #:duration 37 #:verbose? #f))
    (define w (fixture-world dir))
    (set-box! made (cons limit (unbox made)))
    (struct-copy world w
                 [callbacks
                  (list* (lambda-callback #:state-key "clock"
                                          #:on-train-batch-start (lambda (_r . _) (advance! 1))
                                          #:on-train-end
                                          (lambda (r)
                                            (set-box! steps (cons (run-global-step r)
                                                                  (unbox steps)))))
                         limit
                         (world-callbacks w))]))

  (define (check-resumed-timer first-step #:split [split '()] #:split-step [split-step #f])
    (call-with-manual-clock
     (lambda (advance!)
       (define made (box '()))
       (define steps (box '()))
       (check-resume (timed-world advance! made steps)
                     #:split split #:split-step split-step #:total 6)
       (check-equal? (unbox steps) (list 37 first-step 37))
       (for ([cb (in-list (unbox made))] [seconds (in-list (unbox steps))])
         (check-= (timer-time-elapsed cb) seconds 0)))))

  (bounded-test "T4a-L14: the elapsed time carries over a resume at an epoch end"
    (check-resumed-timer 16 #:split '(2)))

  (bounded-test "T4a-L14: the elapsed time carries over a resume inside an epoch"
    (check-resumed-timer 20 #:split-step 20))

  (define (resume-rows name #:epoch [epoch #f])
    (match-define (hash-table ('first first) ('second second))
      (hash-ref (hash-ref fixture 'timer-resumed) name))
    (with-temporary-directory (dir #:template "timer-resume-~a")
      (call-with-manual-clock
       (lambda (advance!)
         (define saver (model-checkpoint #:dirpath dir))
         (define-values (before r) (run-timed first advance! #:callbacks (list saver)))
         (check-finish before r first)
         (advance! 1000)
         (define-values (after resumed)
           (run-timed second advance! #:ckpt-path (model-checkpoint-best-model-path saver)))
         (check-finish after resumed (hash-set second 'epoch (or epoch (hash-ref second 'epoch))))
         (- (run-global-step resumed) (run-global-step r))))))

  (bounded-test "T4a-L14, L15: a resumed timer has the time the first fit left, and a spent one none"
    (check-true (positive? (resume-rows 'carried)))
    (check-true (positive? (resume-rows 'carried-epoch)))
    (check-equal? (resume-rows 'spent #:epoch 1) 0))

  (bounded-test "T4a-L15: a fit whose timer is spent runs the fit hooks and no train hook"
    (check-equal? (fit-hooks
                   (lambda (hooks)
                     (fit (Small) (toy-loader 4) #:max-epochs 2 #:logger #f
                          #:callbacks (list (timer #:duration 0 #:verbose? #f) hooks))))
                  (hash-ref (hash-ref fixture 'nothing-left) 'spent-timer)))

  (bounded-test "T4a-L16: a timer used in a second fit times that fit alone"
    (call-with-manual-clock
     (lambda (advance!)
       (define cb (timer #:duration 3 #:verbose? #f))
       (for ([_ (in-range 2)])
         (define-values (_cb r) (run-timed (row) advance! #:timer cb))
         (check-equal? (run-global-step r) 3)
         (check-= (timer-time-elapsed cb) 3 0)
         (advance! 1000)))))

  (bounded-test "T4a-L17: a stop inside an accumulation window drops the window's gradients"
    (define (parameters-after #:duration duration #:max-steps max-steps)
      (call-with-manual-clock
       (lambda (advance!)
         (manual-seed! 0)
         (define tr (Small))
         (define r
           (fit tr (toy-loader 8) #:max-epochs 3 #:max-steps max-steps #:logger #f
                #:accumulate-grad-batches 2
                #:callbacks (list (lambda-callback #:on-train-batch-start
                                                   (lambda (_r . _) (advance! 1)))
                                  (timer #:duration duration #:verbose? #f))))
         (list (run-global-step r) (layer-bytes tr)))))
    (match-define (and stopped (list step _)) (parameters-after #:duration 3 #:max-steps #f))
    (check-equal? step 1)
    (check-equal? stopped (parameters-after #:duration #f #:max-steps 1)))

  (bounded-test "the state is Lightning's, for the one stage it times"
    (call-with-manual-clock
     (lambda (advance!)
       (define-values (cb r) (run-timed (row #:epochs 1) advance!))
       (check-equal? (callback-state cb r) (hash "time_elapsed" (hash "train" 4.0)))))))
