#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/08-diffusion.rkt.

(require (except-in racket/list argmax flatten take)
         (only-in racket/math nan?)
         torch
         torch/nn
         torch/scribblings/examples/08-diffusion)

(module+ main
  (require (only-in "private/env.rkt" env-number))
  ;; The headline run: full CIFAR-10 (downloads + caches the 163 MB archive
  ;; once), mean epsilon-MSE per epoch. Pass EPOCHS to override.
  (define epochs (env-number "EPOCHS" 10))
  (printf "device: ~a\n" (pick-device))
  (for ([loss (in-list (train-cifar10 #:epochs epochs))]
        [epoch (in-naturals 1)])
    (printf "epoch ~a: mean loss ~a\n" epoch loss)))

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           torch/data/loader
           (only-in torch/tests/private/comparable layer-bytes)
           torch/vision/diffusion
           (only-in "private/chapter-on-fixtures.rkt"
                    chapter-on-fixtures training-rows unet-maker)
           (prefix-in fixture: "private/fixture-datasets.rkt"))

  (define (hand-step! net sched opt xs [ys #f])
    (define n (length xs))
    (define t (to-dtype (* (rand n) (schedule-steps sched)) 'int64))
    (define noise (randn-like xs))
    (define y
      (and ys (where (< (rand n) 0.1) (full 10 n #:dtype 'int64) ys)))
    (zero-grads! opt)
    (define noisy (q-sample sched xs t noise))
    (define loss (mse-loss (net noisy t y) noise))
    (backward! loss)
    (step! opt)
    (item loss))

  (define (hand-run-example)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (all-xs _ys) (fixture:load-cifar10-fixture))
      (define xs (narrow all-xs 0 0 4))
      (define net (UNet #:base 64 #:mults '(1 2) #:blocks 1 #:attention '(16)
                        #:dropout 0))
      (define sched (linear-schedule))
      (define opt (adam (parameters net) #:lr 1e-3))
      (manual-seed! 0)
      (values (for/list ([_ (in-range 5)])
                (hand-step! net sched opt xs))
              net)))

  (define (hand-train-cifar10 #:batch batch #:base base)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define loader
        (dataloader (fixture:cifar10-dataset 'train) #:batch-size batch
                    #:shuffle? #t #:generator (make-generator 0)))
      (define net (UNet #:base base #:classes 10))
      (define sched (linear-schedule))
      (define opt (adam (parameters net) #:lr 2e-4))
      (manual-seed! 0)
      (values (for/list ([_ (in-range 2)])
                (for/list ([(xb yb) (in-dataloader loader)])
                  (cons (length xb) (hand-step! net sched opt xb yb))))
              net)))

  (define (mean-loss steps)
    (for/fold ([total 0.0] [seen 0] #:result (/ total seen))
              ([step (in-list steps)])
      (match-define (cons size loss) step)
      (values (+ total (* size loss)) (+ seen size))))

  (define-values (losses net trained-on) (run-example #:device 'cpu #:batch 4))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 5)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (hand-losses hand-net) (hand-run-example))
    (check-equal? losses hand-losses)
    (check-true (equal? (layer-bytes net) (layer-bytes hand-net))
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (define-values (epochs _hand-net) (hand-train-cifar10 #:batch 12 #:base 32))
    (check-equal? (map (lambda (steps) (map car steps)) epochs)
                  '((12 12 4) (12 12 4)))
    (define train-on-fixtures
      (chapter-on-fixtures "08-diffusion" 'train-cifar10))
    (check-equal?
     (train-on-fixtures #:epochs 2 #:batch 12 #:base 32 #:device 'cpu)
     (map mean-loss epochs)))

  (test-case "the headline run is ten epochs of 128 at base 128 and rate 2e-4"
    (define train-on-fixtures
      (chapter-on-fixtures "08-diffusion" 'train-cifar10))
    (define bases '())
    (define (small-unet #:base base #:classes classes)
      (set! bases (cons base bases))
      (UNet #:base 32 #:mults '(1) #:blocks 1 #:attention '()
            #:classes classes))
    (parameterize ([unet-maker small-unet])
      (parameterize ([training-rows 1])
        (check-equal? (length (train-on-fixtures #:device 'cpu)) 10))
      (parameterize ([training-rows 129])
        (check-equal?
         (train-on-fixtures #:epochs 1 #:device 'cpu)
         (train-on-fixtures #:epochs 1 #:batch 128 #:lr 2e-4 #:device 'cpu))))
    (check-equal? bases '(128 128 128)))

  (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) losses)
              (format "non-finite loss: ~a" losses))
  (check-true (< (last losses) (first losses))
              (format "losses did not decrease: ~a" losses))
  (define names (map car (named-parameters net)))
  (check-equal? (take names 4)
                '("time.fc1.weight" "time.fc1.bias" "time.fc2.weight" "time.fc2.bias"))
  (check-equal? (last names) "out-conv.bias")
  (check-equal? (length names) 144)
  (check-equal? (tensor-shape (car (parameters net))) '(256 64))
  (check-equal? (tensor-shape (net (zeros 2 3 32 32) (tensor '(0 999) #:dtype 'int64) #f))
                '(2 3 32 32))
  ;; Device RNG streams differ from the CPU's for the init, so the on-device
  ;; arm checks convergence, never equality with the CPU losses above.
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (define-values (a-losses a-net _a-dev)
      (run-example #:device accel #:batch 4 #:steps 2))
    (check-equal? (device (car (parameters a-net))) accel)
    (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) a-losses)
                (format "non-finite loss on ~a: ~a" accel a-losses))
    (check-true (< (last a-losses) (first a-losses))
                (format "~a losses did not decrease: ~a" accel a-losses))))
