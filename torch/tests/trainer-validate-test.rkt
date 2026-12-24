#lang racket/base

(module+ test
  (require (only-in racket/list append-map)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    device device-type make-generator manual-seed! ones randn rng-state to)
           (only-in "../nn.rkt"
                    BatchNorm1d Dropout Linear Sequential child-ref children eval! layer-training?
                    mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" host-bytes layer-bytes)
           (only-in "private/hook-order-kit.rkt" check-events every-checkpoint fit-scenario)
           (only-in "private/lightning-names.rkt" expected-logged-steps)
           (only-in "private/online-world.rkt"
                    classes featured head-of loader logged val-pairs z-dim)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/trainer-kit.rkt"
                    collecting-logger collecting-rows collecting-steps recorder Recorded scenario
                    toy-loader))

  (define (ones-loader n)
    (dataloader (tensor-dataset (ones n 1) (ones n 1)) #:batch-size 1))

  (define-trainer Staged (net)
    (define-init () (set! net (Linear 1 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.01))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

  (define-trainer NoValidation (net)
    (define-init () (set! net (Linear 1 1)))
    (define-test-step (x y) (mse-loss (net x) y)))

  (define (stage-recorder seen)
    (define ((note name) r stage)
      (set-box! seen (cons (list name stage (run-stage r)) (unbox seen))))
    (lambda-callback #:setup (note 'setup) #:teardown (note 'teardown)))

  (test-case "V1: hooks are Lightning's, in order"
    (define sc (scenario))
    (validate (Recorded sc) (toy-loader 4) #:logger #f #:callbacks (list (recorder sc)))
    (check-events 'validate sc))

  (test-case "V1b: with #:ckpt-path the hooks are Lightning's, in order"
    (with-temporary-directory (dir #:template "validate-order-~a")
      (fit-scenario (scenario) #:callbacks (list (every-checkpoint dir)))
      (define sc (scenario))
      (validate (Recorded sc) (toy-loader 4) #:logger #f
                #:ckpt-path (build-path dir "epoch=1-step=6.ckpt")
                #:callbacks (list (recorder sc)))
      (check-events 'validate-ckpt sc)))

  (test-case "V2: setup, run-stage and teardown say validate"
    (define seen (box '()))
    (validate (Staged) (ones-loader 2) #:logger #f #:callbacks (list (stage-recorder seen)))
    (check-equal? (reverse (unbox seen)) '((setup validate validate) (teardown validate validate))))

  (test-case "V2: stage/c takes validate"
    (check-true (stage/c 'validate)))

  (define-trainer Logged (net)
    (define-init () (set! net (Linear 2 1)))
    (define-validation-step (x y)
      (log! 'both 0.5 #:on-step? #t #:on-epoch? #t)
      (log! 'vl 2.0)
      (mse-loss (net x) y)))

  (test-case "V3: the logged rows have Lightning's keys and steps"
    (define l (collecting-logger))
    (define r (validate (Logged) (toy-loader 4) #:logger l))
    (check-equal? (collecting-rows l) (expected-logged-steps 'validate))
    (check-equal? (run-metric r 'vl) 2.0)
    (check-equal? (run-metric r 'both) 0.5))

  (define-trainer Moded (net)
    (define-init () (set! net (Sequential (Linear 2 4) (BatchNorm1d 4) (Dropout) (Linear 4 1))))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

  (define (noise-loader n seed #:generator [own #f])
    (define g (make-generator seed))
    (dataloader (tensor-dataset (randn n 2 #:generator g) (randn n 1 #:generator g))
                #:batch-size 2 #:generator own))

  (define (val-loss r) (run-metric r 'val-loss))

  (test-case "V4: validate gives a fit's last val-loss, from the trainer or from its checkpoint"
    (with-temporary-directory (dir #:template "validate-ckpt-~a")
      (define path (build-path dir "trained.ckpt"))
      (define held-out (noise-loader 5 2))
      (define trained (Moded))
      (define fitted
        (fit trained (noise-loader 8 1) #:val held-out #:max-epochs 3 #:logger #f
             #:callbacks (list (lambda-callback
                                #:on-train-end (lambda (r) (save-checkpoint! r path))))))
      (define (validated tr #:ckpt-path [ckpt #f])
        (val-loss (validate tr held-out #:logger #f #:ckpt-path ckpt)))
      (check-pred flonum? (val-loss fitted))
      (check-equal? (validated trained) (val-loss fitted))
      (check-equal? (validated (Moded) #:ckpt-path path) (val-loss fitted))
      (check-not-equal? (validated (Moded)) (val-loss fitted)
                        "the restore is what made them equal")))

  (test-case "V5: an early-stopping that checks after validation neither checks nor stops"
    (define stopper (early-stopping 'missing #:check-on-train-epoch-end #f #:patience 0))
    (check-pred run? (validate (Staged) (ones-loader 2) #:logger #f #:callbacks (list stopper)))
    (check-equal? (early-stopping-wait-count stopper) 0)
    (check-false (early-stopping-reason stopper)))

  (test-case "V5: a validate leaves a fitted early-stopping's standing as it was"
    (define stopper (early-stopping 'val-loss #:check-on-train-epoch-end #f #:patience 1))
    (define tr (Staged))
    (define (standing)
      (map (lambda (read) (read stopper))
           (list early-stopping-best-score early-stopping-wait-count early-stopping-reason)))
    (void (fit tr (ones-loader 2) #:val (ones-loader 2) #:max-epochs 1 #:logger #f
               #:callbacks (list stopper)))
    (define after-fit (standing))
    (check-pred flonum? (early-stopping-best-score stopper))
    (void (validate tr (ones-loader 2) #:logger #f #:callbacks (list stopper)))
    (check-equal? (standing) after-fit))

  (test-case "V6: model-checkpoint writes nothing and a spent timer stops nothing"
    (with-temporary-directory (dir #:template "validate-callbacks-~a")
      (define saves (build-path dir "saves"))
      (define batches (box 0))
      (validate (Staged) (ones-loader 3) #:logger #f
                #:callbacks
                (list (model-checkpoint #:dirpath saves #:monitor 'val-loss #:save-last #t)
                      (timer #:duration 0)
                      (lambda-callback #:on-validation-batch-end
                                       (lambda _ (set-box! batches (add1 (unbox batches)))))))
      (check-equal? (directory-list dir) '())
      (check-equal? (unbox batches) 3)))

  (define-trainer Failing (net)
    (define-init () (set! net (Linear 1 1)))
    (define-validation-step (_x _y) (error "planned")))

  (test-case "V6: on-exception-checkpoint saves when validate raises"
    (with-temporary-directory (dir #:template "validate-exception-~a")
      (check-exn #rx"^planned$"
                 (lambda ()
                   (validate (Failing) (ones-loader 1) #:logger #f
                             #:callbacks (list (on-exception-checkpoint #:dirpath dir)))))
      (check-true (file-exists? (build-path dir "on_exception.ckpt")))))

  (test-case "#:limit-val-batches takes a count or a fraction"
    (define (batches limit)
      (define l (collecting-logger))
      (void (validate (Logged) (toy-loader 8) #:logger l #:limit-val-batches limit))
      (~> (collecting-rows l) length sub1))
    (check-equal? (map batches '(1 3 0.5 1.0)) '(1 3 2 4)))

  (define (modes layer)
    (cons (layer-training? layer) (append-map modes (children layer))))

  (define (streams)
    (list (host-bytes (rng-state))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (test-case "V7: parameters, buffers, modes and the RNG streams are unchanged"
    (define tr (Moded))
    (void (fit tr (noise-loader 8 1) #:max-epochs 1 #:logger #f))
    (~> tr (child-ref "net") (child-ref "1") eval!)
    (define held-out (noise-loader 5 2 #:generator (make-generator 3)))
    (define (state) (list (layer-bytes tr) (modes tr) (streams)))
    (define before (state))
    (void (validate tr held-out #:logger #f))
    (check-equal? (state) before)
    (check-equal? (modes tr) '(#t #t #t #f #t #t) "one layer in eval mode, the rest training"))

  (test-case "V7: over a loader without a generator only the loader draws, as PyTorch's does"
    (define tr (Moded))
    (define held-out (noise-loader 5 2))
    (define (streams-after thunk)
      (manual-seed! 7)
      (thunk)
      (streams))
    (check-equal? (streams-after (lambda () (validate tr held-out #:logger #f)))
                  (streams-after (lambda () (for ([(_x _y) held-out]) (void))))))

  (define ((blames-test-with message) e)
    (and ((blames-caller? "trainer-validate-test") e)
         (regexp-match? message (exn-message e))))

  (test-case "V8: contract blame"
    (check-exn (blames-test-with #rx"^validate: contract violation.*no define-validation-step")
               (lambda () (validate (NoValidation) (ones-loader 2))))
    (check-exn (blames-test-with
                #rx"^validate: contract violation.*#:limit-val-batches selects no batch")
               (lambda () (validate (Staged) (ones-loader 2) #:limit-val-batches 0))))

  (define (check-online-validate tr #:device [dev #f])
    (define cb (ssl-online-evaluator z-dim #:classes classes #:val-features val-pairs))
    (define l (collecting-logger))
    (void (validate tr (loader 8) #:device dev #:logger l #:callbacks (list cb)))
    (check-equal? (length (logged (collecting-steps l) 'online/val-acc)) 1)
    (for/list ([p (in-list (parameters (head-of cb)))]) (device-type (device p))))

  (bounded-switches-test "V9: a fresh validate puts an online head on a CUDA trainer's device"
    #:on-cuda
    (define tr (featured))
    (to tr (device 'cuda))
    (check-equal? (check-online-validate tr) '(cuda cuda))
    (check-equal? (check-online-validate (featured) #:device (device 'cuda)) '(cuda cuda))))
