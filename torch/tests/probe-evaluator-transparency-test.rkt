#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list append-map make-list)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/dataset.rkt" define-dataset)
           (only-in "../main.rkt"
                    * + autocast-enabled? cpu-device cuda-available? cuda-device current-generator
                    device-type dtype generator-state make-generator maybe-grad mps-available?
                    mps-device native-memory-use randn reclaim-native-memory! rng-state select
                    tensor tensor? to use-deterministic-algorithms! with-autocast)
           (only-in "../nn.rkt"
                    Flatten Linear Sequential adamw children cross-entropy layer-mode
                    optimizer-state-dict parameters state-dict)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/probe-world.rkt"
                    check-logged classes direct-scores images indexed-loader Noisy pictures seed!
                    tiny-evaluator tiny-fit)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/within.rkt" bounded-test within))

  (define-dataset rng-drawing (inner place)
    #:init (seed dev)
    (set! inner (to (pictures 48 (make-generator seed)) dev))
    (set! place dev)
    #:length 48
    #:ref (i)
    (values (+ (select inner 0 i) (* 0.1 (randn 1 2 2 #:device place)) (* 0.1 (random)))
            (tensor (modulo i classes))))

  (define (modes layer)
    (cons (layer-mode layer) (append-map modes (children layer))))

  (define (streams r)
    (list (host-bytes (rng-state))
          (host-bytes (rng-state #:device (run-device r)))
          (and (current-generator) (host-bytes (generator-state (current-generator))))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (define (fit-fingerprint callbacks #:val? val? #:stream stream #:device [dev (cpu-device)])
    (define g (and (eq? stream 'loader-generator) (make-generator 11)))
    (seed! 0)
    (define sink (box '()))
    (define tr (Noisy sink))
    (parameterize ([current-generator (and (eq? stream 'current-generator)
                                           (make-generator 13 #:device dev))])
      (define epoch-ends (box '()))
      (define watcher
        (lambda-callback
         #:on-train-epoch-end
         (lambda (r)
           (define gradients (map maybe-grad (parameters tr)))
           (check-equal? (andmap tensor? gradients) (not val?) "only validation clears the gradients")
           (set-box! epoch-ends
                     (cons (list (modes tr) (streams r) (comparable gradients))
                           (unbox epoch-ends))))))
      (define r
        (fit tr (indexed-loader 16 #:generator g) #:val (and val? (indexed-loader 8))
             #:max-epochs 3 #:logger #f #:device dev #:callbacks (append callbacks (list watcher))))
      (values
       (and (run-metric r 'probe/val-acc) #t)
       (hasheq 'state (comparable (state-dict tr))
               'optimizers (for/list ([opt (in-list (run-optimizers r))])
                             (comparable (optimizer-state-dict opt tr)))
               'steps (unbox sink)
               'epoch-ends (unbox epoch-ends)
               'modes (modes tr)
               'streams (streams r)
               'loader-generator (and g (host-bytes (generator-state g)))))))

  (define (check-transparent dev)
    (define datasets
      (hasheq 'plain (lambda () images) 'rng-drawing (lambda () (rng-drawing 6 dev))))
    (for* ([val? (in-list '(#f #t))]
           [stream (in-list '(global loader-generator current-generator))])
      (define-values (_probed? bare)
        (fit-fingerprint '() #:val? val? #:stream stream #:device dev))
      (for* ([n (in-list '(1 2))] [(name make-dataset) (in-hash datasets)])
        (define-values (probed? probed)
          (fit-fingerprint (list (tiny-evaluator (make-dataset) #:every-n-epochs n))
                           #:val? val? #:stream stream #:device dev))
        (check-true probed? "the callback probed")
        (for ([(key v) (in-hash bare)])
          (check-equal? (hash-ref probed key) v
                        (format "~a: n ~a, val ~a, ~a, ~a" key n val? stream name))))))

  (test-case "P1: a fit with the probe is the fit without it"
    (within 240 (lambda () (check-transparent (cpu-device)))))

  (define (check-precision dev)
    (for ([(precision autocast) (in-dict `((32-true . #f) (bf16-mixed . bfloat16)
                                           ,@(if (eq? (device-type dev) 'cuda)
                                                 '((16-mixed . float16))
                                                 '())))])
      (define seen '())
      (define (watched tr x)
        (define out (tr x))
        (set! seen (cons (list (autocast-enabled? dev) (dtype out)) seen))
        out)
      (define checked 0)
      (define spy
        (lambda-callback
         #:on-train-epoch-end
         (lambda (r)
           (define tr (run-trainer r))
           (define features
             (probe-dataset tr images #:pool #f
                            #:forward
                            (lambda (x)
                              (if autocast
                                  (with-autocast #:device dev #:dtype autocast (tr x))
                                  (tr x)))))
           (check-eq? (dtype (probe-dataset-features features)) 'float32)
           (check-logged r "probe/" (direct-scores features))
           (set! checked (add1 checked)))))
      (tiny-fit (Headless) #:max-epochs 1 #:precision precision #:device dev
                #:callbacks (list (tiny-evaluator images #:forward watched) spy))
      (check-equal? checked 1)
      (check-equal? seen
                    (make-list 2 (list (and autocast #t) (or autocast 'float32)))
                    (format "~a" precision))))

  (define-trainer Headless (net)
    (define-init () (set! net (Sequential (Flatten) (Linear 4 classes))))
    (define-forward (x) (net x))
    (define-optimizers (adamw (parameters net) #:lr 0.02))
    (define-training-step (x y _i) (cross-entropy (net x) y)))

  (bounded-test "P7: the forward runs at the fit's precision and its features are float32"
    (check-precision (cpu-device)))

  (define (bytes-on kind)
    (reclaim-native-memory!)
    (for/sum ([entry (in-list (native-memory-use))]
              #:when (~> (car entry) device-type (eq? kind)))
      (cdr entry)))

  (define (check-baseline dev)
    (define kind (device-type dev))
    (define reads '())
    (define (gauge where)
      (define (read! _r) (set! reads (cons (bytes-on kind) reads)))
      (lambda-callback #:state-key where #:on-train-start read! #:on-train-epoch-end read!))
    (define r
      (tiny-fit #:max-epochs 2 #:device dev
                #:callbacks (list (gauge "before") (tiny-evaluator images) (gauge "after"))))
    (check-pred real? (run-metric r 'probe/val-acc-over-pixels))
    (match-define (list end2 start2 end1 start1 floors-end floors-start) reads)
    (check-equal? floors-end floors-start "the floors")
    (check-equal? end1 start1 "epoch 0's probe")
    (check-equal? end2 start2 "epoch 1's probe"))

  (bounded-test "P11: native memory is back at its baseline after the floors and each probe"
    (check-baseline (cpu-device)))

  (bounded-test "P12: a probe that raises leaves the random streams as they were"
    (for ([floors (in-list '((random-init) ()))])
      (define before #f)
      (define note
        (lambda-callback #:on-train-start (lambda (r) (set! before (streams r)))
                         #:on-train-epoch-end (lambda (r) (set! before (streams r)))))
      (define failed #f)
      (define after
        (lambda-callback #:state-key "after"
                         #:on-exception (lambda (r _e) (set! failed (streams r)))))
      (define tr (Noisy (box '())))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (tiny-fit tr #:max-epochs 1
                             #:callbacks
                             (list note
                                   (tiny-evaluator images #:floors floors
                                                   #:forward (lambda (_tr _x)
                                                               (randn 3)
                                                               (random)
                                                               (error 'forward "planned failure")))
                                   after))))
      (check-equal? failed before)
      (check-equal? (modes tr) (modes (Noisy (box '()))))))

  (define accelerators
    (append (if (cuda-available?) (list (cuda-device)) '())
            (if (mps-available?) (list (mps-device)) '())))

  (when (null? accelerators)
    (displayln "[probe-evaluator-transparency-test] skipped on CPU: P1, P7 and P11 on an accelerator"))

  (for ([dev (in-list accelerators)])
    (bounded-switches-test (format "P1: on ~a a fit with the probe is the fit without it" dev)
      #:seconds 540
      (when (eq? (device-type dev) 'cuda)
        (use-deterministic-algorithms! #t))
      (check-transparent dev))
    (bounded-test (format "P7: on ~a the forward runs at the fit's precision" dev)
      (check-precision dev))
    (bounded-test (format "P11: on ~a native memory is back at its baseline" dev)
      (check-baseline dev))))
