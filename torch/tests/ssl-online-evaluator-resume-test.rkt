#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    arange cuda-available? cuda-device device device-type make-generator
                    manual-seed! mps-available? mps-device randn tensor tensor->list to)
           (only-in "../nn.rkt"
                    Dropout Linear Sequential adamw child-ref cosine-annealing-lr cross-entropy
                    parameters state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/types.rkt" callback-hook)
           (only-in "private/comparable.rkt" comparable layer-bytes)
           (only-in "private/resume-harness.rkt" check-resume world)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr callback-state failing-at)
           (only-in "private/within.rkt" within))

  (define classes 4)
  (define z-dim 8)

  (define-trainer Viewing (net head seen)
    (define-init (s)
      (set! net (Sequential (Linear 4 z-dim) (Dropout #:p 0.5)))
      (set! head (Linear z-dim classes))
      (set! seen s))
    (define-optimizers
      (define opt (adamw (append (parameters net) (parameters head)) #:lr 0.01))
      (values opt (scheduler-config (cosine-annealing-lr opt #:t-max 6) #:interval 'step)))
    (define-training-step (x y i)
      (set-box! seen (cons (tensor->list i) (unbox seen)))
      (define z (net x))
      (define loss (~> z head (cross-entropy y)))
      (log! 'train-loss loss)
      (values loss z))
    (define-validation-step (x y _i)
      (define z (net x))
      (log! 'val-loss (~> z head (cross-entropy y)) #:on-step? #t)
      z))

  (define (data n generator)
    (tensor-dataset (randn n 4 #:generator generator)
                    (tensor (for/list ([i (in-range n)]) (modulo i classes)))
                    (arange n)))

  (define (evaluator #:seed [seed 0] #:z-dim [z z-dim])
    (ssl-online-evaluator z #:classes classes #:lr 0.01 #:seed seed
                          #:val-features (lambda (out _x y _i) (values out y))))

  (define (viewing-world _dir)
    (define seen (box '()))
    (define source (make-generator 3))
    (world (Viewing seen)
           (dataloader (data 16 source) #:batch-size 2 #:shuffle? #t)
           (dataloader (data 8 source) #:batch-size 4)
           (list (evaluator))
           '()
           seen))

  (define accumulating '((#:accumulate-grad-batches . 2)))

  (test-case "S1: a fit resumed at each epoch's end, accumulating 2, equals the straight fit"
    (within 300 (lambda () (check-resume viewing-world #:split '(1 2) #:total 3
                                         #:fit-args accumulating))))

  (test-case "S2: a fit resumed inside an epoch equals the straight fit"
    (within 300
      (lambda ()
        (for ([fit-args (in-list (list '() accumulating))])
          (check-resume viewing-world #:split-step 3 #:total 3 #:fit-args fit-args)))))

  (define (load! cb r state)
    ((callback-hook cb 'load-state!) cb r state))

  (define (adam-steps state)
    (for/list ([name (in-list '("weight" "bias"))])
      (~> state (hash-ref "optimizer_state") (hash-ref "state") (hash-ref name) (hash-ref "step"))))

  (define (world-fit callbacks #:seed seed #:epochs epochs #:ckpt-path [path #f]
                     #:place [place #f])
    (manual-seed! seed)
    (random-seed seed)
    (define source (make-generator 3))
    (define tr (Viewing (box '())))
    (when place
      (to tr place))
    (define r
      (fit tr (dataloader (data 16 source) #:batch-size 2 #:shuffle? #t)
           #:max-epochs epochs #:accumulate-grad-batches 2 #:logger #f
           #:callbacks callbacks #:ckpt-path path))
    (values tr r))

  (define (check-exception-resume failing)
    (with-temporary-directory (dir #:template "ssl-online-exception-~a")
      (define straight (evaluator))
      (define-values (straight-tr straight-run)
        (world-fit (list straight) #:seed 0 #:epochs 3))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (call-with-quiet-stderr
                    (lambda ()
                      (world-fit (list (evaluator) (on-exception-checkpoint #:dirpath dir) failing)
                                 #:seed 0 #:epochs 3)))))
      (define resumed (evaluator))
      (define-values (resumed-tr resumed-run)
        (call-with-quiet-stderr
         (lambda ()
           (world-fit (list resumed) #:seed 12345 #:epochs 3
                      #:ckpt-path (build-path dir "on_exception.ckpt")))))
      (check-equal? (comparable (state-dict resumed-tr)) (comparable (state-dict straight-tr))
                    "the trainer")
      (check-equal? (comparable (callback-state resumed resumed-run))
                    (comparable (callback-state straight straight-run))
                    "the head and its Adam")))

  (test-case "S3: an exception mid-window resumes to the straight head"
    (within 180 (lambda () (check-exception-resume (failing-at 1 3)))))

  (test-case "S6: a callback after the head that raises at a window's end resumes exactly"
    (within 180
      (lambda () (check-exception-resume (failing-at 1 3 #:hook '#:on-train-batch-end)))))

  (test-case "S4: a state loaded into another seed's callback round-trips, and its Adam carries on"
    (within 120
      (lambda ()
        (define original (evaluator))
        (define-values (_tr r) (world-fit (list original) #:seed 0 #:epochs 1))
        (define saved (callback-state original r))
        (define copy (evaluator #:seed 9))
        (check-not-equal? (layer-bytes (child-ref copy "head"))
                          (layer-bytes (child-ref original "head")))
        (load! copy r saved)
        (check-equal? (comparable (callback-state copy r)) (comparable saved))
        (define-values (_a original-run) (world-fit (list original) #:seed 4 #:epochs 1))
        (define-values (_b copy-run) (world-fit (list copy) #:seed 4 #:epochs 1))
        (check-equal? (adam-steps (callback-state copy copy-run)) '(8 8)
                      "the loaded Adam carries on")
        (check-equal? (adam-steps (callback-state original original-run)) '(4 4)
                      "a second fit starts a fresh Adam"))))

  (test-case "S5: a state from another z-dim raises, naming the parameter"
    (within 120
      (lambda ()
        (define original (evaluator))
        (define-values (_tr r) (world-fit (list original) #:seed 0 #:epochs 1))
        (define narrow (evaluator #:z-dim 5))
        (define before (layer-bytes (child-ref narrow "head")))
        (check-exn #rx"weight" (lambda () (load! narrow r (callback-state original r))))
        (check-equal? (layer-bytes (child-ref narrow "head")) before))))

  (test-case "S8: validate with a file scores the callback's head, not the file's"
    (within 120
      (lambda ()
        (with-temporary-directory (dir #:template "ssl-online-validated-~a")
          (define path (build-path dir "trained.ckpt"))
          (define saving (lambda-callback #:on-train-end (lambda (r) (save-checkpoint! r path))))
          (define-values (tr _r) (world-fit (list (evaluator) saving) #:seed 0 #:epochs 1))
          (define held-out (dataloader (data 8 (make-generator 4)) #:batch-size 4))
          (define untrained (evaluator #:seed 9))
          (define (val-loss #:ckpt-path [from #f])
            (~> tr
                (validate held-out #:logger #f #:callbacks (list untrained) #:ckpt-path from)
                (run-metric 'online/val-loss)))
          (define own (val-loss))
          (check-pred flonum? own)
          (check-equal? (val-loss #:ckpt-path path) own)))))

  (define accelerators
    (append (if (cuda-available?) (list (cuda-device)) '())
            (if (mps-available?) (list (mps-device)) '())))

  (when (null? accelerators)
    (displayln "[ssl-online-evaluator-resume-test] skipped on CPU: S7 on an accelerator"))

  (for ([dev (in-list accelerators)])
    (test-case (format "S7: a CPU checkpoint resumes on the trainer's ~a without #:device" dev)
      (within 180
        (lambda ()
          (with-temporary-directory (dir #:template "ssl-online-placed-~a")
            (define path (build-path dir "cpu.ckpt"))
            (define saving (lambda-callback #:on-train-end (lambda (r) (save-checkpoint! r path))))
            (world-fit (list (evaluator) saving) #:seed 0 #:epochs 1)
            (define resumed (evaluator))
            (define-values (_tr r)
              (world-fit (list resumed) #:seed 0 #:epochs 2 #:ckpt-path path #:place dev))
            (check-equal? (map (lambda (p) (device-type (device p)))
                               (parameters (child-ref resumed "head")))
                          (list (device-type dev) (device-type dev)))
            (check-equal? (adam-steps (callback-state resumed r)) '(8 8)
                          "the CPU checkpoint's Adam carries on on the moved head")))))))
