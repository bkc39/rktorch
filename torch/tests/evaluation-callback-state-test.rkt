#lang racket/base

(module+ test
  (require (only-in racket/file delete-directory/files)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" make-generator manual-seed! randn tensor)
           (only-in "../nn.rkt" Linear cross-entropy parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" saving-callback)
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/stopping-world.rkt" call-with-manual-clock)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr saved-entries saved-states)
           (only-in "private/within.rkt" bounded-test))

  (define classes 2)
  (define width 4)

  (define-trainer Scored (net head scores)
    (define-init (given)
      (set! net (Linear 3 width))
      (set! head (Linear width classes))
      (set! scores given))
    (define-forward (x) (net x))
    (define-optimizers (sgd (append (parameters net) (parameters head)) #:lr 0.1))
    (define-training-step (x y)
      (define z (net x))
      (log! 'score (list-ref scores (run-epoch run)))
      (values (~> z head (cross-entropy y)) z))
    (define-validation-step (x _y) (net x))
    (define-test-step (x _y) (net x))
    (define-predict-step (x _y) (net x)))

  (define (rows n)
    (tensor-dataset (randn n 3 #:generator (make-generator 6))
                    (tensor (for/list ([i (in-range n)]) (modulo i classes)))))

  (define (batches) (dataloader (rows 8) #:batch-size 4))

  (define stateful-callbacks
    (hash "ssl-online-evaluator"
          (lambda (_dir) (ssl-online-evaluator width #:classes classes #:lr 0.1))
          "early-stopping"
          (lambda (_dir) (early-stopping 'score #:patience 2))
          "model-checkpoint"
          (lambda (dir) (model-checkpoint #:dirpath dir #:monitor 'score))
          "timer"
          (lambda (_dir) (timer #:duration 7 #:verbose? #f))
          "spike-guard"
          (lambda (_dir) (spike-guard))
          "probe-evaluator"
          (lambda (_dir) (probe-evaluator (rows 32) #:pool #f #:select-per-class 3 #:k 5
                                          #:weight-decays '(0.1) #:max-iter 10))))

  (define ((evaluate-with enter) tr cbs path)
    (parameterize ([current-output-port (open-output-nowhere)])
      (enter tr (batches) #:callbacks cbs #:ckpt-path path)))

  (define evaluations
    (hash "validate" (evaluate-with validate)
          "test" (evaluate-with test)
          "predict" (evaluate-with predict)))

  (define (epoch-file dir epoch)
    (build-path dir (format "epoch-~a.ckpt" epoch)))

  (define (fitted scores callbacks dir #:seed [seed 0] #:ckpt-path [path #f])
    (manual-seed! seed)
    (random-seed seed)
    (define saver (saving-callback (lambda (r) (~>> r run-epoch (epoch-file dir)))))
    (call-with-quiet-stderr
     (lambda ()
       (fit (Scored scores) (batches) #:max-epochs (length scores) #:logger #f #:ckpt-path path
            #:callbacks (append callbacks (list saver))))))

  (define (ticking advance!)
    (lambda-callback #:on-train-batch-start (lambda _ (advance! 1))))

  (define (states-now r)
    (~> r (saved-entries '("callbacks")) (hash-ref "callbacks")))

  (define (call-with-world make proc)
    (with-temporary-directory (dir #:template "evaluated-~a")
      (define kept (build-path dir "kept"))
      (define (new-callback)
        (delete-directory/files kept #:must-exist? #f)
        (make kept))
      (call-with-manual-clock
       (lambda (advance!)
         (define clock (ticking advance!))
         (define finished (build-path dir "finished"))
         (void (fitted '(0.1 0.2 0.3) (list clock (new-callback)) finished #:seed 5))
         (proc new-callback clock dir (epoch-file finished 2))))))

  (for* ([(name make) (in-hash stateful-callbacks)] [(entry evaluate!) (in-hash evaluations)])
    (bounded-test (format "after a fit, ~a with a file leaves its ~a's state alone" entry name)
      (call-with-world
       make
       (lambda (new-callback clock dir finished)
         (define cb (new-callback))
         (define r (fitted '(0.9 0.8 0.85) (list clock cb) dir))
         (define states (states-now r))
         (define files (list (epoch-file dir 0) finished))
         (check-not-equal? (map saved-states files) (list states states) "a file holds another")
         (for ([path (in-list files)])
           (void (evaluate! (run-trainer r) (list cb) path))
           (check-equal? (states-now r) states (format "~a" path))))))

    (bounded-test (format "inside a fit, ~a of another trainer leaves the fit's ~a alone" entry name)
      (call-with-world
       make
       (lambda (new-callback clock dir finished)
         (define (fit-outcome #:with-callback? with-callback?)
           (define cb (new-callback))
           (define other (Scored '()))
           (define evaluating
             (lambda-callback
              #:on-train-epoch-end
              (lambda (r)
                (when (zero? (run-epoch r))
                  (void (evaluate! other (if with-callback? (list cb) '()) finished))))))
           (define r (fitted '(0.9 0.95 0.96 0.97) (list clock evaluating cb) dir))
           (list (run-epoch r) (run-global-step r) (layer-bytes (run-trainer r)) (states-now r)))
         (check-equal? (fit-outcome #:with-callback? #t)
                       (fit-outcome #:with-callback? #f))))))

  (for ([(name make) (in-hash stateful-callbacks)])
    (bounded-test (format "a fit with a file restores its ~a's state" name)
      (call-with-world
       make
       (lambda (new-callback clock dir finished)
         (define cb (new-callback))
         (define r (fitted '(0.1 0.2 0.3) (list clock cb) dir #:ckpt-path finished))
         (check-equal? (run-global-step r) 6 "nothing was left to train")
         (check-equal? (states-now r) (saved-states finished))))))

  (define-callback noting (note!)
    (define-init (note) (set! note! note))
    (define-state-key "noting")
    (define-hook (state-dict) (hash "n" 1))
    (define-hook (on-load-checkpoint tree)
      (note! 'on-load-checkpoint (~> tree (hash-ref "callbacks") (hash-ref "noting"))))
    (define-hook (load-state! state) (note! 'load-state! state)))

  (define (call-with-noting-file proc)
    (with-temporary-directory (dir #:template "noted-~a")
      (void (fitted '(0.5) (list (noting void)) dir))
      (proc (epoch-file dir 0))))

  (define (loading-events run-with)
    (define events '())
    (define (note! . event) (set! events (cons event events)))
    (call-with-noting-file (lambda (path) (~> (noting note!) (run-with path) void)))
    (reverse events))

  (define loaded '(on-load-checkpoint #hash(("n" . 1))))

  (for ([(entry evaluate!) (in-hash evaluations)])
    (test-case (format "~a runs a user's on-load-checkpoint and not its load-state!" entry)
      (check-equal? (loading-events (lambda (cb path) (evaluate! (Scored '()) (list cb) path)))
                    (list loaded)))

    (test-case (format "~a does not warn of states whose callbacks it was not given" entry)
      (define-values (_result warnings)
        (call-with-noting-file
         (lambda (path)
           (call-with-logged-warnings
            (lambda ()
              (call-with-quiet-stderr (lambda () (evaluate! (Scored '()) '() path))))))))
      (check-equal? warnings '())))

  (test-case "fit runs a user's on-load-checkpoint and then its load-state!"
    (check-equal? (with-temporary-directory (dir #:template "resumed-~a")
                    (loading-events
                     (lambda (cb path) (fitted '(0.5) (list cb) dir #:ckpt-path path))))
                  (list loaded '(load-state! #hash(("n" . 1)))))))
