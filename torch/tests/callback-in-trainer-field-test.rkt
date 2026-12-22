#lang racket/base

(module+ test
  (require (only-in racket/list count)
           (only-in racket/match match-lambda)
           rackunit
           (only-in "../main.rkt" manual-seed!)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/trainer-kit.rkt"
                    call-with-quiet-stderr recorder scenario scenario-events toy-loader))

  (define (saving-every-epoch dir)
    (model-checkpoint #:dirpath dir #:save-top-k -1 #:save-last #t))

  (define-trainer Keeping (net saver watcher)
    (define-init (dir sc)
      (set! net (Linear 2 1))
      (set! saver (saving-every-epoch dir))
      (set! watcher (recorder sc)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (values saver watcher)))

  (define-trainer Unkept (net dir sc)
    (define-init (d s) (set! net (Linear 2 1)) (set! dir d) (set! sc s))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (values (saving-every-epoch dir) (recorder sc))))

  (define (fit-then-resume make dir)
    (define fitted (scenario))
    (define resumed (scenario))
    (manual-seed! 0)
    (define tr (make dir fitted))
    (call-with-quiet-stderr
     (lambda ()
       (void (fit tr (toy-loader 4) #:max-epochs 2 #:logger #f))
       (define r (fit (make dir resumed) (toy-loader 4) #:max-epochs 3 #:logger #f
                      #:ckpt-path 'last))
       (values tr (scenario-events fitted) (scenario-events resumed) r))))

  (define (setup-and-epoch-ends events)
    (for/list ([name (in-list '(setup on-train-epoch-end))])
      (count (match-lambda [(list _ hook _ ...) (eq? hook name)]) events)))

  (define (position r)
    (list (run-epoch r) (run-global-step r)))

  (define (last-saved dir)
    (read-checkpoint (build-path dir "last.ckpt")))

  (define (saved-callback-keys dir)
    (sort (hash-keys (hash-ref (last-saved dir) "callbacks")) string<?))

  (test-case "a model-checkpoint kept in a trainer field fits, saves and resumes as one that is not"
    (with-temporary-directory (kept-dir #:template "kept-~a")
      (with-temporary-directory (unkept-dir #:template "unkept-~a")
        (define-values (kept kept-fitted kept-resumed kept-run) (fit-then-resume Keeping kept-dir))
        (define-values (_unkept unkept-fitted unkept-resumed unkept-run)
          (fit-then-resume Unkept unkept-dir))
        (check-equal? (map car (state-dict kept)) '("net.weight" "net.bias"))
        (check-equal? (comparable (hash-ref (last-saved kept-dir) "state_dict"))
                      (comparable (hash-ref (last-saved unkept-dir) "state_dict")))
        (check-equal? (saved-callback-keys kept-dir) (saved-callback-keys unkept-dir))
        (check-equal? kept-fitted unkept-fitted)
        (check-equal? kept-resumed unkept-resumed)
        (check-equal? (setup-and-epoch-ends kept-fitted) '(1 2) "each hook runs once")
        (check-equal? (setup-and-epoch-ends kept-resumed) '(1 1) "'last resumed after epoch 1")
        (check-equal? (list (position kept-run) (position unkept-run)) '((3 6) (3 6)))
        (check-equal? (directory-names kept-dir)
                      '("epoch=0-step=2.ckpt" "epoch=1-step=4.ckpt" "epoch=2-step=6.ckpt"
                        "last.ckpt")))))

  (define-trainer Late (net saver dir)
    (define-init (d) (set! net (Linear 2 1)) (set! dir d))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (set! saver (model-checkpoint #:dirpath dir)) saver))

  (test-case "a callback is a layer, so a field that held none cannot take one later"
    (with-temporary-directory (dir #:template "late-~a")
      (check-exn #rx"set! cannot put a layer, parameter or buffer in a field that held none"
                 (lambda () (fit (Late dir) (toy-loader 4) #:max-epochs 1 #:logger #f))))))
