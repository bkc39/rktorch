#lang racket/base

(module scenario racket/base
  (require (only-in racket/port open-output-nowhere)
           (only-in "../main.rkt" manual-seed!)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/trainer-kit.rkt" toy-loader))

  (provide saved-callback-states)

  (define-trainer Scored (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (x y)
      (log! 'score (exact->inexact (modulo (* 7 (add1 (run-epoch run))) 5)))))

  (define (portable v)
    (cond
      [(string? v) (regexp-replace #rx"^.*/port-[^/]*" v "<dir>")]
      [(hash? v) (for/hash ([(k x) (in-hash v)]) (values (portable k) (portable x)))]
      [(list? v) (map portable v)]
      [else v]))

  (define (saved-callback-states)
    (with-temporary-directory (dir #:template "port-~a")
      (manual-seed! 0)
      (parameterize ([current-error-port (open-output-nowhere)])
        (fit (Scored) (toy-loader 6) #:val (toy-loader 2) #:max-epochs 4 #:logger #f
             #:callbacks (list (model-checkpoint #:dirpath (build-path dir "a") #:monitor 'score
                                                 #:mode 'max #:save-top-k 2 #:save-last #t)
                               (model-checkpoint #:dirpath (build-path dir "b")
                                                 #:every-n-train-steps 5 #:save-top-k -1)
                               (on-exception-checkpoint #:dirpath dir))))
      (for/hash ([file (in-list '("a/last.ckpt" "b/epoch=3-step=10.ckpt"))])
        (values file (portable (hash-ref (read-checkpoint (build-path dir file)) "callbacks")))))))

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (submod ".." scenario)
           (only-in "../main.rkt" manual-seed!)
           (only-in "../nn.rkt" Linear layer? mse-loss parameters sgd state-dict)
           (only-in "private/checkpoint-kit.rkt" directory-names Small)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at toy-loader))

  (define-runtime-path fixture "checkpoint-callbacks-port.rktd")

  (test-case "L6: the checkpoint callbacks save the states the pre-port code saved"
    (check-equal? (saved-callback-states) (file->value fixture)))

  (test-case "L6: both callbacks are define-callback layers with an exported predicate"
    (with-temporary-directory (dir #:template "predicate-~a")
      (define on-exception (on-exception-checkpoint #:dirpath dir))
      (define mc (model-checkpoint #:dirpath dir))
      (check-true (on-exception-checkpoint? on-exception))
      (check-false (on-exception-checkpoint? mc))
      (check-true (and (layer? mc) (layer? on-exception)))))

  (test-case "C3: a fit that ends well deletes the file an earlier failed fit left"
    (with-temporary-directory (dir #:template "stale-~a")
      (define on-exception (on-exception-checkpoint #:dirpath dir))
      (define saved (build-path dir "on_exception.ckpt"))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (call-with-quiet-stderr
                    (lambda ()
                      (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f
                           #:callbacks (list (failing-at 0 1) on-exception))))))
      (check-true (file-exists? saved) "the failed fit saved")
      (void (fit (Small) (toy-loader 4) #:max-epochs 1 #:logger #f #:callbacks (list on-exception)))
      (check-false (file-exists? saved) "the next fit with the same instance deleted it")))

  (define-callback counting (log)
    (define-init (b) (set! log b))
    (define-hook (setup _stage) (set-box! log (cons 'setup (unbox log))))
    (define-hook (on-train-epoch-end) (set-box! log (cons 'epoch-end (unbox log)))))

  (define (saving-every-epoch dir)
    (model-checkpoint #:dirpath dir #:save-top-k -1 #:save-last #t))

  (define-trainer Keeping (net saver counter)
    (define-init (dir log)
      (set! net (Linear 2 1))
      (set! saver (saving-every-epoch dir))
      (set! counter (counting log)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (values saver counter)))

  (define-trainer Unkept (net dir log)
    (define-init (d l) (set! net (Linear 2 1)) (set! dir d) (set! log l))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (values (saving-every-epoch dir) (counting log))))

  (define (fit-then-resume make)
    (with-temporary-directory (dir #:template "kept-~a")
      (define log (box '()))
      (define (quiet-fit tr epochs #:ckpt-path [from #f])
        (call-with-quiet-stderr
         (lambda () (fit tr (toy-loader 4) #:max-epochs epochs #:logger #f #:ckpt-path from))))
      (manual-seed! 0)
      (define tr (make dir log))
      (void (quiet-fit tr 2))
      (define fitted (reverse (unbox log)))
      (define saved (read-checkpoint (build-path dir "last.ckpt")))
      (set-box! log '())
      (define resumed (quiet-fit (make dir log) 3 #:ckpt-path 'last))
      (hasheq 'state-dict-keys (map car (state-dict tr))
              'saved-weights (comparable (hash-ref saved "state_dict"))
              'saved-callbacks (hash-keys (hash-ref saved "callbacks"))
              'fitted fitted
              'resumed (list (run-epoch resumed) (run-global-step resumed) (reverse (unbox log)))
              'files (directory-names dir))))

  (test-case "C1: a model-checkpoint kept in a trainer field fits, saves and resumes"
    (define kept (fit-then-resume Keeping))
    (check-equal? kept (fit-then-resume Unkept) "the same as without the field")
    (check-equal? (hash-ref kept 'state-dict-keys) '("net.weight" "net.bias"))
    (check-equal? (hash-ref kept 'fitted) '(setup epoch-end epoch-end) "each hook runs once")
    (check-equal? (hash-ref kept 'resumed) '(3 6 (setup epoch-end)) "'last resumed after epoch 1")
    (check-equal? (sort (hash-ref kept 'files) string<?)
                  '("epoch=0-step=2.ckpt" "epoch=1-step=4.ckpt" "epoch=2-step=6.ckpt" "last.ckpt")))

  (define-trainer Late (net saver dir)
    (define-init (d) (set! net (Linear 2 1)) (set! dir d))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (set! saver (model-checkpoint #:dirpath dir)) saver))

  (test-case "C1: a callback is a layer, so a field that held none cannot take one later"
    (with-temporary-directory (dir #:template "late-~a")
      (check-exn #rx"set! cannot put a layer, parameter or buffer in a field that held none"
                 (lambda () (fit (Late dir) (toy-loader 4) #:max-epochs 1 #:logger #f))))))
