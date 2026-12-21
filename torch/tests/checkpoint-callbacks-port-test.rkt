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
           (only-in "../nn.rkt" layer?)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (submod ".." scenario)
           (only-in "private/checkpoint-kit.rkt" Small)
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
      (check-false (file-exists? saved) "the next fit with the same instance deleted it"))))
