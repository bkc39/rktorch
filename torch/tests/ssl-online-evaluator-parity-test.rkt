#lang racket/base

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/list append*)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/system system*)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" copy! tensor tensor->list with-no-grad)
           (only-in "../nn.rkt" Linear child-ref cross-entropy parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/python-env.rkt" python python-module-available? with-python-env)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" within))

  (define-runtime-path generator "python/ssl_online_twin.py")
  (define-runtime-path fixture-path "ssl-online-twin.rktd")

  (define fixture (file->value fixture-path))

  (define (field key) (hash-ref fixture key))

  (define lightning-names
    #hasheq((online_train_acc . online/train-acc)
            (online_train_loss . online/train-loss)
            (online_val_acc . online/val-acc)
            (online_val_loss . online/val-loss)
            (epoch . epoch)))

  (define (load-linear! layer saved)
    (with-no-grad
      (for ([p (in-list (parameters layer))] [key (in-list '(weight bias))])
        (copy! p (tensor (hash-ref saved key))))))

  (define (linear-lists layer)
    (match-define (list weight bias) (parameters layer))
    (hasheq 'weight (tensor->list weight) 'bias (tensor->list bias)))

  (define (flat saved)
    (hash-set saved 'weight (append* (hash-ref saved 'weight))))

  (define-trainer Twin (encoder head)
    (define-init ()
      (set! encoder (Linear 6 (field 'z-dim)))
      (set! head (Linear (field 'z-dim) (field 'classes))))
    (define-optimizers (sgd (append (parameters encoder) (parameters head)) #:lr 0.1))
    (define-training-step (x y)
      (define z (encoder x))
      (values (~> z head (cross-entropy y)) z))
    (define-validation-step (x _y)
      (encoder x)))

  (define (evaluator)
    (ssl-online-evaluator (field 'z-dim) #:classes (field 'classes) #:lr (field 'lr)
                          #:seed (field 'head-seed)
                          #:val-features (lambda (out _x y) (values out y))))

  (define (close? a b tol)
    (cond
      [(pair? a)
       (and (pair? b) (= (length a) (length b)) (andmap (lambda (x y) (close? x y tol)) a b))]
      [else (~> (- a b) abs (<= tol))]))

  (test-case "the head drawn from #:seed is torch.manual_seed(seed); nn.Linear(z, c)"
    (check-equal? (linear-lists (child-ref (evaluator) "head")) (flat (field 'head-init))))

  (define (run-twin)
    (define tr (Twin))
    (define init (field 'trainer-init))
    (load-linear! (child-ref tr "encoder") (hash-ref init 'encoder))
    (load-linear! (child-ref tr "head") (hash-ref init 'head))
    (define cb (evaluator))
    (load-linear! (child-ref cb "head") (field 'head-init))
    (define heads '())
    (define spy
      (lambda-callback #:on-train-batch-end
                       (lambda (_r . _)
                         (set! heads (cons (linear-lists (child-ref cb "head")) heads)))))
    (define l (collecting-logger))
    (define (loader x y)
      (dataloader (tensor-dataset (tensor (field x)) (tensor (field y)))
                  #:batch-size (field 'batch-size)))
    (fit tr (loader 'x 'y) #:val (loader 'val-x 'val-y)
         #:max-epochs (field 'epochs) #:logger l #:log-every-n-steps 1
         #:callbacks (list cb spy))
    (values (collecting-steps l) (reverse heads)))

  (define (twin-rows)
    (for/list ([row (in-list (field 'rows))])
      (cons (hash-ref row 'step)
            (for/hasheq ([(key v) (in-hash (hash-ref row 'metrics))])
              (values (hash-ref lightning-names key) v)))))

  (define (row-shape rows)
    (for/list ([row (in-list rows)])
      (cons (car row) (~> (cdr row) hash-keys (sort symbol<?)))))

  (test-case "the online head trains and logs as pl_bolts' SSLOnlineEvaluator does"
    (within 120
      (lambda ()
        (define-values (rows heads) (run-twin))
        (define expected (twin-rows))
        (check-equal? (row-shape rows) (row-shape expected) "the rows' steps and keys")
        (check-equal? (length (filter (lambda (row) (hash-has-key? (cdr row) 'online/val-acc))
                                      rows))
                      (field 'epochs)
                      "one online/val row per epoch")
        (for* ([(row want) (in-parallel rows expected)]
               [(key v) (in-hash (cdr want))])
          (define what (format "~a at step ~a" key (car row)))
          (define got (hash-ref (cdr row) key))
          (check-= got v (if (memq key '(epoch online/train-acc)) 0 1e-5) what))
        (check-equal? (length heads) (length (field 'heads)))
        (for ([head (in-list heads)] [want (in-list (map flat (field 'heads)))] [i (in-naturals)])
          (for ([key (in-list '(weight bias))])
            (check-true (close? (hash-ref head key) (hash-ref want key) 1e-5)
                        (format "the head's ~a after step ~a" key i)))))))

  (define (generated v) (hash-remove (hash-remove v 'torch) 'lightning))

  (cond
    [(not (file-exists? generator))
     (displayln "[ssl-online-evaluator-parity-test] skipped regeneration: no generator")]
    [(not (python-module-available? "lightning"))
     (displayln "[ssl-online-evaluator-parity-test] skipped regeneration: no lightning")]
    [else
     (test-case "the committed fixture is the twin's output"
       (within 300
         (lambda ()
           (with-temporary-directory (root #:template "ssl-online-twin-~a")
             (define out (build-path root "ssl-online-twin.rktd"))
             (define log (open-output-string))
             (define ok?
               (parameterize ([current-output-port log] [current-error-port log])
                 (with-python-env (system* python "-I" generator out))))
             (check-true ok? (get-output-string log))
             (check-equal? (generated (file->value out)) (generated fixture))))))]))
