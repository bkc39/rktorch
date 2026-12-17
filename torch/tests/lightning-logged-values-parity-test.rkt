#lang racket/base

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/math exact-round)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-replace)
           (only-in racket/system system*)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" full ones)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/python-env.rkt" python python-module-available? with-python-env)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps))

  (define-runtime-path generator "python/lightning_logged_values.py")
  (define-runtime-path fixture-path "lightning-logged-values.rktd")

  (define fixture (file->value fixture-path))

  (define floats (list 0.1 (/ 1.0 3.0) 2.7 0.7 1e-3 5.3 0.9))

  (define kinds '(float int f32 f64 i64 mixed))

  (define (value kind k)
    (define x (list-ref floats (modulo k (length floats))))
    (case (if (eq? kind 'mixed) (list-ref '(float f32 f64 i64 int) (modulo k 5)) kind)
      [(float) x]
      [(int) (exact-round (* x 10))]
      [(f32) (full x #:dtype 'float32)]
      [(f64) (full x #:dtype 'float64)]
      [(i64) (full (exact-round (* x 10)) #:dtype 'int64)]))

  (define (named kind suffix)
    (string->symbol (format "~a_~a" kind suffix)))

  (define-trainer Logging (net)
    (define-init () (set! net (Linear 1 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.0))
    (define-training-step (x)
      (define at (run-global-step run))
      (for ([kind (in-list kinds)])
        (define v (value kind at))
        (log! (named kind "step") v #:on-step? #t #:on-epoch? #f)
        (for ([reduce (in-list '(mean sum min max))])
          (log! (named kind reduce) v #:on-step? #f #:on-epoch? #t #:reduce reduce))
        (log! (named kind "both") v #:on-step? #t #:on-epoch? #t)
        (log! (named kind "sized") v #:on-step? #f #:on-epoch? #t #:batch-size (add1 at)))
      (mse-loss (net x) x)))

  (define (lightning-key key)
    (string->symbol (string-replace (string-replace (symbol->string key) "-step" "_step")
                                    "-epoch" "_epoch")))

  (define (row-of metrics)
    (sort (for/list ([(k v) (in-hash metrics)] #:unless (eq? k 'epoch))
            (cons (symbol->string (lightning-key k)) v))
          string<? #:key car))

  (define (fitted #:callbacks [callbacks '()] #:ckpt-path [ckpt #f])
    (define logger (collecting-logger))
    (define r (fit (Logging) (dataloader (tensor-dataset (ones 7 1)) #:batch-size 3)
                   #:max-epochs 2 #:logger logger #:log-every-n-steps 1 #:callbacks callbacks
                   #:ckpt-path ckpt))
    (values (for/list ([s (in-list (collecting-steps logger))])
              (list (car s) (row-of (cdr s))))
            (row-of (run-metrics r))))

  (define (differences label ours theirs)
    (append
     (if (equal? (map car ours) (map car theirs)) '() (list (list label 'keys (map car ours))))
     (for*/list ([entry (in-list theirs)]
                 [mine (in-value (assoc (car entry) ours))]
                 #:unless (equal? mine entry))
       (list label (car entry) (and mine (cdr mine)) (cdr entry)))))

  (test-case "#623: every logged value is Lightning's .item(), bit for bit"
    (define-values (rows metrics) (fitted))
    (define expected-rows (hash-ref fixture 'rows))
    (check-equal? (map car rows) (map car expected-rows) "the rows' steps")
    (check-equal? (apply append
                         (for/list ([row (in-list rows)] [expected (in-list expected-rows)]
                                    [i (in-naturals)])
                           (differences (format "row ~a" i) (cadr row) (cadr expected))))
                  '()
                  "the rows")
    (check-equal? (for*/list ([entry (in-list (hash-ref fixture 'callback-metrics))]
                              [mine (in-value (assoc (car entry) metrics))]
                              #:unless (equal? mine entry))
                    (list (car entry) (and mine (cdr mine)) (cdr entry)))
                  '()
                  "callback_metrics"))

  (test-case "#623: a fit resumed in the middle of an epoch logs the values of an unbroken one"
    (with-temporary-directory (dir #:template "logged-resume-~a")
      (define path (build-path dir "mid.ckpt"))
      (define saver
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-global-step r) 2) (save-checkpoint! r path)))))
      (define-values (straight straight-metrics) (fitted #:callbacks (list saver)))
      (define-values (resumed metrics) (fitted #:ckpt-path path))
      (check-equal? resumed (filter (lambda (row) (>= (car row) 2)) straight))
      (check-equal? metrics straight-metrics)))

  (cond
    [(not (file-exists? generator))
     (displayln "[lightning-logged-values-parity-test] skipped: no generator (installed package)")]
    [(not (python-module-available? "lightning"))
     (displayln "[lightning-logged-values-parity-test] skipped: python3 has no lightning")]
    [else
     (test-case "the committed logged-values fixture is the generator's output"
       (with-temporary-directory (root #:template "lightning-logged-~a")
         (define out (build-path root "lightning-logged-values.rktd"))
         (define log (open-output-string))
         (define ok?
           (parameterize ([current-output-port log] [current-error-port log])
             (with-python-env (system* python "-I" generator out))))
         (check-true ok? (get-output-string log))
         (check-equal? (hash-remove (file->value out) 'torch) (hash-remove fixture 'torch)
                       "torch/tests/lightning-logged-values.rktd differs from the generator's output")))]))
