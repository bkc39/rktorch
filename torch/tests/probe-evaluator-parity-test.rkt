#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/string string-contains?)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt"
                    * + - / clamp gelu index-select make-generator manual-seed! randn reshape tensor
                    tensor->list to-dtype zeros)
           (only-in "../nn.rkt"
                    Flatten Linear Sequential cross-entropy parameters sgd state-dict)
           (only-in "../nn/safetensors.rkt" write-safetensors!)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/python-env.rkt"
                    call-with-python-env python-check python-module-available?)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" within))

  (define classes 10)
  (define per-class 5)
  (define n 300)

  (define labels (tensor (for/list ([i (in-range n)]) (modulo i classes))))

  (define images
    (let ([g (make-generator 5)])
      (~> (randn classes 3 4 4 #:generator g)
          (index-select 0 labels)
          (* 22.0)
          (+ (* 45.0 (randn n 3 4 4 #:generator g)))
          (+ 128.0)
          (clamp #:min 0.0 #:max 255.0)
          (to-dtype 'uint8))))

  (define mean (tensor '(((0.4914)) ((0.4822)) ((0.4465)))))
  (define std (tensor '(((0.2470)) ((0.2435)) ((0.2616)))))

  (define (normalised x)
    (~> (to-dtype x 'float32) (/ 255.0) (- mean) (/ std)))

  (define-trainer Classifier (encoder head)
    (define-init ()
      (set! encoder (Sequential (Flatten) (Linear 48 16) gelu))
      (set! head (Linear 16 classes)))
    (define-forward (x) (encoder (normalised x)))
    (define-optimizers (sgd (append (parameters encoder) (parameters head)) #:lr 0.5))
    (define-training-step (x y) (~> (normalised x) encoder head (cross-entropy y))))

  (define (twin-results tr)
    (with-temporary-directory (dir #:template "probe-twin-~a")
      (define payload (build-path dir "payload.safetensors"))
      (write-safetensors! 'probe-evaluator-parity-test payload
                          (append (state-dict tr)
                                  (list (cons "images" (to-dtype images 'float32))
                                        (cons "labels" labels))))
      (call-with-python-env #:env (list (cons "RKTORCH_PROBE_PAYLOAD" (path->string payload)))
                            (lambda () (python-check "probe_evaluator_twin.py")))))

  (define (row-names rows)
    (for/list ([row (in-list rows)])
      (match-define (cons step metrics) row)
      (cons step (sort (hash-keys metrics) symbol<?))))

  (define (tolerance key)
    (define name (symbol->string key))
    (cond
      [(string-contains? name "knn") 1e-6]
      [(string-contains? name "weight-decay") 1e-9]
      [(string-contains? name "train-acc") (/ 1.0 (- n (* classes per-class)))]
      [(string-contains? name "-over-") (/ 2.0 (* classes per-class))]
      [else (/ 1.0 (* classes per-class))]))

  (define (check-parity)
    (manual-seed! 0)
    (define tr (Classifier))
    (define twin (twin-results tr))
    (check > (hash-ref twin 'smallest_gap) 1e-5
           "the 20th and 21st neighbours' similarities differ wherever their labels do")
    (define dataset (tensor-dataset images labels))
    (define-values (_fit select)
      (probe-split (probe-dataset tr dataset #:pool #f) #:select-per-class per-class))
    (check-equal? (tensor->list (probe-dataset-indices select)) (hash-ref twin 'select)
                  "the select split's rows")
    (define l (collecting-logger))
    (fit tr (dataloader dataset #:batch-size 50) #:max-epochs 3 #:logger l
         #:callbacks (list (probe-evaluator dataset #:pool #f #:select-per-class per-class
                                            #:every-n-epochs 2)))
    (define rows (collecting-steps l))
    (define twin-rows
      (for/list ([row (in-list (hash-ref twin 'rows))])
        (cons (hash-ref row 'step) (hash-ref row 'metrics))))
    (check-equal? (row-names rows) (row-names twin-rows) "the rows' steps and keys")
    (for ([row (in-list rows)] [twin-row (in-list twin-rows)])
      (match-define (cons step metrics) row)
      (for ([(key want) (in-hash (cdr twin-row))])
        (check-= (hash-ref metrics key) want (+ 1e-6 (tolerance key))
                 (format "~a at step ~a" key step)))))

  (cond
    [(not (python-module-available? "lightning"))
     (displayln "[probe-evaluator-parity-test] skipped: python3 has no lightning")]
    [else
     (test-case "the evaluator logs what a Lightning callback running 19_dino.py's probes logs"
       (within 600 check-parity))]))
