#lang racket/base

(module+ test
  (require (only-in json read-json)
           (only-in racket/dict in-dict)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/system system*)
           rackunit
           (only-in "../main.rkt" ones)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" host-bytes)
           (only-in "private/prediction-world.rkt"
                    Answering dtypes inputs named-entries shaped-outputs)
           (only-in "private/python-env.rkt"
                    python python-module-available? unpack with-python-env)
           (only-in "private/within.rkt" within))

  (define-runtime-path script "python/read_predictions.py")

  (define (python-read dir out)
    (define log (open-output-string))
    (define ok?
      (parameterize ([current-output-port log] [current-error-port log])
        (with-python-env (system* python "-I" script (path->string dir) (path->string out)))))
    (unless ok? (error 'read_predictions.py "failed:\n~a" (get-output-string log)))
    (call-with-input-file out read-json))

  (define (answer i)
    (define outputs (shaped-outputs i (list-ref dtypes (modulo i (length dtypes)))))
    (case (quotient i (length dtypes))
      [(0) (make-immutable-hasheq outputs)]
      [(1) (map cdr outputs)]
      [(2) (cdr (list-ref outputs (modulo i (length outputs))))]
      [else (hasheq 'odd (ones 3 #:dtype 'uint8) 'wide (ones 1 #:dtype 'float64)
                    '|a.b "c" λ| (ones 2))]))

  (define batches (add1 (* 3 (length dtypes))))

  (test-case "P9: Python's safetensors reads the same tensors by the documented names"
    (within
     240
     (lambda ()
       (cond
         [(not (file-exists? script))
          (displayln "skipped: no read_predictions.py (installed package)")]
         [(not (python-module-available? "safetensors.torch"))
          (displayln "skipped: no python3 with safetensors and torch")]
         [else
          (for ([size '(1 200 1000000)])
            (with-temporary-directory (root #:template "predictions-~a")
              (define dir (build-path root "out"))
              (define kept
                (predict (Answering (lambda (_net i _x) (answer i))) (inputs batches)
                         #:callbacks (list (prediction-writer dir #:max-shard-size size))))
              (define entries (named-entries kept))
              (define read (python-read dir (build-path root "read.json")))
              (define held (hash-ref read 'entries))
              (check-equal? (hash-count held) (length entries))
              (check-equal? (hash-ref (hash-ref read 'metadata) 'batches) batches)
              (for ([(name t) (in-dict entries)])
                (define j (hash-ref held (string->symbol name)))
                (check-equal? (host-bytes (unpack j (string->symbol (hash-ref j 'dtype))))
                              (host-bytes t)
                              name))))])))))
