#lang racket/base

;; Shared python-subprocess infra for the PyTorch parity suites.

(require (only-in rackunit check-= check-equal?)
         (only-in "../../main.rkt" bytes->tensor tensor-shape tensor->list to-device)
         (only-in "python-process.rkt"
                  call-with-python-env python python-check python-cuda-available?
                  python-module-available? python-result python-torch-available? tol
                  with-python-env))

(provide python
         call-with-python-env
         with-python-env
         python-module-available?
         python-torch-available?
         python-cuda-available?
         python-result
         python-check
         check-training-twin
         tol
         unpack)

(define (hex->bytes s)
  (define out (make-bytes (quotient (string-length s) 2)))
  (for ([i (in-range (bytes-length out))])
    (bytes-set! out i (string->number (substring s (* 2 i) (+ 2 (* 2 i))) 16)))
  out)

;; a tensor a twin printed with pretrained_common.packed
(define (unpack j dtype)
  (bytes->tensor (hex->bytes (hash-ref j 'hex)) dtype (hash-ref j 'shape)))

;; dev-tol: CPU is bit-stable (the CI-gating `tol`); CUDA is looser because
;; the two builds pick different cuDNN/cuBLAS algorithms
(define (check-training-twin label rel-path train-on device dev-tol)
  (define j
    (call-with-python-env
     #:env (list (cons "RKTORCH_PARITY_DEVICE" (symbol->string device)))
     (lambda () (python-result rel-path))))
  (define-values (losses flat-params) (train-on device))
  (for ([r (in-list losses)]
        [p (in-list (hash-ref j 'losses))]
        [i (in-naturals)])
    (check-= r p dev-tol (format "~a[~a]: loss at step ~a" label device i)))
  (check-equal? (tensor-shape flat-params) (hash-ref j 'shape)
                (format "~a[~a]: parameter count" label device))
  (define host-params (to-device flat-params 'cpu))
  (for ([r (in-list (tensor->list host-params))]
        [p (in-list (hash-ref j 'values))]
        [i (in-naturals)])
    (check-= r p dev-tol
             (format "~a[~a]: parameter ~a parity" label device i))))
