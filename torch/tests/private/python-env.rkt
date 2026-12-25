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

(define (mean-distance as bs)
  (/ (for/sum ([a (in-list as)] [b (in-list bs)]) (abs (- a b)))
     (length as)))

;; dev-tol: CPU is bit-stable (the CI-gating `tol`); CUDA is looser because
;; the two builds pick different cuDNN/cuBLAS algorithms
(define (check-training-twin label rel-path train-on device dev-tol
                             #:mean-tolerance [mean-tolerance #f])
  (define j
    (call-with-python-env
     #:env (list (cons "RKTORCH_PARITY_DEVICE" (symbol->string device)))
     (lambda () (python-result rel-path))))
  (define-values (losses flat-params) (train-on device))
  (check-against-twin label j losses flat-params device dev-tol
                      #:mean-tolerance mean-tolerance))

(define (check-against-twin label j losses flat-params device dev-tol
                            #:mean-tolerance [mean-tolerance #f])
  (define twin-losses (hash-ref j 'losses))
  (check-equal? (length losses) (length twin-losses)
                (format "~a[~a]: loss count" label device))
  (for ([r (in-list losses)]
        [p (in-list twin-losses)]
        [i (in-naturals)])
    (check-= r p dev-tol (format "~a[~a]: loss at step ~a" label device i)))
  (check-equal? (tensor-shape flat-params) (hash-ref j 'shape)
                (format "~a[~a]: parameter count" label device))
  (define host-params (tensor->list (to-device flat-params 'cpu)))
  (define twin-params (hash-ref j 'values))
  (for ([r (in-list host-params)]
        [p (in-list twin-params)]
        [i (in-naturals)]
        #:unless (<= (abs (- r p)) dev-tol))
    (check-= r p dev-tol
             (format "~a[~a]: parameter ~a parity" label device i)))
  (when mean-tolerance
    (check-= (mean-distance host-params twin-params) 0 mean-tolerance
             (format "~a[~a]: mean parameter distance" label device))))

(module+ test
  (require (only-in rackunit check-exn current-check-handler exn:test:check?
                    test-case)
           (only-in "../../main.rkt" tensor))

  (define twin (hasheq 'losses '(2.0 1.0) 'shape '(2) 'values '(0.5 -0.5)))

  (define (compare losses)
    (parameterize ([current-check-handler raise])
      (check-against-twin "two steps" twin losses (tensor '(0.5 -0.5)) 'cpu tol)))

  (test-case "a twin comparison needs as many losses as the twin has"
    (compare '(2.0 1.0))
    (for ([losses (in-list '((2.0) (2.0 1.0 0.5) ()))])
      (check-exn exn:test:check? (lambda () (compare losses))))))
