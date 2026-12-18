#lang racket/base

(module+ test
  (require rackunit
           (only-in "private/intra-op.rkt" intra-op-child)
           (only-in "private/python-env.rkt"
                    call-with-python-env python-check python-torch-available?))

  (define program
    '(begin
       (require (only-in torch num-threads set-num-threads!)
                (only-in torch/tests/private/intra-op loader-reads on-own-thread))
       (define (counts workers)
         (sort (car (loader-reads workers)) <))
       (define default (num-threads))
       (set-num-threads! 3)
       (define after-set (num-threads))
       (define fresh (on-own-thread num-threads))
       (define worker-counts (counts 2))
       (define w0-counts (counts 0))
       (write (hasheq 'default default
                      'after_set after-set
                      'fresh_thread fresh
                      'worker_counts worker-counts
                      'w0_counts w0-counts
                      'main_after_epoch (num-threads)))))

  (define expected
    (hasheq 'default 2
            'after_set 3
            'fresh_thread 3
            'worker_counts '(1)
            'w0_counts '(3)
            'main_after_epoch 3))

  (cond
    [(python-torch-available?)
     (test-case "P1: the thread counts PyTorch reads at OMP_NUM_THREADS=2"
       (define twin
         (call-with-python-env #:env '(("OMP_NUM_THREADS" . "2") ("MKL_NUM_THREADS" . #f))
                               (lambda () (python-check "num_threads.py"))))
       (check-equal? twin expected "PyTorch")
       (define-values (status answer stderr) (intra-op-child program))
       (check-equal? status 0 stderr)
       (check-equal? answer twin "rktorch"))]
    [else (displayln "[num-threads-parity-test] skipped: needs python3 `torch`")]))
