#lang racket/base

(module+ test
  (require (only-in compiler/find-exe find-exe)
           (only-in racket/future processor-count)
           (only-in racket/match match-define)
           rackunit
           (only-in "private/child.rkt" run-child)
           (only-in "private/wedge.rkt" call-with-process-deadline))

  (define batches 20)
  (define batch-size 128)
  (define bound-seconds 60)

  (define spinner
    `(begin
       (require (only-in racket/fixnum fx+ fxand))
       (for ([_ (in-range ,(processor-count))])
         (thread (lambda ()
                   (let spin ([i 0])
                     (spin (fxand (fx+ i 1) 1023))))
                 #:pool 'own))
       (sync never-evt)))

  (define (call-with-spinner thunk)
    (define load (make-custodian))
    (dynamic-wind
     (lambda ()
       (parameterize ([current-custodian load]
                      [current-subprocess-custodian-mode 'kill])
         (define-values (_sp out in err) (subprocess #f #f #f (find-exe) "-e" (format "~s" spinner)))
         (close-output-port in)
         (close-input-port out)
         (close-input-port err)))
     thunk
     (lambda () (custodian-shutdown-all load))))

  (define workload
    `(begin
       (require (only-in torch / ~> * rand select to-dtype)
                (only-in torch/data/loader dataloader define-dataset)
                (only-in torch/vision/transforms random-crop random-horizontal-flip))
       (define images
         (~> (rand ,(* batches batch-size) 3 32 32) (* 255) (to-dtype 'uint8)))
       (define-dataset cifar-like (images)
         #:length ,(* batches batch-size)
         #:ref (i)
         (~> (select images 0 i)
             (random-crop #:padding 4)
             random-horizontal-flip
             (to-dtype 'float32)
             (/ 255)))
       (define (epoch-seconds workers)
         (define start (current-inexact-monotonic-milliseconds))
         (for ([_batch (dataloader (cifar-like images) #:batch-size ,batch-size
                                   #:workers workers)])
           (void))
         (/ (- (current-inexact-monotonic-milliseconds) start) 1000.0))
       (write (list (epoch-seconds 0) (epoch-seconds 2)))))

  (cond
    [(< (processor-count) 4)
     (printf "[loader-stall-test] skipped: needs 4 processors, the host has ~a\n"
             (processor-count))]
    [else
     (test-case "S: 20 batches at workers 2 under a busy host within 60 s"
       (call-with-process-deadline
        120
        (lambda ()
          (define-values (status seconds stderr)
            (call-with-spinner
             (lambda ()
               (run-child workload
                          #:environment (list (cons "OMP_NUM_THREADS" #f)
                                              (cons "MKL_NUM_THREADS" #f))
                          #:within 110))))
          (check-equal? status 0 stderr)
          (match-define (list w0 w2) seconds)
          (printf "[loader-stall-test] steps/s under load: w0 ~a, w2 ~a\n"
                  (/ batches w0) (/ batches w2))
          (check-true (<= w2 bound-seconds)
                      (format "w2 took ~a s for ~a batches" w2 batches)))))]))
