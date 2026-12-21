#lang racket/base

(module+ test
  (require (only-in racket/list take)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" tensor-dataset)
           (only-in "../main.rkt" * + - lt make-generator narrow randn shape tensor to-dtype)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/probe-world.rkt"
                    classes indexed-loader labels-of tiny-evaluator tiny-fit)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr collecting-logger
                    collecting-steps warnings-matching)
           (only-in "private/within.rkt" bounded-test))

  (define informative '(0 32 8 40 16 24))

  (define quality-images
    (tensor-dataset (tensor (for/list ([i (in-range 48)])
                              (cons (exact->inexact i)
                                    (for/list ([c (in-range classes)])
                                      (if (= c (modulo i classes)) 1.0 0.0)))))
                    (tensor (labels-of 48))))

  (define ((graded-forward epoch) _tr x)
    (define known?
      (~> (narrow x 1 0 1) (lt (list-ref informative (unbox epoch))) (to-dtype 'float32)))
    (define noise (randn (car (shape x)) classes #:generator (make-generator 3)))
    (+ (* 9.0 known? (narrow x 1 1 classes)) (* (- 1.0 known?) noise)))

  (define (checkpointed #:every [n 2] #:val [val #f] #:fit-args [fit-args '()]
                        #:epochs [epochs 6] . saver-args)
    (with-temporary-directory (dir #:template "probe-saver-~a")
      (define epoch (box 0))
      (define l (collecting-logger))
      (define saver
        (keyword-apply model-checkpoint
                       (map car saver-args) (map cdr saver-args) '()
                       #:dirpath dir #:filename "{epoch}" #:auto-insert-metric-name? #f
                       #:monitor 'probe/val-acc #:mode 'max))
      (define clock
        (lambda-callback #:state-key "clock"
                         #:on-train-epoch-start (lambda (r) (set-box! epoch (run-epoch r)))))
      (define-values (_r warnings)
        (call-with-logged-warnings
         (lambda ()
           (call-with-quiet-stderr
            (lambda ()
              (keyword-apply tiny-fit (map car fit-args) (map cdr fit-args) '()
                             #:max-epochs epochs #:logger l #:val val
                             #:callbacks
                             (list clock
                                   (tiny-evaluator quality-images #:every-n-epochs n
                                                   #:forward (graded-forward epoch)
                                                   #:floors '())
                                   saver)))))))
      (define kept
        (for/hash ([(path score) (in-hash (model-checkpoint-best-k-models saver))])
          (match-define (list _ digits) (regexp-match #rx"([0-9]+)[.]ckpt$" path))
          (values (string->number digits) score)))
      (define probed
        (for/hash ([row (in-list (collecting-steps l))]
                   #:when (hash-has-key? (cdr row) 'probe/val-acc))
          (values (hash-ref (cdr row) 'epoch) (hash-ref (cdr row) 'probe/val-acc))))
      (values kept probed warnings)))

  (define (best-of probed k)
    (for/hash ([entry (in-list (~> (hash->list probed) (sort > #:key cdr) (take k)))])
      (values (car entry) (cdr entry))))

  (define (val-loader) (indexed-loader 8 #:shuffle? #f))

  (bounded-test "P8: a model-checkpoint at the probe's cadence keeps the best probed epochs"
    (for ([val (in-list (list #f (val-loader)))])
      (define-values (kept probed warnings)
        (checkpointed #:val val '(#:every-n-epochs . 2) '(#:save-top-k . 2)))
      (check-equal? (sort (hash-keys probed) <) '(1 3 5))
      (check-equal? (length (hash-values probed)) 3)
      (check-equal? kept (best-of probed 2))
      (check-equal? (sort (hash-keys kept) <) '(1 3))
      (check-equal? (warnings-matching #rx"probe/val-acc" warnings) '())))

  (bounded-test "P8: a last epoch off the paired cadence is probed and not saved"
    (define-values (kept probed _warnings)
      (checkpointed #:epochs 5 '(#:every-n-epochs . 2) '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys probed) <) '(1 3 4))
    (check-equal? (sort (hash-keys kept) <) '(1 3)))

  (bounded-test "P8: between probes an unpaired model-checkpoint reads the last value"
    (define-values (kept probed warnings) (checkpointed '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys kept) <) '(1 2 3 4 5))
    (for ([(epoch score) (in-hash kept)])
      (check-equal? score (hash-ref probed (if (odd? epoch) epoch (sub1 epoch)))
                    (format "epoch ~a" epoch)))
    (check-equal? (length (warnings-matching #rx"probe/val-acc" warnings)) 1))

  (bounded-test "P8: an unpaired model-checkpoint raises in a validating fit before any probe"
    (check-exn #rx"probe/val-acc"
               (lambda () (checkpointed #:val (val-loader) '(#:save-top-k . -1)))))

  (bounded-test "P8: #:save-on-train-epoch-end #t reads the epoch's own probe"
    (define-values (kept probed _warnings)
      (checkpointed #:every 1 #:val (val-loader) #:epochs 4
                    #:fit-args '((#:check-val-every-n-epoch . 2))
                    '(#:save-on-train-epoch-end . #t) '(#:save-top-k . -1)))
    (check-equal? (sort (hash-keys kept) <) '(0 1 2 3))
    (check-equal? kept probed)))
