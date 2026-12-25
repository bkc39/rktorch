#lang racket/base

(module+ test
  (require rackunit
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../foreign/raw/collector.rkt" collect-and-wait!)
           (only-in "../main.rkt" narrow ones)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/prediction-world.rkt" Answering inputs shard-files)
           (only-in "private/within.rkt" bounded-test))

  (define width 65536)
  (define batch-bytes (* 4 width))
  (define slack 4096)

  (define (live-bytes)
    (cond [(assoc (cpu-device) (native-memory-use)) => cdr]
          [else 0]))

  (define (settled-bytes)
    (check-true (collect-and-wait!) "collection drained")
    (live-bytes))

  (define (growth answer bytes-now #:batches n #:size size #:fail-at [fail-at #f])
    (define baseline #f)
    (define seen '())
    (define end #f)
    (define (note! _r . _) (set! seen (cons (- (bytes-now) baseline) seen)))
    (with-temporary-directory (dir #:template "predictions-~a")
      (define result
        (with-handlers ([(lambda (e) (and fail-at (exn:fail? e))) (lambda (_) 'failed)])
          (predict (Answering (lambda (_net i _x)
                                (when (equal? i fail-at) (error 'step "planned failure"))
                                (answer i)))
                   (inputs n)
                   #:return-predictions? #f
                   #:callbacks
                   (list (lambda-callback #:on-predict-start
                                          (lambda (_r) (set! baseline (bytes-now))))
                         (prediction-writer dir #:max-shard-size size)
                         (lambda-callback #:on-predict-batch-end note!
                                          #:on-predict-end
                                          (lambda (_r) (set! end (- (bytes-now) baseline))))))))
      (values result (reverse seen) (or end (- (bytes-now) baseline)) (shard-files dir))))

  (define (check-within grown bound)
    (for ([extra (in-list grown)] [i (in-naturals)])
      (check-true (<= extra (+ bound slack))
                  (format "batch ~a: ~a live bytes over the baseline, bound ~a" i extra bound))))

  (bounded-test "P7: live bytes stay within a shard and a batch, and the result is void"
    (for ([held '(1 2 3)])
      (define-values (result grown end files)
        (growth (lambda (_i) (ones width)) settled-bytes #:batches 10 #:size (* held batch-bytes)))
      (check-pred void? result)
      (check-equal? (length files) (ceiling (/ 10 held)))
      (check-within grown (* (add1 held) batch-bytes))
      (check-within (list end) 0)))

  (define kept (ones width))

  (bounded-test "P7: a written shard is freed at once, not at a collection"
    (define-values (_result grown end _files)
      (growth (lambda (_i) kept) live-bytes #:batches 12 #:size (* 2 batch-bytes)))
    (check-equal? (length grown) 12)
    (check-within grown (* 2 batch-bytes))
    (check-within (list end) 0))

  (bounded-test "P7: a batch over the limit is written at once, from the output itself"
    (define at-write '())
    (define writing-from #f)
    (define (note-write! _who path modes)
      (when (and path writing-from (memq 'write modes))
        (set! at-write (cons (- (live-bytes) writing-from) at-write))))
    (define (answer _i)
      (set! writing-from (live-bytes))
      kept)
    (for ([size (list 1 (quotient batch-bytes 2) (sub1 batch-bytes))])
      (define-values (result grown _end files)
        (parameterize ([current-security-guard
                        (make-security-guard (current-security-guard) note-write! void)])
          (growth answer live-bytes #:batches 5 #:size size)))
      (check-pred void? result)
      (check-equal? (length grown) 5)
      (check-within grown 0)
      (check-equal? (length files) 5))
    (check-true (>= (length at-write) 15))
    (check-within at-write 0))

  (bounded-test "P7: a failed predict frees what was waiting at once"
    (define-values (result grown end _files)
      (growth (lambda (_i) kept) live-bytes #:batches 6 #:size (* 9 batch-bytes) #:fail-at 5))
    (check-equal? result 'failed)
    (check-equal? (length grown) 5)
    (check-within (list end) 0))

  (bounded-test "P7: a small view of a large output holds only its own bytes"
    (define (small-view _i) (ones width))
    (define-values (_result grown _end _files)
      (growth (lambda (i) (narrow (small-view i) 0 1 1)) settled-bytes
              #:batches 8 #:size (* 9 batch-bytes)))
    (check-within grown batch-bytes)))
