#lang racket/base

(module+ test
  (require (only-in racket/match match)
           rackunit
           (only-in "../main.rkt"
                    * ~> cuda-available? cuda-device mps-available? mps-device sum tensor to)
           (only-in "../train/private/book.rkt"
                    book-metric book-state host-reads make-book note-epoch! note-step! read-epoch!
                    read-groups read-steps! restore-book-state!))

  (define kinds
    (hasheq 'a '(mps float32) 'b '(cpu float64) 'c '(cpu float32) 'd '(mps float32)))

  (define (fake-groups . names)
    (read-groups names
                 #:device (lambda (n) (match (hash-ref kinds n) [(list dev _) dev]))
                 #:dtype (lambda (n) (match (hash-ref kinds n) [(list _ dt) dt]))))

  (test-case "each device is read once, in the widest dtype its own metrics hold"
    (check-equal? (fake-groups 'a 'b 'c 'd) '((mps float32 (a d)) (cpu float64 (b c))))
    (check-equal? (fake-groups 'b 'a) '((cpu float64 (b)) (mps float32 (a))))
    (check-equal? (fake-groups 'c 'a) '((cpu float32 (c)) (mps float32 (a)))))

  (define (scalar x dt) (~> (tensor (list x)) sum (to dt)))

  (define (published metrics)
    (define b (make-book))
    (for ([m (in-list metrics)])
      (match m [(list key v) (note-step! b 'train key v #t #f)]))
    (define before (host-reads))
    (define out (read-steps! b 'train))
    (list out (- (host-reads) before)))

  (test-case "float32 and float64 metrics on one device share one read"
    (check-equal? (published (list (list 'narrow (scalar 2.5 'float32))
                                   (list 'wide (scalar 0.25 'float64))))
                  (list (hasheq 'narrow 2.5 'wide 0.25) 1)))

  (test-case "an accelerator float32 metric beside a CPU float64 one reads each on its device"
    (for ([accel (in-list (list (and (cuda-available?) (cuda-device))
                                (and (mps-available?) (mps-device))))]
          #:when accel)
      (define fast (to (scalar 2.5 'float32) accel))
      (define wide (scalar 0.25 'float64))
      (for ([order (in-list (list (list (list 'fast fast) (list 'wide wide))
                                  (list (list 'wide wide) (list 'fast fast))))])
        (check-equal? (published order) (list (hasheq 'fast 2.5 'wide 0.25) 2)))))

  (test-case "a mean over weight 0, as only zero-row batches give, reads as NaN"
    (define b (make-book))
    (note-epoch! b 'train 'empty 0.0 0 'mean #t #f)
    (check-equal? (read-epoch! b 'train) (hasheq 'empty +nan.0)))

  (test-case "#623: numbers a state holds at double precision resume as float32"
    (define b (make-book))
    (define (ledger steps epoch closed)
      (hash "steps" steps "epoch" epoch "stepped" (hash) "latest" (hash) "closed" closed))
    (define (logged . fields) (apply hash "logger" #t "both" #f fields))
    (restore-book-state! b (hash)
                         (hash "train" (ledger (hash "pending" (logged "value" 0.1))
                                               (hash "acc" (logged "value" 0.30000000000000004
                                                                   "weight" 2 "reduce" 'sum))
                                               (hash "closed" 0.1))
                               "eval" (ledger (hash) (hash) (hash)))
                         #:close-train-epoch? #f #:abandon-eval-epoch? #f)
    (check-equal? (read-steps! b 'train) (hasheq 'pending 0.10000000149011612))
    (note-epoch! b 'train 'acc 0.9 1 'sum #t #f)
    (check-equal? (read-epoch! b 'train) (hasheq 'acc 1.2000000476837158))
    (check-equal? (book-metric b 'train 'closed #f) 0.1 "a closed value is kept as saved"))

  (test-case "#623: a float64 step value read before it is published resumes bit for bit"
    (define straight (make-book))
    (note-step! straight 'train 'wide (* (scalar 1.0 'float64) 0.1) #t #f)
    (check-equal? (book-metric straight 'train 'wide #f) 0.1)
    (define resumed (make-book))
    (restore-book-state! resumed (hash) (book-state straight)
                         #:close-train-epoch? #f #:abandon-eval-epoch? #f)
    (define before (host-reads))
    (check-equal? (read-steps! straight 'train) (hasheq 'wide 0.1))
    (check-equal? (host-reads) before "a value read for a monitor is not read again")
    (check-equal? (read-steps! resumed 'train) (hasheq 'wide 0.1))))
