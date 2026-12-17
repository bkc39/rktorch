#lang racket/base

(module+ test
  (require (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           (only-in "private/intra-op.rkt" intra-op-child linux-threads?))

  (define widths '(1 2 4))

  (define (child-answer program #:omp [omp #"3"])
    (define-values (status answer stderr) (intra-op-child program #:omp omp))
    (check-equal? status 0 stderr)
    answer)

  (define reads-program
    `(begin
       (require (only-in torch set-num-threads!)
                (only-in torch/tests/private/intra-op loader-reads native-counts))
       (define (at-each-width)
         (map loader-reads ',widths))
       (define first-widths (at-each-width))
       (define native (and native-counts (loader-reads 2 #:read native-counts)))
       (define w0 (loader-reads 0))
       (set-num-threads! 2)
       (write (list first-widths native w0 (at-each-width) (loader-reads 0)))))

  (test-case "H2: every worker reads 1, and the consumer at workers 0 reads main's count"
    (define one-each (make-list (length widths) '((1) (1))))
    (match-define (list first-widths native w0 later-widths later-w0)
      (child-answer reads-program))
    (check-equal? first-widths one-each "at W = 1, 2, 4, over two epochs and in-epochs")
    (when native
      (check-equal? native '(((1 1)) ((1 1))) "a worker's MKL and OpenMP counts"))
    (check-equal? w0 '((3) (3)) "workers 0 reads OMP_NUM_THREADS")
    (check-equal? later-widths one-each "after main sets 2")
    (check-equal? later-w0 '((2) (2)) "workers 0 after main sets 2"))

  (define (epoch-program main-count)
    `(begin
       (require (only-in torch + num-threads ones set-num-threads!)
                (only-in torch/data/loader dataloader define-dataset)
                (only-in torch/tests/private/intra-op on-own-thread))
       ,@(if main-count `((set-num-threads! ,main-count)) '())
       (define-dataset adding ()
         #:length 2
         #:ref (_i)
         (let ([x (ones ,(expt 2 22))])
           (+ x x)
           0))
       (for ([_batch (dataloader (adding) #:workers 2 #:collate values)])
         (void))
       (write (list (num-threads) (on-own-thread num-threads)))))

  (test-case "H4: a worker epoch that ran a parallel op leaves main and later threads alone"
    (check-equal? (child-answer (epoch-program #f)) '(3 3) "main never asked before")
    (check-equal? (child-answer (epoch-program 2)) '(2 2) "main at 2 first"))

  (define (parked-program op)
    `(begin
       (require (only-in torch + ones)
                (only-in torch/tests/private/intra-op
                         parked-threads start-collector-sweepers!))
       (define big (ones ,(expt 2 22)))
       (void (+ big big))
       (start-collector-sweepers!)
       (define operand ,op)
       (write (parked-threads (lambda () (+ operand operand)) #:workers 4))))

  (cond
    [(linux-threads?)
     (test-case "H5: four parked workers made no OpenMP teams"
       (define (arm op) (child-answer (parked-program op) #:omp #"4"))
       (define parallel (arm 'big))
       (define small (arm '(ones 8 8)))
       (match-define (list _ parked-parallel _) parallel)
       (match-define (list _ parked-small _) small)
       (check-true (<= (abs (- parked-parallel parked-small)) 2)
                   (format "parallel ~s, 8x8 ~s (before, parked, after)" parallel small))
       (for ([report (in-list (list parallel small))])
         (match-define (list before _ after) report)
         (check-true (<= (abs (- after before)) 1)
                     (format "back after the epoch joins: ~s" report))))]
    [else (displayln "[loader-threads-test] skipped H5: needs Linux's /proc/self/status")]))
