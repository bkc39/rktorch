#lang racket/base

(module+ test
  (require (only-in racket/sequence sequence->list)
           rackunit
           (only-in "../main.rkt" ones zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in (submod "../train/prediction-writer.rkt" private) current-entry-limit)
           (only-in "../train/private/format.rkt" current-header-limit)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/prediction-world.rkt"
                    Answering files-in inputs shard-files shard-name)
           (only-in "private/safetensors-reader.rkt" read-safetensors)
           (only-in "private/within.rkt" bounded-test))

  (define (predicted dir answer n)
    (predict (Answering (lambda (_net i _x) (answer i))) (inputs n)
             #:callbacks (list (prediction-writer dir))))

  (define (entry-counts dir)
    (for/list ([name (in-list (shard-files dir))])
      (hash-count (read-safetensors (build-path dir name)))))

  (define (check-counts limit sizes expected)
    (with-temporary-directory (dir #:template "predictions-~a")
      (define (answer i) (build-list (list-ref sizes i) (lambda (k) (zeros (modulo k 2)))))
      (define kept
        (parameterize ([current-entry-limit limit]) (predicted dir answer (length sizes))))
      (check-equal? (entry-counts dir) expected (format "~a at ~a" sizes limit))
      (check-equal? (comparable (sequence->list (in-predictions dir))) (comparable kept))))

  (bounded-test "a file holds at most the entry limit, or one batch"
    (check-counts 6 '(3 3 3 3 3) '(6 6 3))
    (check-counts 5 '(3 3 3) '(3 3 3))
    (check-counts 7 '(3 3 1 1) '(7 1))
    (check-counts 4 '(2 9 0 2 2 1) '(2 9 4 1))
    (check-counts 1 '(1 1) '(1 1)))

  (bounded-test "a header over safetensors' limit raises and leaves no file"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define (answer i) (if (= i 1) (build-list 50 (lambda (_) (ones 1))) (ones 1)))
      (check-exn #rx"prediction-writer: .*100 MB.*predictions-00002.*entries: 50"
                 (lambda ()
                   (parameterize ([current-entry-limit 10] [current-header-limit 1000])
                     (predicted dir answer 3))))
      (check-equal? (files-in dir) (list (shard-name 1))))))
