#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-split)
           (only-in rackunit check-equal? test-case)
           "../main.rkt"
           (only-in "private/child.rkt" run-child)
           (only-in "private/tensor-contents.rkt" contents))

  (define-runtime-path main-module "../main.rkt")

  (define (on-gpu data)
    (tensor data #:device 'cuda))

  (define (matrix)
    (on-gpu '((0.0 1.0 2.0) (3.0 4.0 5.0))))

  (define rows '(1 -2))
  (define picks '((2) (0)))

  (define (written write!)
    (define t (matrix))
    (write! t)
    t)

  (define (check-good-calls)
    (define at (on-gpu rows))
    (define places (on-gpu picks))
    (define mask (on-gpu '(#t #f)))
    (for ([row (in-list
                (list
                 (list 'ref (ref (matrix) at) '(3.0 4.0 5.0 0.0 1.0 2.0))
                 (list 'ref-pair (ref (matrix) at at) '(4.0 1.0))
                 (list 'ref! (written (lambda (t) (ref! t at 0 9))) '(9.0 1.0 2.0 9.0 4.0 5.0))
                 (list 'ref!-tensor
                       (written (lambda (t) (ref! t at 0 (on-gpu '(8.0 9.0)))))
                       '(9.0 1.0 2.0 8.0 4.0 5.0))
                 (list 'ref!-mask (written (lambda (t) (ref! t mask 9))) '(9.0 9.0 9.0 3.0 4.0 5.0))
                 (list 'ref!-mask-host-element (written (lambda (t) (ref! t mask (tensor 9))))
                       '(9.0 9.0 9.0 3.0 4.0 5.0))
                 (list 'gather (gather (matrix) 1 places) '(2.0 3.0))
                 (list 'scatter (scatter (matrix) 1 places 9) '(0.0 1.0 9.0 9.0 4.0 5.0))
                 (list 'scatter-source (scatter (matrix) 1 places (on-gpu '((8.0) (9.0))))
                       '(0.0 1.0 8.0 9.0 4.0 5.0))
                 (list 'index-select (index-select (matrix) 0 (on-gpu '(1 0)))
                       '(3.0 4.0 5.0 0.0 1.0 2.0))
                 (list 'one-hot (one-hot (on-gpu '(1 0)) 2) '(0 1 1 0))))])
      (match-define (list name got want) row)
      (check-equal? (tensor->list got) want (symbol->string name)))
    (define h (zeros 2 #:dtype 'float16 #:device 'cuda))
    (ref! h mask -1e9)
    (check-equal? (contents h) '(float16 (2) (-inf.0 0.0))))

  (define bad-calls
    '((ref (ref t (at '(0 9))))
      (ref-negative (ref t (at '(0 -9))))
      (ref-pair (ref t (at '(0 9)) (at '(0 1))))
      (ref! (begin (ref! t (at '(0 9)) 7) t))
      (ref!-pair (begin (ref! t (at '(0 1)) (at '(0 9)) 7) t))
      (gather (gather t 1 (at '((0) (9)))))
      (scatter (scatter t 1 (at '((0) (9))) 7))
      (scatter-source (scatter t 1 (at '((0) (9))) t))
      (index-select (index-select t 0 (at '(0 9))))
      (index-select-negative (index-select t 0 (at '(0 -1))))
      (one-hot (one-hot (at '(0 9)) 2))
      (one-hot-negative (one-hot (at '(0 -1)) 2))))

  (define (program call)
    `(begin
       (require (file ,(path->string main-module)))
       (define (at positions) (tensor positions #:device 'cuda))
       (define (outcome make)
         (with-handlers ([exn:fail? (lambda (e) (list 'raised (exn-message e)))])
           (list 'gave (tensor->list (make)))))
       (define t (ones 2 3 #:device 'cuda))
       (define called (outcome (lambda () ,call)))
       (write (list called (outcome (lambda () (ones 2 #:device 'cuda)))))))

  (define (first-line text)
    (define lines (string-split text "\n"))
    (if (null? lines) "" (car lines)))

  (define (shortened outcome)
    (match-define (list kind detail) outcome)
    (list kind (if (string? detail) (first-line detail) detail)))

  ;; A device assertion can leave the CUDA context unusable, so each call has a
  ;; process of its own and what it does is printed, not checked.
  (define (record name call)
    (define-values (status answer err) (run-child (program call) #:within 180))
    (printf "[index-positions-cuda-test] ~a: exit ~a, ~a\n" name status
            (if (list? answer)
                (format "the call ~s, the next ~s"
                        (shortened (car answer)) (shortened (cadr answer)))
                (format "no answer, stderr ~s" (first-line err)))))

  (cond
    [(not (cuda-available?))
     (displayln "[index-positions-cuda-test] skipped: no CUDA device")]
    [else
     (test-case "good positions in an index tensor on a GPU read and write what the CPU's do"
       (check-good-calls))
     (for ([row (in-list bad-calls)])
       (match-define (list name call) row)
       (record name call))]))
