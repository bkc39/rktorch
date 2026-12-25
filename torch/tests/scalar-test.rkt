#lang racket/base

(module+ test
  (require rackunit
           (prefix-in g:
                      (only-in "../generated.rkt"
                               add-scalar clamp foreach-div-scalarlist! foreach-mul-scalar!
                               mul-scalar! pow-tensor-scalar rsub-scalar))
           (only-in "../main.rkt" dtype tensor tensor->list))

  (define no-double-holds (add1 (expt 2 53)))
  (define largest (sub1 (expt 2 63)))
  (define smallest (- (expt 2 63)))

  (define (check-refused op-name call)
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? (format "^~a: contract violation" (regexp-quote op-name))
                                     (exn-message e))))
               call))

  (test-case "an exact integer crosses unrounded and keeps an integer tensor's dtype"
    (for ([n (list 2 0 -1 no-double-holds (- no-double-holds) largest smallest)])
      (define sum (g:add-scalar (tensor '(0)) n 1))
      (check-equal? (dtype sum) 'int64)
      (check-equal? (tensor->list sum) (list n)))
    (check-equal? (tensor->list (g:clamp (tensor '(0 9)) no-double-holds #f))
                  (list no-double-holds no-double-holds))
    (check-equal? (tensor->list (g:pow-tensor-scalar (tensor '(3)) 33)) (list (expt 3 33))))

  (test-case "any other real crosses as a double"
    (for ([x '(0.5 1/2)])
      (define sum (g:add-scalar (tensor '(1 2)) x 1))
      (check-equal? (dtype sum) 'float32)
      (check-equal? (tensor->list sum) '(1.5 2.5)))
    (check-equal? (dtype (g:add-scalar (tensor '(1)) 2.0 1)) 'float32)
    (check-equal? (tensor->list (g:clamp (tensor '(1.0)) +inf.0 #f)) '(+inf.0))
    (check-equal? (tensor->list (g:add-scalar (tensor '(1.0)) +nan.0 1)) '(+nan.0)))

  (test-case "a uint8 result wraps, and rsub subtracts before it does"
    (define pixels (tensor '(1 2 3) #:dtype 'uint8))
    (define difference (g:rsub-scalar pixels 2 1))
    (check-equal? (dtype difference) 'uint8)
    (check-equal? (tensor->list difference) '(1 0 255))
    (check-equal? (tensor->list (g:rsub-scalar pixels 2.0 1)) '(1.0 0.0 -1.0)))

  (test-case "an integer outside 64 bits, a boolean and #f are refused before the call, by the op"
    (define t (tensor '(1 2)))
    (for ([v (list (expt 2 63) (sub1 smallest) #t #f 'one)])
      (check-refused "add-scalar" (lambda () (g:add-scalar t v 1)))
      (check-refused "add-scalar" (lambda () (g:add-scalar t 1 v)))
      (check-refused "mul-scalar!" (lambda () (g:mul-scalar! t v))))
    (check-equal? (tensor->list t) '(1 2))
    (for ([v (list (expt 2 63) #t)])
      (check-refused "clamp" (lambda () (g:clamp t v #f)))))

  (test-case "each element of a Scalar list keeps its own exactness"
    (define ts (list (tensor '(1.0)) (tensor '(1.0))))
    (check-equal? (map tensor->list (g:foreach-div-scalarlist! ts '(2 0.5))) '((0.5) (2.0)))
    (check-refused "foreach-div-scalarlist!"
                   (lambda () (g:foreach-div-scalarlist! ts (list 1 (expt 2 63)))))
    (check-refused "foreach-div-scalarlist!" (lambda () (g:foreach-div-scalarlist! ts '(1 #f))))
    (check-equal? (map tensor->list (g:foreach-mul-scalar! (list (tensor '(1))) no-double-holds))
                  (list (list no-double-holds)))))
