#lang racket/base

(module+ test
  (require (only-in racket/list first second)
           rackunit
           (prefix-in g:
                      (only-in "../generated.rkt"
                               add-scalar! clone div-tensor-mode einsum fft-fftn gelu
                               quantile-scalar sum-dim-intlist view-as-real))
           "../main.rkt"
           (only-in "private/op-calls.rkt" crossings-of))

  (define (contents t)
    (list (dtype t) (shape t) (tensor->list t)))

  (define (integers . dims)
    (apply reshape (arange (apply * dims) #:dtype 'int64) dims))

  (test-case "an equation reaches einsum"
    (define a (integers 2 3))
    (define b (+ (integers 3 4) 5))
    (check-equal? (contents (g:einsum "ij,jk->ik" (list a b) #f)) (contents (@ a b)))
    (check-equal? (contents (g:einsum "ij->ji" (list a) #f)) (contents (transpose a 0 1))))

  (test-case "an absent rounding mode is no mode, and an empty one is refused"
    (define a (tensor '(7.0 -7.0)))
    (define b (tensor '(2.0 2.0)))
    (define (divided mode)
      (tensor->list (g:div-tensor-mode a b mode)))
    (check-equal? (map divided '(#f "floor" "trunc"))
                  '((3.5 -3.5) (3.0 -4.0) (3.0 -3.0)))
    (check-exn #rx"^div-tensor-mode: " (lambda () (divided ""))))

  (define-check (check-refused-before-crossing name expected thunk)
    (define crossings
      (crossings-of
       (lambda ()
         (check-exn (lambda (e)
                      (and (exn:fail:contract? e)
                           (regexp-match? (regexp (string-append "^" name ": contract violation"))
                                          (exn-message e))
                           (regexp-match? (regexp-quote (string-append "expected: " expected))
                                          (exn-message e))))
                    thunk))))
    (unless (zero? crossings)
      (fail-check (format "~a native calls" crossings))))

  (test-case "what is no string is refused before the native call"
    (define x (ones 2))
    (for ([v (in-list '(ij 3 #f #"ij"))])
      (check-refused-before-crossing "einsum" "string?" (lambda () (g:einsum v (list x) #f)))
      (check-refused-before-crossing "gelu" "string?" (lambda () (g:gelu x v))))
    (for ([v (in-list '(floor 3 #t #"floor"))])
      (check-refused-before-crossing "div-tensor-mode" "(or/c string? #f)"
                                     (lambda () (g:div-tensor-mode x x v)))))

  (test-case "every byte of a string arrives, and the next call is unharmed"
    (define x (tensor '(-1.0 0.0 1.0)))
    (define expected (tensor->list (g:gelu x "none")))
    (define million (make-string 1000000 #\n))
    (for ([v (in-list (list "" "tan\0h" "none\0" "é" "non" "nonee" million))])
      (check-exn #rx"^gelu: " (lambda () (g:gelu x v)))
      (check-exn #rx"^quantile-scalar: " (lambda () (g:quantile-scalar x 0.5 0 #f v)))
      (check-equal? (tensor->list (g:gelu x "none")) expected)))

  (test-case "a clone in any memory format is the tensor in a storage of its own"
    (define rows
      (list (list (integers 2 3) '(#f contiguous-format preserve-format))
            (list (integers 2 3 2 2) '(#f contiguous-format preserve-format channels-last))
            (list (integers 1 2 2 2 2)
                  '(#f contiguous-format preserve-format channels-last-3d))))
    (for* ([row (in-list rows)]
           [t (in-value (first row))]
           [memory-format (in-list (second row))])
      (define before (contents t))
      (define copied (g:clone t memory-format))
      (check-equal? (contents copied) before (format "~a" memory-format))
      (g:add-scalar! copied 1 1)
      (check-equal? (contents t) before (format "~a shares its storage" memory-format))))

  (test-case "a format the rank does not allow is PyTorch's error, and an unknown one ours"
    (define x (ones 2 2))
    (check-exn #rx"^clone: " (lambda () (g:clone x 'channels-last)))
    (for ([v (in-list '(channels_last sparse 2 "channels-last"))])
      (check-refused-before-crossing "clone" "(or/c 'contiguous-format"
                                     (lambda () (g:clone x v)))))

  (define (energy t)
    (~> (* t t) sum item))

  (test-case "an orthonormal Fourier transform keeps the energy"
    (for ([seed (in-range 5)])
      (define x (randn 4 5 3 #:generator (make-generator seed)))
      (define given (energy x))
      (define (kept s dim)
        (~> (g:fft-fftn x s dim "ortho") g:view-as-real energy))
      (check-= (/ (kept #f #f) given) 1.0 1e-5)
      (check-= (/ (kept '(4 5) '(0 1)) given) 1.0 1e-5)
      (check-= (/ (energy (g:view-as-real (g:fft-fftn x #f #f #f))) given) 60.0 1e-3)))

  (test-case "a dtype argument takes every numeric dtype"
    (for ([d (in-list '(float32 float64 int64 uint8 float16 bfloat16))])
      (check-equal? (dtype (g:sum-dim-intlist (ones 2 2) #f #f d)) d))))
