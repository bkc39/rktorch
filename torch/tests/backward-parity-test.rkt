#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?))

  (define (leaf rows)
    (tensor rows #:requires-grad? #t))

  (define (check-passes case)
    (match-define (hash* ['dtype d] ['a left] ['b right] ['gradients (and gradients (cons again _))]
                         ['after after]
                         ['released released])
      case)
    (define a (leaf left))
    (define b (leaf right))
    (define product (@ a b))
    (define y (+ (* product product) (sum b)))
    (define (given rows)
      (to (tensor rows) (string->symbol d)))
    (for ([g (in-list gradients)] [expected (in-list after)] [i (in-naturals)])
      (backward! y (given g) #:retain-graph? (< i 2))
      (check-equal? (list (tensor->list (grad a))
                          (tensor->list (grad b))
                          (symbol->string (dtype (grad a))))
                    expected
                    (format "~a, pass ~a" d i)))
    (check-true released)
    (check-exn #rx"^backward!: " (lambda () (backward! y (given again)))))

  (define (views)
    (define x (leaf '((1.0 2.0) (3.0 4.0))))
    (define g (ones 4))
    (for/list ([_ (in-range 3)])
      (backward! (view x -1) g #:retain-graph? #t)
      (list (tensor->list (grad x)) (tensor->list g))))

  (define (takes? output gradient)
    (define y (* (ones output #:requires-grad? #t) 2))
    (with-handlers ([exn:fail:contract? (lambda (_) #f)])
      (backward! y (ones gradient))
      #t))

  (cond
    [(not (python-torch-available?))
     (printf "[backward-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define j (python-check "backward.py"))
     (test-case "a gradient and a retained graph give PyTorch's gradients, pass after pass"
       (for-each check-passes (hash-ref j 'passes)))
     (test-case "through views alone, the gradient given is the leaf's gradient"
       (check-equal? (views) (hash-ref j 'views)))
     (test-case "an output takes a gradient of the shapes PyTorch takes"
       (for ([row (in-list (hash-ref j 'shapes))])
         (match-define (list output gradient taken?) row)
         (check-equal? (takes? output gradient) taken? (format "~a by ~a" output gradient))))]))
