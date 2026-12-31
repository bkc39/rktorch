#lang racket/base

(module+ test
  (require (only-in racket/port call-with-output-string)
           (only-in racket/string string-join)
           (only-in rackunit test-case)
           resyntax/test/private/rackunit
           "resyntax-layer-rules.rkt")

  (define (program layer uses #:modules [modules '(torch/nn)])
    (code-block
     (call-with-output-string
      (lambda (out)
        (displayln "#lang racket/base" out)
        (writeln `(require torch ,@modules) out)
        (if (string? layer) (displayln layer out) (writeln layer out))
        (for ([use (in-list uses)])
          (writeln use out))))))

  (define (lines . text) (string-join text "\n"))

  (define uses
    '((manual-seed! 0)
      (define layer (Pair 2))
      (define (values-of m) (for/list ([p (in-parameters m)]) (tensor->list p)))
      (writeln (list (map car (state-dict layer)) (map car (named-children layer))))
      (writeln (values-of layer))
      (writeln (list (layer (ones 1 2)) (layer (ones 1 2))))
      (define copy (layer-copy layer))
      (with-no-grad (for ([p (in-parameters layer)]) (zero! p)))
      (writeln (list (copy (ones 1 2)) (layer (ones 1 2))))))

  (define pair
    '(define-layer (Pair n)
       (define-field a (Linear n n)) (define-field b (Linear n n))
       (define-forward (x) (tensor->list (b (a x))))))

  (define joined-pair
    (lines "(define-layer (Pair n)"
           "              (define-field* [a (Linear n n)] [b (Linear n n)])"
           "              (define-forward (x) (tensor->list (b (a x)))))"))

  (parameterize ([current-suite-under-test layer-rules])
    (test-case "adjacent fields become one define-field*"
      (for ([layer (in-list
                    (list pair
                          '(define-layer (Pair n)
                             (define-field* (a (Linear n n))) (define-field b (Linear n n))
                             (define-forward (x) (tensor->list (b (a x)))))))])
        (check-suite-refactors (program layer uses) (program joined-pair uses))))

    (test-case "fields apart, or a field that names a variable, stay as written"
      (check-suite-does-not-refactor
       (program '(define-layer (Apart n)
                   (define-field a 1) (define m 2) (define-field b 3)
                   (define-field n) (define-field m)
                   (define-forward (x) x))
                '())))

    (test-case "define-layer is known by its binding, not by its name"
      (check-suite-does-not-refactor
       (program (lines "(define-syntax-rule (define-layer header form ...) (tl header form ...))"
                       "(define-layer (Mine)"
                       "  (define-field a 1) (define-field b 2)"
                       "  (define-forward (x) (list a b)))")
                '((writeln ((Mine) 1)))
                #:modules '((only-in torch/nn [define-layer tl]
                                     define-field define-field* define-forward)))))

    (test-case "a module that does not import define-field* is not told to write it"
      (check-suite-does-not-refactor
       (program pair '() #:modules '((only-in torch/nn define-field define-forward define-layer
                                              Linear)))))))
