#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         "fixture-datasets.rkt")

(provide accuracy-observer
         chapter-on-fixtures)

(define-namespace-anchor anchor)
(define-runtime-path fixture-datasets "fixture-datasets.rkt")

(define replaced
  '(torch/scribblings/examples/05-mnist torch/vision/cifar10 torch/vision/mnist))

(define (replacing resolve)
  (case-lambda
    [(name from-namespace) (resolve name from-namespace)]
    [(path relative-to stx load?)
     (resolve (if (memq path replaced) fixture-datasets path)
              relative-to stx load?)]))

(define (chapter-on-fixtures name export)
  (define source
    (collection-file-path (format "~a.rkt" name) "torch" "scribblings" "examples"))
  (define declared
    (make-resolved-module-path (string->symbol (string-append name "-on-fixtures"))))
  (parameterize ([current-namespace (namespace-anchor->empty-namespace anchor)]
                 [current-module-name-resolver
                  (replacing (current-module-name-resolver))])
    (parameterize ([current-module-declare-name declared])
      ((current-load) source (string->symbol name)))
    (dynamic-require declared export)))
