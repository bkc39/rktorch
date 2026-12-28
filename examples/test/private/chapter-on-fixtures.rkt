#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         "fixture-datasets.rkt"
         "fixture-grids.rkt"
         "fixture-networks.rkt")

(provide accuracy-judge
         chapter-on-fixtures
         grid-maker
         resnet-maker
         training-rows
         unet-maker)

(define-namespace-anchor anchor)
(define-runtime-path fixture-datasets "fixture-datasets.rkt")
(define-runtime-path fixture-grids "fixture-grids.rkt")
(define-runtime-path fixture-networks "fixture-networks.rkt")

(define replacements
  (hash 'torch/scribblings/examples/05-mnist fixture-datasets
        'torch/vision/cifar10 fixture-datasets
        'torch/vision/diffusion fixture-networks
        'torch/vision/mnist fixture-datasets
        'torch/vision/ppm fixture-grids
        'torch/vision/resnet fixture-networks))

(define (replacing resolve)
  (case-lambda
    [(name from-namespace) (resolve name from-namespace)]
    [(path relative-to stx load?)
     (resolve (hash-ref replacements path path) relative-to stx load?)]))

(define (chapter-on-fixtures name export)
  (define source
    (collection-file-path (format "~a.rkt" name) "torch" "scribblings" "examples"))
  (define declared
    (make-resolved-module-path (string->symbol (string-append name "-on-fixtures"))))
  (parameterize ([current-namespace (namespace-anchor->empty-namespace anchor)]
                 [current-module-name-resolver
                  (replacing (current-module-name-resolver))])
    (unless (module-declared? declared)
      (parameterize ([current-module-declare-name declared])
        ((current-load) source (string->symbol name))))
    (dynamic-require declared export)))

(module+ test
  (require (only-in rackunit check-eq? check-pred))

  (define train (chapter-on-fixtures "10-dcgan" 'train-dcgan))
  (check-pred procedure? train)
  (check-eq? (chapter-on-fixtures "10-dcgan" 'train-dcgan) train))
