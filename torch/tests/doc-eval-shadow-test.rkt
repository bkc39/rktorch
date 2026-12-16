#lang racket/base

(module+ test
  (require (only-in racket/list append-map remove-duplicates)
           (only-in racket/match match-define)
           rackunit
           (only-in torch/scribblings/common torch-eval train-eval))

  (define (exported-names library)
    (dynamic-require library (void))
    (define-values (variables syntaxes) (module->exports library))
    (for*/list ([phase+names (in-list (append variables syntaxes))]
                #:when (eqv? (car phase+names) 0)
                [name (in-list (cdr phase+names))])
      (car name)))

  (define (rebound-names evaluator libraries)
    (define names
      (remove-duplicates (append-map exported-names libraries)))
    (evaluator
     `(for/list ([name (in-list ',names)]
                 #:unless (identifier-binding (namespace-symbol->identifier name)))
        name)))

  (for ([spec (in-list `((probe.scrbl ,train-eval (torch torch/data/loader torch/nn torch/train))
                         (metrics.scrbl ,torch-eval (torch torch/nn))))])
    (match-define (list doc evaluator libraries) spec)
    (test-case (format "~a's examples leave the shared evaluator's library names alone" doc)
      (dynamic-require `(lib ,(format "torch/scribblings/~a" doc)) 'doc)
      (check-equal? (rebound-names evaluator libraries) '()))))
