#lang racket/base

(module+ test
  (require (only-in racket/file file->lines)
           (only-in racket/match match)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/set list->seteq set-empty? set-intersect set-subtract subset?)
           rackunit
           (only-in threading ~>>)
           (only-in torch/private/exports export-names)
           (only-in version/utils version<?)
           (only-in "private/parity-manifest.rkt" entry-name)
           (only-in "private/parity-tables.rkt" bound-ops))

  (define-runtime-path racket-base-names "../../codegen/racket-base-names.txt")
  (define names-written-by "9.3")

  (define (exports module)
    (list->seteq (export-names module)))

  (test-case "no generated name is one of racket/base's"
    (check-equal? (set-intersect (exports 'torch/generated) (exports 'racket/base))
                  (list->seteq '())))

  (test-case "the generator's list of racket/base names is this Racket's"
    (define listed (~>> racket-base-names file->lines (map string->symbol) list->seteq))
    (check-true (subset? (exports 'racket/base) listed))
    (check-true (or (version<? (version) names-written-by)
                    (set-empty? (set-subtract listed (exports 'racket/base))))))

  (test-case "torch exports no binding of the generated tier"
    (define torch-names (make-base-empty-namespace))
    (define (source name)
      (match (identifier-binding (namespace-symbol->identifier name))
        [(list* module _) (~>> module module-path-index-resolve resolved-module-path-name (format "~a"))]
        [_ ""]))
    (parameterize ([current-namespace torch-names])
      (namespace-require 'torch)
      (check-equal? (for/list ([name (in-list (export-names 'torch))]
                               #:when (regexp-match? #rx"/torch/generated/" (source name)))
                      name)
                    '())))

  (test-case "the manifest names what torch/generated exports"
    (check-equal? (list->seteq (map entry-name (bound-ops))) (exports 'torch/generated))))
