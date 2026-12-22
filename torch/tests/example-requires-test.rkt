#lang racket/base

(module+ test
  (require (only-in racket/file file->string find-files)
           (only-in racket/list append-map check-duplicates flatten remove-duplicates)
           (only-in racket/match match match-lambda)
           (only-in racket/path path-has-extension? path-only)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           (only-in "private/layer-definitions.rkt" read-module))

  (define-runtime-path tests-dir ".")

  (define tests-root (~> tests-dir simplify-path path->directory-path path->string))

  (define test-files
    (find-files (lambda (path) (path-has-extension? path #".rkt")) tests-root))

  (define relative-example-rx #px"\"(?:\\.\\./)+scribblings/examples/")

  (test-case "no source-tree test requires a literate example by relative path"
    (for ([file (in-list test-files)])
      (check-false (regexp-match? relative-example-rx (file->string file))
                   (format "~a: require the example by collection, from examples/test" file))))

  (define (test-module? path)
    (string-prefix? (path->string path) tests-root))

  (define (required-specs v)
    (match v
      [(cons (or 'quote 'quasiquote) _) '()]
      [(cons 'require specs) (flatten specs)]
      [(? list?) (append-map required-specs v)]
      [_ '()]))

  (define (by-relative-path? spec)
    (and (string? spec) (path-has-extension? spec #".rkt")))

  (define (modules-and-ways file way)
    (define (helper path way)
      (cons (cons path way) (modules-and-ways path way)))
    (append-map
     (match-lambda
       [(? symbol? (app symbol->string (regexp #rx"^torch/tests/(.*)$" (list _ name))))
        (helper (build-path tests-root (string-append name ".rkt")) 'collection)]
       [(? symbol? (app symbol->string (regexp #rx"^torch(/|$)"))) '((library . collection))]
       [(? by-relative-path? spec)
        (define path (~> (path-only file) (build-path spec) simplify-path))
        (if (test-module? path)
            (helper path way)
            (list (cons 'library way)))]
       [_ '()])
     (~> file read-module required-specs)))

  (define (reached-both-ways file)
    (~> file (modules-and-ways 'relative-path) remove-duplicates (check-duplicates #:key car)))

  (test-case "no test loads torch or a test helper both by collection and by path, even indirectly"
    (check-equal? (filter reached-both-ways test-files) '())))
