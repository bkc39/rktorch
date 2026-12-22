#lang racket/base

(module+ test
  (require (only-in racket/file file->string find-files)
           (only-in racket/list append-map flatten partition remove-duplicates)
           (only-in racket/match match)
           (only-in racket/path path-has-extension? path-only)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           (only-in "private/layer-definitions.rkt" read-module))

  (define-runtime-path tests-dir ".")

  (define relative-example-rx #px"\"(?:\\.\\./)+scribblings/examples/")

  (test-case "no source-tree test requires a literate example by relative path"
    (for ([file (in-list (find-files (lambda (p) (regexp-match? #rx"\\.rkt$" p)) tests-dir))])
      (check-false (regexp-match? relative-example-rx (file->string file))
                   (format "~a: require the example by collection, from examples/test" file))))

  (define tests-root (~> tests-dir simplify-path path->directory-path path->string))

  (define (test-module? path)
    (string-prefix? (path->string path) tests-root))

  (define (required-specs v)
    (match v
      [(cons (or 'quote 'quasiquote) _) '()]
      [(cons 'require specs) (flatten specs)]
      [(? list?) (append-map required-specs v)]
      [_ '()]))

  (define (by-collection? spec)
    (and (symbol? spec) (regexp-match? #rx"^torch(/|$)" (symbol->string spec))))

  (define (by-relative-path? spec)
    (and (string? spec) (path-has-extension? spec #".rkt")))

  (define needs-the-checkout (build-path tests-root "private" "python-env.rkt"))

  (define (ways-to-torch file)
    (define specs (~> file read-module required-specs))
    (define paths
      (for/list ([spec (in-list specs)] #:when (by-relative-path? spec))
        (~> (path-only file) (build-path spec) simplify-path)))
    (define-values (tests library) (partition test-module? paths))
    (remove-duplicates
     (append (if (ormap by-collection? specs) '(collection) '())
             (if (pair? library) '(relative-path) '())
             (append-map ways-to-torch (remove needs-the-checkout tests)))))

  (test-case "no test module reaches torch both by collection and by relative path, even indirectly"
    (check-equal? (for/list ([file (in-directory (string->path tests-root))]
                             #:when (path-has-extension? file #".rkt")
                             #:when (< 1 (length (ways-to-torch file))))
                    file)
                  '())))
