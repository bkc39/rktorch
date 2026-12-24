#lang racket/base

(require (only-in racket/file display-to-file file->string make-parent-directory*
                  write-to-file)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/system system*)
         (only-in rackunit check-equal? check-true test-case)
         (only-in torch/private/util with-temporary-directory))

(define-runtime-path script "../../../scripts/epoch-check")

(define record
  "| 00-once | default | writes once | `loss [0-9.]+` | lower | 1.0 | 0.1 |\n")

(define runs-once
  '(module 00-once racket/base
     (with-output-to-file (build-path (getenv "OUT") "metrics") #:exists 'error
       (lambda () (display "new")))
     (displayln "loss 1.0")))

(define (run-check tree out)
  (define table (open-output-string))
  (define ok?
    (parameterize ([current-output-port table]
                   [current-error-port table]
                   [current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "EPOCH_CHECK_OUT" (path->string out))
      (system* (find-executable-path "bash") (build-path tree "scripts" "epoch-check"))))
  (check-true ok? (get-output-string table)))

(test-case "each epoch check writes to a new directory and leaves the old ones"
  (with-temporary-directory (tree #:template "epoch-check-~a")
    (define (in-tree . parts)
      (define path (apply build-path tree parts))
      (make-parent-directory* path)
      path)
    (copy-file script (in-tree "scripts" "epoch-check"))
    (display-to-file record (in-tree "docs" "epoch-check.md"))
    (write-to-file runs-once (in-tree "examples" "test" "00-once.rkt"))
    (define out (build-path tree "out"))
    (define earlier (in-tree "out" "00-once" "metrics"))
    (display-to-file "earlier" earlier)
    (run-check tree out)
    (run-check tree out)
    (check-equal? (file->string earlier) "earlier")
    (define runs (remove "00-once" (map path->string (directory-list out))))
    (check-equal? (for/list ([run (in-list runs)])
                    (file->string (build-path out run "00-once" "metrics")))
                  '("new" "new"))))
