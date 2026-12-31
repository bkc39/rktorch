#lang racket/base

(require (for-syntax racket/base
                     ;; whole-module require on purpose
                     syntax/parse/pre)
         (only-in racket/file make-directory*)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../../foreign/raw/cuda-package.rkt" current-cuda-root)
         (only-in "../../private/util.rkt" with-temporary-directory))

(provide touch!
         with-native-layout)

(define (touch! dir name)
  (make-directory* dir)
  (call-with-output-file (build-path dir name) void)
  dir)

(define (call-with-native-layout proc)
  (with-temporary-directory (root)
    (define staged (build-path root "native-libs"))
    (define collects (build-path root "collects"))
    (make-directory* staged)
    (make-directory* collects)
    (parameterize ([current-library-collection-links (list #f)]
                   [current-library-collection-paths
                    (cons collects (current-library-collection-paths))]
                   [current-cuda-root
                    (lambda (scope) (build-path root (symbol->string scope)))])
      (proc staged collects))))

(define-syntax-parse-rule (with-native-layout (staged:id collects:id) body:expr ...+)
  (call-with-native-layout (lambda (staged collects) body ...)))
