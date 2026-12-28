#lang racket/base

(require (only-in racket/file make-directory*)
         (only-in "../../private/util.rkt" with-temporary-directory))

(provide call-with-native-layout
         touch!)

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
                    (cons collects (current-library-collection-paths))])
      (proc staged collects))))
