#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr))
         (only-in racket/match match)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide path-noted
         with-path-noted)

(define (path-noted e path)
  (define-values (type skipped?) (struct-info e))
  (match (and type (not skipped?) (struct->vector e))
    [(vector _ message marks fields ...)
     (define noted (format "~a\n  path: ~e" message path))
     (apply (struct-type-make-constructor type) noted marks fields)]
    [#f e]))

(define (call-with-path-noted path thunk)
  (with-handlers ([exn:fail? (lambda (e) (raise (path-noted e path)))])
    (thunk)))

(define-syntax-parse-rule (with-path-noted path:expr body:expr ...+)
  (call-with-path-noted path (lambda () body ...)))
