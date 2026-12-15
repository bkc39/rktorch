#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr))
         (only-in racket/match match)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide fit-loop
         fit-loop-key
         path-noted
         tree-ref
         with-path-noted)

(define fit-loop-path '("loops" "fit_loop"))

(define (tree-ref tree keys)
  (for/fold ([v tree]) ([k (in-list keys)])
    (and (hash? v) (hash-ref v k #f))))

(define (fit-loop tree) (tree-ref tree fit-loop-path))

(define (fit-loop-key key) (append fit-loop-path (list key)))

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
