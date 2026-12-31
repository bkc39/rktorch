#lang racket/base

(require (only-in racket/contract/combinator exn:fail:contract:blame?)
         (only-in racket/match match-define)
         (only-in racket/string string-prefix?)
         (only-in rackunit check-exn))

(provide arity-error-of? blamed blames-caller? check-refusals contract-violation? refused-by?)

(define (blamed file)
  (regexp (string-append "blaming: [^\n]*" (regexp-quote file))))

(define ((contract-violation? blame rx) e)
  (and (exn:fail:contract? e)
       (regexp-match? blame (exn-message e))
       (regexp-match? rx (exn-message e))))

(define (refused-by? file who)
  (contract-violation? (blamed file) (regexp (string-append "^" who ":"))))

(define (check-refusals file rows)
  (for ([row (in-list rows)])
    (match-define (cons name calls) row)
    (define refused? (refused-by? file (symbol->string name)))
    (for ([(call position) (in-indexed calls)])
      (check-exn refused? call (format "~a, case ~a" name position)))))

(define ((blames-caller? module-name) e)
  (and (exn:fail:contract:blame? e)
       (regexp-match? (blamed module-name) (exn-message e))))

(define ((arity-error-of? who) e)
  (and (exn:fail:contract:arity? e)
       (string-prefix? (exn-message e) (string-append who ": "))))
