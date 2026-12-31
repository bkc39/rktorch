#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre expr id))
         (only-in racket/string string-replace)
         (only-in rackunit check-equal? check-exn)
         (only-in syntax/macro-testing convert-compile-time-error)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide check-refused
         check-refused-at
         check-refused-form
         check-syntax-error)

(define ((message-matching pattern) e)
  (and (exn:fail:syntax? e)
       (regexp-match? pattern (regexp-replace* #rx"[ \n]+" (exn-message e) " "))))

(define-syntax-parse-rule (check-syntax-error pattern:expr form:expr)
  (check-exn (message-matching pattern)
             (lambda () (convert-compile-time-error form))))

(define (saying message)
  (regexp (string-append "(^|[ :])" (regexp-quote message) "( at:| in:|$)")))

(define-syntax-parse-rule (check-refused-form message:expr form)
  (check-syntax-error (saying message) (let () form (void))))

(define-syntax-parse-rule (check-refused (definer:id ...) message:expr header form ...)
  (begin
    (check-refused-form (string-replace message "DEFINER" (symbol->string 'definer))
                        (definer header form ...))
    ...))

(define (refused-positions expand)
  (with-handlers ([exn:fail:syntax? (lambda (e) (map syntax-position (exn:fail:syntax-exprs e)))])
    (expand)
    '()))

(define-syntax-parse-rule (check-refused-at at (definer:id ...) message:expr header form ...)
  (begin
    (check-refused (definer ...) message header form ...)
    (check-equal? (refused-positions
                   (lambda ()
                     (convert-compile-time-error (let () (definer header form ...) (void)))))
                  (list (syntax-position (quote-syntax at)))
                  (format "~a: the error's location" 'definer))
    ...))
