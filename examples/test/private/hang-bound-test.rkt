#lang racket/base

(require (only-in racket/file file->string)
         (only-in racket/match match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in rackunit check check-true fail test-case)
         (only-in setup/getinfo get-info/full))

(define-runtime-path cell "../../../nix/matrix/racket-cell.sh")
(define-runtime-path runners "..")
(define-runtime-path tutorials "../../tutorials")

(define hang-bound 1200)

(test-case "the cell bounds every example runner by the hang bound"
  (define script (file->string cell))
  (for ([directory (in-list '("examples/test/" "examples/tutorials/"))])
    (match (regexp-match (pregexp (string-append "raco test --make --timeout ([0-9]+) " directory))
                         script)
      [(list _ seconds) (check >= (string->number seconds) hang-bound directory)]
      [#f (fail (format "racket-cell.sh runs no ~a line" directory))])))

(test-case "no runner's own timeout undercuts the hang bound"
  (for* ([directory (in-list (list runners tutorials))]
         [info (in-value (get-info/full (simplify-path directory)))]
         #:when info
         [entry (in-list (info 'test-timeouts (lambda () '())))])
    (match-define (list file seconds) entry)
    (check-true (>= seconds hang-bound) file)))
