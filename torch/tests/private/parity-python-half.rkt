#lang racket/base

(module+ main
  (require (only-in racket/cmdline command-line)
           (only-in racket/match match-define)
           (only-in "parity-battery.rkt" answered-battery trial)
           (only-in "parity-manifest.rkt" entry-name read-manifest)
           (only-in "parity-oracle.rkt" call-with-oracle refusal)
           (only-in "parity-report.rkt" rejected summary)
           (only-in "parity-tables.rkt" read-tables))

  (define manifest-path
    (command-line #:program "parity-python-half"
                  #:args (manifest)
                  manifest))

  (define battery
    (call-with-oracle
     (lambda (ask) (answered-battery ask (read-manifest manifest-path) (read-tables)))))
  (for ([t (in-list (rejected battery))])
    (match-define (trial e _ (refusal reason)) t)
    (printf "~a: ~a\n" (entry-name e) reason))
  (for-each displayln (summary battery)))
