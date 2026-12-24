#lang racket/base

(module+ main
  (require (only-in racket/cmdline command-line)
           (only-in racket/match match-define)
           (only-in "parity-battery.rkt" pose rejected summary trial)
           (only-in "parity-manifest.rkt" entry-name read-manifest)
           (only-in "parity-oracle.rkt" ask refusal-reason)
           (only-in "parity-tables.rkt" known known-recipes known-untested recorded))

  (define manifest-path
    (command-line #:program "parity-python-half"
                  #:args (manifest)
                  manifest))

  (define battery (pose ask (read-manifest manifest-path) (recorded)))
  (for ([t (in-list (rejected battery))])
    (match-define (trial e _ reply) t)
    (printf "~a: ~a\n" (entry-name e) (refusal-reason reply)))
  (for-each displayln (summary battery)))
