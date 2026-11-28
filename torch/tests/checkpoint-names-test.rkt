#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in "../train/private/checkpoint-names.rkt" checkpoint-name python-repr))

  (define (named template value)
    (checkpoint-name template (lambda (_name) value) #:auto-insert? #f))

  (test-case "python-repr writes a float as Python's repr"
    (for ([x (list 0.5 0.30000001192092896 1e-5 1e16 1e15 123.0 1.5e-7 -0.0 0.0001 1e22 -2.5)]
          [s (list "0.5" "0.30000001192092896" "1e-05" "1e+16" "1000000000000000.0" "123.0"
                   "1.5e-07" "-0.0" "0.0001" "1e+22" "-2.5")])
      (check-equal? (python-repr x) s)))

  (test-case "checkpoint-name formats fields as Python's str.format"
    (define (value-of name) (match name ["epoch" 3] ["v" 0.123456] ["n" 7] [_ 0]))
    (check-equal? (checkpoint-name "{epoch}-{v:.2f}" value-of #:auto-insert? #t) "epoch=3-v=0.12")
    (check-equal? (checkpoint-name "e{epoch:03d}_{n:.0f}" value-of #:auto-insert? #f) "e003_7")
    (check-equal? (checkpoint-name "{missing:.1f}" value-of #:auto-insert? #t) "missing=0.0")
    (check-exn #rx"needs an integer" (lambda () (checkpoint-name "{v:02d}" value-of
                                                                  #:auto-insert? #t)))
    (check-equal? (python-repr '(("monitor" . #f) ("mode" . "min") ("k" . 2)))
                  "{'monitor': None, 'mode': 'min', 'k': 2}")
    (check-equal? (python-repr "it's") "\"it's\""))

  (define (check-named template cases)
    (for ([entry (in-list cases)])
      (match-define (cons x expected) entry)
      (check-equal? (named template x) expected (format "~a ~a" template x))))

  (test-case "{:.Nf} rounds the binary value half to even, as Python's format"
    (check-named "{v:.2f}" '((0.125 . "0.12") (0.135 . "0.14") (2.675 . "2.67") (-0.005 . "-0.01")
                             (-0.001 . "-0.00") (-0.0 . "-0.00")
                             (123456789012345678.0 . "123456789012345680.00")
                             (+inf.0 . "inf") (-inf.0 . "-inf") (+nan.0 . "nan")))
    (check-named "{v:.0f}" '((0.5 . "0") (1.5 . "2") (2.5 . "2"))))

  (test-case "{:0Nd} counts the sign in the width, as Python's format"
    (check-named "{v:03d}" '((5 . "005") (-5 . "-05") (-123 . "-123") (0 . "000")
                             (12345 . "12345")))))
