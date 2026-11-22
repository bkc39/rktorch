#lang racket/base

(require (only-in racket/list make-list)
         (only-in racket/match match match*)
         (only-in racket/math infinite? nan?)
         (only-in racket/string string-join string-prefix? string-trim))

(provide checkpoint-name
         python-repr)

(define (digits-and-point s)
  (match (regexp-match #px"^([0-9]*)(?:[.]([0-9]*))?(?:e([+-]?[0-9]+))?$" s)
    [(list _ whole fraction exponent)
     (define all (string-append whole (or fraction "")))
     (define point (+ (string-length whole) (if exponent (string->number exponent) 0)))
     (define leading (- (string-length all) (string-length (string-trim all "0" #:right? #f))))
     (values (string-trim (substring all leading) "0" #:left? #f) (- point leading))]))

(define (python-float x)
  (cond
    [(nan? x) "nan"]
    [(eqv? x +inf.0) "inf"]
    [(eqv? x -inf.0) "-inf"]
    [else
     (define text (number->string x))
     (define sign (if (string-prefix? text "-") "-" ""))
     (define-values (digits point) (digits-and-point (string-trim text "-" #:right? #f)))
     (define exponent (sub1 point))
     (define (zeros n) (make-string n #\0))
     (string-append
      sign
      (cond
        [(string=? digits "") "0.0"]
        [(<= -4 exponent 15)
         (cond
           [(<= point 0) (string-append "0." (zeros (- point)) digits)]
           [(>= point (string-length digits))
            (string-append digits (zeros (- point (string-length digits))) ".0")]
           [else (string-append (substring digits 0 point) "." (substring digits point))])]
        [else
         (string-append (substring digits 0 1)
                        (if (> (string-length digits) 1)
                            (string-append "." (substring digits 1))
                            "")
                        (if (negative? exponent) "e-" "e+")
                        (let ([e (number->string (abs exponent))])
                          (if (< (string-length e) 2) (string-append "0" e) e)))]))]))

(define (python-string s)
  (define quote (if (and (regexp-match? #rx"'" s) (not (regexp-match? #rx"\"" s))) "\"" "'"))
  (define escaped
    (for/list ([c (in-string s)])
      (match c
        [#\\ "\\\\"]
        [#\newline "\\n"]
        [#\return "\\r"]
        [#\tab "\\t"]
        [_ (if (string=? (string c) quote) (string-append "\\" quote) (string c))])))
  (string-append quote (apply string-append escaped) quote))

(define (python-repr v)
  (match v
    [#f "None"]
    [(? string?) (python-string v)]
    [(? symbol?) (python-string (symbol->string v))]
    [(? exact-integer?) (number->string v)]
    [(? flonum?) (python-float v)]
    [(list (cons keys vals) ...)
     (string-join (for/list ([k (in-list keys)]
                             [x (in-list vals)])
                    (string-append (python-repr k) ": " (python-repr x)))
                  ", "
                  #:before-first "{"
                  #:after-last "}")]))

(define (zero-padded n width)
  (define body (number->string (abs n)))
  (define padding (max 0 (- width (string-length body) (if (negative? n) 1 0))))
  (string-append (if (negative? n) "-" "") (make-string padding #\0) body))

(define (fixed x places)
  (define text (real->decimal-string x places))
  (if (zero? places) (string-trim text "." #:left? #f) text))

(define (formatted name v spec)
  (match* (v (and spec (regexp-match #px"^(?:[.]([0-9]+)f|0([0-9]+)d)$" spec)))
    [(_ #f) (if (exact-integer? v) (number->string v) (python-float v))]
    [((? flonum?) (list _ #f _))
     (raise-arguments-error 'model-checkpoint
                            "a {name:0Nd} field needs an integer, and the metric is a real"
                            "field" name "value" v)]
    [(_ (list _ places #f))
     (if (and (flonum? v) (or (nan? v) (infinite? v)))
         (python-float v)
         (fixed v (string->number places)))]
    [(_ (list _ #f width)) (zero-padded v (string->number width))]))

(define (checkpoint-name template value-of #:auto-insert? auto-insert?)
  (define parts
    (regexp-match* #px"[{]([^{}:]+)(?::([^{}]+))?[}]|[^{}]+" template #:match-select values))
  (apply string-append
         (for/list ([part (in-list parts)])
           (match part
             [(list text #f #f) text]
             [(list _ name spec)
              (string-append (if auto-insert? (string-append name "=") "")
                             (formatted name (value-of name) spec))]))))

(module+ test
  (require rackunit)
  (test-case "python-float writes what Python's repr writes"
    (for ([x (list 0.5 0.30000001192092896 1e-5 1e16 1e15 123.0 1.5e-7 -0.0 0.0001 1e22 -2.5)]
          [s (list "0.5" "0.30000001192092896" "1e-05" "1e+16" "1000000000000000.0" "123.0"
                   "1.5e-07" "-0.0" "0.0001" "1e+22" "-2.5")])
      (check-equal? (python-float x) s)))
  (test-case "checkpoint-name formats fields as Python's str.format"
    (define (value-of name) (match name ["epoch" 3] ["v" 0.123456] ["n" 7] [_ 0]))
    (check-equal? (checkpoint-name "{epoch}-{v:.2f}" value-of #:auto-insert? #t) "epoch=3-v=0.12")
    (check-equal? (checkpoint-name "e{epoch:03d}_{n:.0f}" value-of #:auto-insert? #f) "e003_7")
    (check-equal? (checkpoint-name "{missing:.1f}" value-of #:auto-insert? #t) "missing=0.0")
    (check-exn #rx"needs an integer" (lambda () (checkpoint-name "{v:02d}" value-of
                                                                  #:auto-insert? #t)))
    (check-equal? (python-repr '(("monitor" . #f) ("mode" . "min") ("k" . 2)))
                  "{'monitor': None, 'mode': 'min', 'k': 2}")
    (check-equal? (python-repr "it's") "\"it's\"")))
