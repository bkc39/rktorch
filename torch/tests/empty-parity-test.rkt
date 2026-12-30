#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/math nan?)
           rackunit
           (only-in "../foreign/ops.rkt" dtype-symbols)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/switches.rkt" bounded-switches-test))

  (define (placed t)
    (list (symbol->string (dtype t)) (shape t) (requires-grad? t)))

  (define (same-number? x text)
    (if (equal? text "nan")
        (nan? x)
        (= x (string->number text))))

  (define (check-made t expected)
    (match-define (list place values) expected)
    (check-equal? (placed t) place)
    (define entries (tensor->list (reshape t -1)))
    (check-equal? (length entries) (length values))
    (for ([x (in-list entries)] [text (in-list values)])
      (check-true (same-number? x text) (format "~a for ~a in ~a" x text place))))

  (define (check-row row)
    (match-define (list name dims expected) row)
    (define d (string->symbol name))
    (define made
      (list (empty-tensor dims #:dtype d)
            (empty-like (zeros dims #:dtype d))
            (empty-like (zeros dims) #:dtype d)))
    (for-each check-made made expected))

  (cond
    [(not (python-torch-available?))
     (printf "[empty-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define j (python-check "empty.py"))
     (bounded-switches-test "an unset tensor is placed and filled as torch.empty's"
       (use-deterministic-algorithms! #t)
       (define rows (hash-ref j 'rows))
       (check-equal? (for/hasheq ([row (in-list rows)]) (values (string->symbol (car row)) #t))
                     (for/hasheq ([d (in-list dtype-symbols)]) (values d #t)))
       (for-each check-row rows))
     (test-case "the defaults are PyTorch's"
       (define tracked (ones 2 #:requires-grad? #t))
       (check-equal? (map placed
                          (list (empty-tensor 2 3)
                                (empty-tensor 2 #:requires-grad? #t)
                                (empty-like tracked)
                                (empty-like tracked #:requires-grad? #t)))
                     (hash-ref j 'defaults)))]))
