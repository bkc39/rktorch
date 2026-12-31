#lang racket/base

(require (only-in racket/match match)
         (only-in rackunit check-equal? check-exn check-true with-check-info)
         (only-in threading _ ~>)
         (only-in "../../main.rkt" dtype reshape shape tensor tensor->list))

(provide check-twin
         check-twin-cases
         twin-inputs
         twin-tensor)

(define (numbers j)
  (map string->number (hash-ref j 'values)))

(define (twin-dtype j)
  (string->symbol (hash-ref j 'dtype)))

(define (twin-tensor j)
  (~> (tensor (numbers j) #:dtype (twin-dtype j))
      (apply reshape _ (hash-ref j 'shape))))

(define (twin-inputs j)
  (for/hash ([(name t) (in-hash (hash-ref j 'inputs))])
    (values (symbol->string name) (twin-tensor t))))

(define epsilon
  (hasheq 'float64 (expt 2.0 -52) 'float32 (expt 2.0 -23) 'float16 (expt 2.0 -10)))

(define (check-twin got want #:ulps [ulps 0])
  (check-equal? (dtype got) (twin-dtype want))
  (check-equal? (shape got) (hash-ref want 'shape))
  (define ours (tensor->list got))
  (define theirs (numbers want))
  (cond
    [(or (zero? ulps) (not (hash-has-key? epsilon (dtype got))))
     (check-equal? ours theirs)]
    [else
     (define relative (* ulps (hash-ref epsilon (dtype got))))
     (check-equal? (length ours) (length theirs))
     (for ([x (in-list ours)] [y (in-list theirs)])
       (check-true (or (equal? x y) (<= (abs (- x y)) (* relative (abs y))))
                   (format "~a against ~a" x y)))]))

(define (keyword-options j)
  (define options
    (for/list ([(name v) (in-hash j)])
      (cons (string->keyword (symbol->string name))
            (if (string? v) (string->number v) v))))
  (sort options keyword<? #:key car))

(define (check-twin-cases j ops #:near near)
  (define inputs (twin-inputs j))
  (for ([row (in-list (hash-ref j 'cases))])
    (define op (hash-ref row 'op))
    (define arguments
      (for/list ([a (in-list (hash-ref row 'args))])
        (hash-ref inputs a (lambda () (string->number a)))))
    (define options (keyword-options (hash-ref row 'opts)))
    (define (ours)
      (keyword-apply (hash-ref ops op) (map car options) (map cdr options) arguments))
    (with-check-info (['case (hash-remove row 'result)])
      (match (hash-ref row 'result)
        ["refused" (check-exn exn:fail? ours)]
        [(list want)
         (define got (ours))
         (check-twin (if (boolean? got) (tensor got) got) want
                     #:ulps (if (member op near) 4 0))]))))
