#lang racket/base

(require (only-in json json-null)
         (only-in racket/contract/base or/c)
         (only-in racket/match == match)
         (only-in rackunit check-equal? check-exn check-true with-check-info)
         (only-in threading _ ~>)
         (only-in "../../main.rkt" dtype reshape shape tensor tensor->list)
         (only-in "blame.rkt" blames-caller?))

(provide check-twin
         check-twin-cases
         twin-inputs
         twin-tensor
         twin-value)

(define (twin-value v)
  (if (boolean? v) v (string->number v)))

(define (elements j)
  (map twin-value (hash-ref j 'values)))

(define (twin-dtype j)
  (string->symbol (hash-ref j 'dtype)))

(define (twin-tensor j)
  (~> (tensor (elements j) #:dtype (twin-dtype j))
      (apply reshape _ (hash-ref j 'shape))))

(define (twin-inputs j)
  (for/hash ([(name t) (in-hash (hash-ref j 'inputs))])
    (values (symbol->string name) (twin-tensor t))))

(define epsilon
  (hasheq 'float64 (expt 2.0 -52) 'float32 (expt 2.0 -23) 'float16 (expt 2.0 -10)))

(define (check-twin got want #:ulps [ulps 0] #:to-largest? [to-largest? #f])
  (check-equal? (dtype got) (twin-dtype want))
  (check-equal? (shape got) (hash-ref want 'shape))
  (define ours (tensor->list got))
  (define theirs (elements want))
  (cond
    [(or (zero? ulps) (not (hash-has-key? epsilon (dtype got))))
     (check-equal? ours theirs)]
    [else
     (define relative (* ulps (hash-ref epsilon (dtype got))))
     (define largest (apply max 0 (map abs theirs)))
     (check-equal? (length ours) (length theirs))
     (for ([x (in-list ours)] [y (in-list theirs)])
       (define size (if to-largest? largest (abs y)))
       (check-true (or (equal? x y) (<= (abs (- x y)) (* relative size)))
                   (format "~a against ~a" x y)))]))

(define ((received inputs ->text) v)
  (match v
    [(? boolean?) v]
    [(? list?) (map (received inputs ->text) v)]
    [(? hash?) (->text (hash-ref v 'text))]
    [(== (json-null)) #f]
    [_ (hash-ref inputs v (lambda () (string->number v)))]))

(define (keyword-options j inputs)
  (define options
    (for/list ([(name v) (in-hash j)])
      (cons (string->keyword (symbol->string name))
            ((received inputs string->symbol) v))))
  (sort options keyword<? #:key car))

(define (libtorch-error? e)
  (and (exn:fail? e)
       (not (exn:fail:contract? e))
       (regexp-match? #rx"FFI call failed|torchrkt returned" (exn-message e))))

(define refusal? (or/c (blames-caller? "-parity-test.rkt") libtorch-error?))

(define (check-twin-cases j ops #:near near #:solved [solved '()])
  (define inputs (twin-inputs j))
  (for ([row (in-list (hash-ref j 'cases))])
    (define op (hash-ref row 'op))
    (define arguments (map (received inputs values) (hash-ref row 'args)))
    (define options (keyword-options (hash-ref row 'opts) inputs))
    (define (ours)
      (keyword-apply (hash-ref ops op) (map car options) (map cdr options) arguments))
    (with-check-info (['case (hash-remove row 'result)])
      (match (hash-ref row 'result)
        ["refused" (check-exn refusal? ours)]
        [(list want)
         (define got (ours))
         (check-twin (if (boolean? got) (tensor got) got) want
                     #:ulps (cond
                              [(member op near) 4]
                              [(member op solved) 16]
                              [else 0])
                     #:to-largest? (and (member op solved) #t))]))))
