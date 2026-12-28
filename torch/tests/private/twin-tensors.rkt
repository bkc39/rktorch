#lang racket/base

(require (only-in rackunit check-equal? check-true)
         (only-in threading _ ~>)
         (only-in "../../main.rkt" dtype reshape shape tensor tensor->list))

(provide check-twin
         twin-tensor)

(define (numbers j)
  (map string->number (hash-ref j 'values)))

(define (twin-dtype j)
  (string->symbol (hash-ref j 'dtype)))

(define (twin-tensor j)
  (~> (tensor (numbers j) #:dtype (twin-dtype j))
      (apply reshape _ (hash-ref j 'shape))))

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
