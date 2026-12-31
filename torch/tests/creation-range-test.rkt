#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/list first last)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           rackunit
           (only-in "../foreign/ops.rkt" dtype-symbols)
           "../main.rkt"
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/race-harness.rkt" seeded-generator)
           (only-in "private/switches.rkt" bounded-switches-test)
           (only-in "private/tensor-contents.rkt" contents)
           (only-in "private/within.rkt" bounded-test))

  (define range-dtypes (remq 'bool dtype-symbols))
  (define blamed-here (curry refused-by? "creation-range-test"))

  (define (random-integer least most rng)
    (+ least (random (- most least -1) rng)))

  (test-case "C1: linspace has the length asked for and holds both endpoints"
    (define rng (seeded-generator 67 'linspace))
    (for* ([d (in-list range-dtypes)] [_ (in-range 12)])
      (define start (random-integer 0 100 rng))
      (define end (random-integer 0 100 rng))
      (define steps (random-integer 2 50 rng))
      (define t (linspace start end steps #:dtype d))
      (define entries (tensor->list t))
      (with-check-info (['dtype d] ['start start] ['end end] ['steps steps])
        (check-equal? (list (dtype t) (shape t)) (list d (list steps)))
        (check-equal? (list (first entries) (last entries))
                      (~> (list start end) (tensor #:dtype d) tensor->list))
        (check-equal? (contents (linspace start end 1 #:dtype d))
                      (contents (tensor (list start) #:dtype d)))
        (check-equal? (contents (linspace start end 0 #:dtype d)) (list d '(0) '()))))
    (check-equal? (dtype (linspace 0 10 5)) 'float32)
    (check-equal? (tensor->list (linspace 0 1 5)) '(0.0 0.25 0.5 0.75 1.0)))

  (test-case "C2: unit steps from 0 are arange"
    (for ([n (in-list '(0 1 2 9 1000))])
      (check-equal? (contents (linspace 0 n (add1 n) #:dtype 'int64))
                    (contents (arange (add1 n) #:dtype 'int64)))))

  (test-case "C3: one step from an endpoint no double holds is exact"
    (define n (add1 (expt 2 53)))
    (for ([m (in-list (list n (- n) (sub1 (expt 2 63)) (- (expt 2 63))))])
      (check-equal? (tensor->list (linspace m 0 1 #:dtype 'int64)) (list m))
      (check-equal? (tensor->list (linspace 0 m 1 #:dtype 'int64)) '(0))))

  (test-case "C4: negating and reversing a range gives the range between the negated endpoints"
    (define rng (seeded-generator 67 'mirror))
    (for ([_ (in-range 40)])
      (define a (- (* 20 (random rng)) 10))
      (define b (- (* 20 (random rng)) 10))
      (define n (random-integer 1 60 rng))
      (define forward (linspace a b n #:dtype 'float64))
      (define mirrored (~> (linspace (- b) (- a) n #:dtype 'float64) - (flip '(0))))
      (with-check-info (['a a] ['b b] ['steps n])
        (if (= n 1)
            (check-equal? (tensor->list mirrored) (list b))
            (for ([x (in-list (tensor->list forward))] [y (in-list (tensor->list mirrored))])
              (check-= x y 1e-12))))))

  (test-case "C6: what linspace cannot build is refused, blaming the caller"
    (define beyond (expt 2 63))
    (for ([call (in-list (list (lambda () (linspace 0 1 2 #:dtype 'bool))
                               (lambda () (linspace 0 1 -1))
                               (lambda () (linspace 0 1 2.0))
                               (lambda () (linspace 0 1 beyond))
                               (lambda () (linspace beyond 1 2 #:dtype 'int64))
                               (lambda () (linspace 0 beyond 2 #:dtype 'int64))
                               (lambda () (linspace (- -1 beyond) 0 2))
                               (lambda () (linspace 0 #t 2))))]
          [i (in-naturals)])
      (check-exn (blamed-here "linspace") call (format "case ~a" i)))
    (check-exn #rx"^linspace: " (lambda () (linspace 0 300 2 #:dtype 'int8))))

  (define (placed t)
    (list (dtype t) (shape t) (device t) (requires-grad? t)))

  (define here (cpu-device))

  (test-case "C7: an unset tensor has the shape, dtype and device asked for"
    (check-equal? (placed (empty-tensor 2 3)) (list 'float32 '(2 3) here #f))
    (check-equal? (placed (empty-tensor '(2 3))) (list 'float32 '(2 3) here #f))
    (check-equal? (placed (empty-tensor)) (list 'float32 '() here #f))
    (check-equal? (placed (empty-tensor 2 0 #:device 'cpu #:requires-grad? #t))
                  (list 'float32 '(2 0) here #t))
    (for ([d (in-list dtype-symbols)])
      (define t (empty-tensor 2 3 #:dtype d))
      (check-equal? (placed t) (list d '(2 3) here #f))
      (check-equal? (placed (empty-like t)) (list d '(2 3) here #f))
      (check-equal? (placed (empty-like (zeros 4) #:dtype d)) (list d '(4) here #f)))
    (check-equal? (placed (empty-like (ones 2) #:device 'cpu #:requires-grad? #t))
                  (list 'float32 '(2) here #t))
    (check-equal? (placed (empty-like (ones 2 #:requires-grad? #t)))
                  (list 'float32 '(2) here #f))
    (check-exn (blamed-here "empty-tensor") (lambda () (empty-tensor -1)))
    (check-exn (blamed-here "empty-like") (lambda () (empty-like '(1 2)))))

  (bounded-switches-test "C8: under deterministic algorithms an unset tensor is filled"
    (use-deterministic-algorithms! #t)
    (define filled
      (hasheq 'int64 (sub1 (expt 2 63)) 'int32 (sub1 (expt 2 31)) 'int16 (sub1 (expt 2 15))
              'int8 127 'uint8 255 'bool #t))
    (for* ([d (in-list dtype-symbols)]
           [t (in-list (list (empty-tensor 3 #:dtype d) (empty-like (zeros 3 #:dtype d))))]
           [v (in-list (tensor->list t))])
      (check-true (if (hash-has-key? filled d)
                      (equal? v (hash-ref filled d))
                      (nan? v))
                  (format "~a in ~a" v d))))

  (test-case "C9: an unset tensor draws nothing"
    (define (drawn before!)
      (manual-seed! 0)
      (before!)
      (tensor->list (randn 3)))
    (check-equal? (drawn (lambda () (empty-tensor 5) (empty-like (zeros 5)))) (drawn void)))

  (bounded-test "C10: ten thousand ranges and unset tensors leave nothing"
    (define like (zeros 16))
    (check-nothing-stays 10000 262144 (lambda () (linspace 0 1 16)))
    (check-nothing-stays 10000 262144 (lambda () (empty-tensor 16)))
    (check-nothing-stays 10000 262144 (lambda () (empty-like like)))
    (check-equal? (shape like) '(16)))

  (define relative-tolerance
    (hasheq 'float64 1e-14 'float32 1e-6 'float16 2e-3 'bfloat16 1e-2))

  (define (check-row row)
    (match-define (list d (app string->number start) (app string->number end) steps expected) row)
    (define dt (string->symbol d))
    (define (ours) (linspace start end steps #:dtype dt))
    (define widest (max 1 (abs start) (abs end)))
    (define tolerance (* widest (hash-ref relative-tolerance dt 0)))
    (with-check-info (['row (list d start end steps)])
      (cond
        [(list? expected)
         (define entries (tensor->list (ours)))
         (check-equal? (length entries) (length expected))
         (for ([x (in-list entries)] [y (in-list expected)])
           (check-= x y tolerance))]
        [else (check-exn #rx"^linspace: " ours)])))

  (cond
    [(not (python-torch-available?))
     (printf "[creation-range-test] C5 skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "C5: linspace is torch.linspace"
       (define j (python-check "linspace.py"))
       (check-equal? (~> (linspace 0 10 5) dtype symbol->string) (hash-ref j 'default))
       (for-each check-row (hash-ref j 'rows)))]))
