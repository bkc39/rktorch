#lang racket/base

(module+ test
  (require (only-in json string->jsexpr)
           (only-in racket/contract/base flat-contract-predicate)
           (only-in racket/match match)
           rackunit
           (only-in "../main.rkt" full ones randn zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/format.rkt" call-with-checkpoint-file write-checkpoint!)
           (only-in "private/checkpoint-kit.rkt" call-with-live-run stored)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/safetensors-reader.rkt" safetensors-metadata))

  (define dtypes '(float32 float64 float16 bfloat16 int64 int32 int16 int8 uint8 bool))

  (define (pick xs) (list-ref xs (random (length xs))))

  (define (random-tensor)
    (define dt (pick dtypes))
    (pick (list (full 1 #:dtype dt) (zeros 0 3 #:dtype dt) (ones 2 3 #:dtype dt)
                (if (memq dt '(float32 float64)) (randn 3 #:dtype dt) (zeros 4 #:dtype dt)))))

  (define (random-leaf)
    (pick (list #t #f 0 -7 (expt 2 70) (- (expt 2 70)) 1/10 -7/3 (/ (expt 10 30) 7)
                1.5 -0.0 0.0 +inf.0 -inf.0 +nan.0 1e-300
                "" "plain" "non-ASCII π ✓" "$ in a value" 'sym '|with space| '$sym '()
                (random-tensor))))

  (define (stable-key)
    (pick (list 'a 'b '$c 0 1 -1 #t #f '())))

  (define (eqv-key)
    (pick (list 'a '$c 0 -1 #t '() 1.5 -0.0 0.0 +nan.0 (expt 2 80) -7/3)))

  (define (equal-key)
    (pick (list "a" "b" "π" 3 2.5 'sym '(1 2) (cons 'x 1.0) #f)))

  (define (random-node depth)
    (define width (random 6))
    (define (child) (random-value (sub1 depth)))
    (case (random 5)
      [(0) (for/list ([_ (in-range width)]) (child))]
      [(1) (cons (child) (random-leaf))]
      [(2) (for/hasheq ([_ (in-range width)]) (values (stable-key) (child)))]
      [(3) (for/hasheqv ([_ (in-range width)]) (values (eqv-key) (child)))]
      [else (for/hash ([_ (in-range width)]) (values (equal-key) (child)))]))

  (define (random-value depth)
    (if (or (zero? depth) (< (random) 0.3)) (random-leaf) (random-node depth)))

  (define (immutable-throughout? v)
    (match v
      [(? hash?) (and (immutable? v)
                      (for/and ([(k x) (in-hash v)])
                        (and (immutable-throughout? k) (immutable-throughout? x))))]
      [(cons a d) (and (immutable-throughout? a) (immutable-throughout? d))]
      [_ #t]))

  (define values-to-check
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed 386)
      (append (list (make-hash (list (cons "mutable" (make-hasheqv (list (cons 1 2.0))))))
                    (list (full 1.5) (zeros 0 #:dtype 'bool) (ones 0 2 #:dtype 'bfloat16)))
              (for/list ([_ (in-range 200)]) (random-value 4)))))

  (test-case "T3-L8: every checkpoint value reads back equal, hashes immutable"
    (with-temporary-directory (dir #:template "codec-~a")
      (define current (box #f))
      (define path (build-path dir "probe.ckpt"))
      (void
       (call-with-live-run
        #:callbacks (list (stored current))
        (lambda (r)
          (for ([v (in-list values-to-check)] [i (in-naturals)])
            (set-box! current v)
            (save-checkpoint! r path)
            (define back (hash-ref (read-checkpoint path) "probe"))
            (check-equal? (comparable back #:hash-kinds? #t) (comparable v #:hash-kinds? #t)
                          (format "value ~a: ~e" i v))
            (check-true (immutable-throughout? back) (format "value ~a is immutable" i))))))))

  (test-case "T3-L8: an eq? or eqv? key must keep its identity through a read"
    (define value? (flat-contract-predicate checkpoint-value/c))
    (for ([v (list (hasheq "a" 1) (hasheq 1.5 1) (hasheq (expt 2 80) 1) (hasheq 1/3 1)
                   (hasheq '(1 2) 1) (hasheq (cons 'a 'b) 1)
                   (hasheqv "a" 1) (hasheqv '(1 2) 1) (hash 'k (hasheq "nested" 1)))])
      (check-false (value? v) (format "~e" v)))
    (for ([v (list (hasheq 'a 1 0 2 #t 3 '() 4) (hasheqv 1.5 1 (expt 2 80) 2 1/3 3 -0.0 4)
                   (hash "a" 1 1.5 2 '(1 2) 3))])
      (check-true (value? v) (format "~e" v))))

  (test-case "T3-L8: a key holding a tensor or a mutable hash would lose its identity"
    (define value? (flat-contract-predicate checkpoint-value/c))
    (define t (ones 2))
    (for ([v (list (hash t 1) (hasheqv t 1) (hash (list 1 t) 1) (hash (hash "k" t) 1)
                   (hash (make-hash '((a . 1))) 1)
                   (hash (make-hash '((a . 1))) 1 (hash 'a 1) 2)
                   (hash (list 'x (make-hasheq)) 1)
                   (hash (hash 'k (make-hash)) 1))])
      (check-false (value? v) (format "~e" v)))
    (check-true (value? (hash (hash 'a 1) 1 (list "x" (hasheq 'b 2)) 2)))
    (check-true (value? (hash "k" (make-hash '((a . 1))) "t" t)) "as values both are kept"))

  (test-case "T3-L8: an exact non-integer is {\"$rational\": \"n/d\"}, an integer a JSON integer"
    (with-temporary-directory (dir #:template "rational-~a")
      (define path (build-path dir "r.ckpt"))
      (void (call-with-live-run #:callbacks (list (stored (box (list 1/10 -7/3 5 0.5))))
                                (lambda (r) (save-checkpoint! r path))))
      (define tree (string->jsexpr (hash-ref (safetensors-metadata path) 'checkpoint)))
      (check-equal? (hash-ref tree 'probe)
                    (list (hasheq '$rational "1/10") (hasheq '$rational "-7/3") 5 0.5))
      (check-equal? (hash-ref (read-checkpoint path) "probe") (list 1/10 -7/3 5 0.5))))

  (define (saved-json path)
    (string->jsexpr (hash-ref (safetensors-metadata path) 'checkpoint)))

  (test-case "a string key that begins with $ is stored with the $ doubled, and reads back"
    (with-temporary-directory (dir #:template "dollar-~a")
      (define path (build-path dir "d.ckpt"))
      (define t (ones 2))
      (define value
        (hash "$" 1 "$$" 2 "$tensor" t "$hash" (hash "$tensor" "$0" "entries" '())
              "$symbol" (hash "$x" (list t (ones 3 #:dtype 'int64)))
              "plain" (hasheq 'k (hash "$pair" 'a))
              "mixed" (hash "$m" t 2 3)))
      (define state (hash "$x" 1 "$tensor" (ones 1)))
      (define keeper (lambda-callback #:state-key "$keeper" #:state-dict (lambda (_r) state)))
      (void (call-with-live-run #:callbacks (list (stored (box value)) keeper)
                                (lambda (r) (save-checkpoint! r path))))
      (define json (saved-json path))
      (check-equal? (sort (map symbol->string (hash-keys (hash-ref json 'probe))) string<?)
                    '("$$" "$$$" "$$hash" "$$symbol" "$$tensor" "mixed" "plain"))
      (check-equal? (hash-keys (hash-ref (hash-ref json 'probe) '$$tensor)) '($tensor))
      (check-true (hash-has-key? (hash-ref json 'callbacks) '$$keeper))
      (define tree (read-checkpoint path))
      (check-equal? (comparable (hash-ref tree "probe") #:hash-kinds? #t)
                    (comparable value #:hash-kinds? #t))
      (check-equal? (comparable (hash-ref (hash-ref tree "callbacks") "$keeper") #:hash-kinds? #t)
                    (comparable state #:hash-kinds? #t))))

  (test-case "a read of some keys finds the ones that begin with $"
    (with-temporary-directory (dir #:template "some-~a")
      (define path (build-path dir "s.ckpt"))
      (write-checkpoint! 'test path (hash "$x" 1 "$$x" 2 "x" 3 "y" 4))
      (check-equal? (call-with-checkpoint-file
                     'test path (lambda (read-tree) (read-tree '("$x" "$$x" "x" "absent"))))
                    (hash "$x" 1 "$$x" 2 "x" 3))))

  (define (random-key)
    (if (< (random) 0.3)
        (pick '("$tensor" "$hash" "$symbol" "$pair" "$float" "$rational" "entries" "$" "$$"))
        (list->string (for/list ([_ (in-range (random 5))]) (pick '(#\$ #\$ #\a #\π))))))

  (define (random-keyed depth)
    (for/hash ([_ (in-range (random 4))])
      (values (random-key)
              (if (or (zero? depth) (< (random) 0.4))
                  (pick (list 1 "$x" 'sym (random-tensor)))
                  (random-keyed (sub1 depth))))))

  (test-case "a hash of random string keys reads back equal"
    (define batches
      (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
        (random-seed 622)
        (for/list ([_ (in-range 4)])
          (for/list ([_ (in-range 50)]) (random-keyed 3)))))
    (with-temporary-directory (dir #:template "dollar-keys-~a")
      (define current (box #f))
      (define path (build-path dir "k.ckpt"))
      (void
       (call-with-live-run
        #:callbacks (list (stored current))
        (lambda (r)
          (for ([batch (in-list batches)] [i (in-naturals)])
            (set-box! current batch)
            (save-checkpoint! r path)
            (check-equal? (comparable (hash-ref (read-checkpoint path) "probe") #:hash-kinds? #t)
                          (comparable batch #:hash-kinds? #t)
                          (format "batch ~a" i)))))))))
