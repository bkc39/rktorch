#lang racket/base

(module+ test
  (require (only-in ffi/vector f64vector list->s64vector s64vector->list s64vector?)
           (only-in racket/function curry)
           (only-in racket/list range)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt"
                    + / arange bytes->tensor dtype full full-like gather item numel ones
                    requires-grad! reshape shape sum tensor tensor->bytes tensor->list
                    tensor->repr tensor->vector to zeros)
           (only-in (submod "../foreign.rkt" unsafe) to!)
           (only-in "../nn.rkt"
                    Buffer define-field define-field* define-layer Linear load-state!
                    mse-loss Parameter parameters save-state! sgd state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/checkpoint-kit.rkt" call-with-live-run stored)
           (only-in "private/python-env.rkt"
                    call-with-python-env python-check python-torch-available?)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr toy-loader))

  (define bits (hasheq 'int8 8 'int16 16 'int32 32))
  (define small-integers '(int8 int16 int32))

  (define (lowest d) (- (expt 2 (sub1 (hash-ref bits d)))))
  (define (highest d) (sub1 (expt 2 (sub1 (hash-ref bits d)))))

  (define (wrapped x d)
    (~> x
        (- (lowest d))
        (modulo (expt 2 (hash-ref bits d)))
        (+ (lowest d))))

  (define (random-integers d n)
    (for/list ([_ (in-range n)])
      (~> (random 65536)
          (* 65536)
          (+ (random 65536))
          (wrapped d))))

  (define (samples d)
    (append (list (lowest d) (add1 (lowest d)) -1 0 1 (sub1 (highest d)) (highest d))
            (random-integers d 17)))

  (define-layer (Held t)
    (define-field small (Buffer t))
    (define-forward (x) x))

  (define (held-in layer)
    (match-define (list (cons _ t)) (state-dict layer))
    t)

  (define (contents t)
    (list (dtype t) (shape t) (tensor->list t)))

  (test-case "D1: a value is read back as it was given, extremes included"
    (for ([d (in-list small-integers)])
      (define xs (samples d))
      (define t (tensor xs #:dtype d))
      (check-equal? (contents t) (list d (list (length xs)) xs))
      (check-pred s64vector? (tensor->vector t))
      (check-equal? (s64vector->list (tensor->vector t)) xs)
      (check-equal? (map (lambda (x) (item (tensor x #:dtype d))) xs) xs)
      (check-equal? (tensor->list (tensor (list->s64vector xs) #:dtype d)) xs)
      (check-equal? (contents (tensor (list xs xs) #:dtype d))
                    (list d (list 2 (length xs)) (append xs xs)))
      (define raw (tensor->bytes t))
      (check-equal? (bytes-length raw) (* (numel t) (quotient (hash-ref bits d) 8)))
      (check-equal? (contents (bytes->tensor raw d (shape t))) (contents t))
      (check-equal? (contents (tensor '() #:dtype d)) (list d '(0) '()))
      (for ([x (in-list xs)])
        (check-equal? (contents (full x 2 #:dtype d)) (list d '(2) (list x x))))
      (check-equal? (contents (zeros 2 #:dtype d)) (list d '(2) '(0 0)))
      (check-equal? (contents (ones 2 #:dtype d)) (list d '(2) '(1 1)))
      (check-equal? (contents (arange 3 #:dtype d)) (list d '(3) '(0 1 2)))))

  (define blamed-here (curry refused-by? "small-integers-test"))

  (test-case "D2: a value the dtype cannot hold is refused, never wrapped"
    (for* ([d (in-list small-integers)]
           [x (in-list (list (sub1 (lowest d)) (add1 (highest d)) (exact->inexact (add1 (highest d)))
                             +nan.0 +inf.0 -inf.0))])
      (define label (format "~a as ~a" x d))
      (check-exn #rx"^tensor: " (lambda () (tensor (list 0 x) #:dtype d)) label)
      (check-exn #rx"^tensor: " (lambda () (tensor (f64vector (* 1.0 x)) #:dtype d)) label)
      (check-exn (blamed-here "full") (lambda () (full x 1 #:dtype d)) label)
      (check-exn (blamed-here "full-like") (lambda () (full-like (zeros 1 #:dtype d) x)) label))
    (for ([edge (in-list '((int8 -128.5 127.9 127) (int16 -32768.5 32767.9 32767)
                           (int32 -2147483648.5 2147483647.9 2147483647)))])
      (match-define (list d below above greatest) edge)
      (check-exn #rx"^tensor: cannot convert value to int"
                 (lambda () (tensor (list below) #:dtype d))
                 (format "~a as ~a" below d))
      (check-equal? (contents (tensor (list above) #:dtype d)) (list d '(1) (list greatest))))
    (check-exn #rx"^tensor: " (lambda () (tensor (bytes 1 128) #:dtype 'int8))
               "a byte string is not reinterpreted")
    (check-equal? (tensor->list (tensor (bytes 1 127) #:dtype 'int8)) '(1 127))
    (check-equal? (tensor->list (tensor (bytes 1 255) #:dtype 'int16)) '(1 255))
    (check-equal? (tensor->list (tensor '(2.9 -2.9 5/2) #:dtype 'int8)) '(2 -2 2)))

  (test-case "D2: int64 takes every integer it holds, a fraction truncated, a boolean as 0 or 1"
    (define least (- (expt 2 63)))
    (define greatest (sub1 (expt 2 63)))
    (check-equal? (contents (tensor (list least greatest (expt 2 61) -2.9 5/2 #t #f) #:dtype 'int64))
                  (list 'int64 '(7) (list least greatest (expt 2 61) -2 2 1 0)))
    (define wide
      (for*/list ([e (in-list '(60 61 62))] [d (in-list '(-1024 0 1024))] [sign (in-list '(1 -1))])
        (define magnitude (+ (expt 2 e) d))
        (* sign magnitude)))
    (check-equal? (contents (tensor (map exact->inexact (cons least wide)) #:dtype 'int64))
                  (list 'int64 '(19) (cons least wide)))
    (define near (list (+ (expt 2 60) 1) (- -1 (expt 2 60)) greatest))
    (define fractions (map (lambda (n) (+ n (if (negative? n) -1/2 1/2))) near))
    (check-equal? (contents (tensor fractions #:dtype 'int64)) (list 'int64 '(3) near))
    (for ([fraction (in-list fractions)] [n (in-list near)])
      (check-equal? (contents (full fraction 1 #:dtype 'int64)) (list 'int64 '(1) (list n))))
    (for ([x (in-list (list (sub1 least) (add1 greatest) (exact->inexact (add1 greatest)) -1e19))])
      (check-exn #rx"^tensor: cannot convert value to int64 .from -2.63 up to, but not including, 2.63.:"
                 (lambda () (tensor (list x) #:dtype 'int64))
                 (format "~a" x))))

  (test-case "D2: the refusal says a fraction past either end is out of range"
    (check-exn #rx"int8 fill value must be from -128 up to, but not including, 128; a fraction"
               (lambda () (full -128.5 1 #:dtype 'int8)))
    (define uint8-range #rx"from 0 up to, but not including, 256, or an exact integer from -255 to -1")
    (check-exn uint8-range (lambda () (full -0.5 1 #:dtype 'uint8)))
    (check-exn uint8-range (lambda () (tensor '(-300) #:dtype 'uint8))))

  (test-case "D3: a cast and an overflowing sum wrap, as in PyTorch"
    (check-equal? (contents (to (tensor '(300)) 'int8)) '(int8 (1) (44)))
    (for ([d (in-list small-integers)])
      (check-equal? (contents (+ (tensor (list (highest d)) #:dtype d) 1))
                    (list d '(1) (list (lowest d))))
      (for ([a (in-list (samples d))] [b (in-list (random-integers d 24))])
        (check-equal? (contents (+ (tensor a #:dtype d) (tensor b #:dtype d)))
                      (list d '() (list (wrapped (+ a b) d)))))))

  (test-case "D4: the dtype of a result is PyTorch's"
    (for ([d (in-list small-integers)])
      (define t (tensor '(1 2) #:dtype d))
      (check-eq? (dtype (+ t (tensor '(1 2)))) 'int64)
      (check-eq? (dtype (+ t t)) d)
      (check-eq? (dtype (/ t t)) 'float32)
      (check-eq? (dtype (/ t 2)) 'float32)
      (check-equal? (contents (sum t)) '(int64 () (3))))
    (check-eq? (dtype (+ (zeros 1 #:dtype 'int8) (zeros 1 #:dtype 'uint8))) 'int16))

  (test-case "D5: a saved state keeps the dtype and the values"
    (with-temporary-directory (dir #:template "small-~a")
      (for ([d (in-list small-integers)])
        (define path (build-path dir (format "~a.safetensors" d)))
        (define t (tensor (samples d) #:dtype d))
        (save-state! (Held t) path)
        (define into (Held (full-like t 0)))
        (load-state! into path)
        (check-equal? (contents (held-in into)) (contents t)))))

  (test-case "D5: a trainer checkpoint keeps the dtype and the values"
    (with-temporary-directory (dir #:template "small-~a")
      (define path (build-path dir "run.ckpt"))
      (define kept
        (for/hash ([d (in-list small-integers)])
          (values (symbol->string d) (tensor (samples d) #:dtype d))))
      (void (call-with-live-run #:callbacks (list (stored (box kept)))
                                (lambda (r) (save-checkpoint! r path))))
      (define back (hash-ref (read-checkpoint path) "probe"))
      (for ([(name t) (in-hash kept)])
        (check-equal? (contents (hash-ref back name)) (contents t)))))

  (define-trainer Tabled (net table)
    (define-init (t) (set! net (Linear 2 1)) (set! table t))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define (frozen-parameter n d)
    (define p (~> (zeros n) Parameter (requires-grad! #f)))
    (to! p d)
    p)

  (test-case "the model summary counts their bytes"
    (for ([d (in-list small-integers)] [megabytes (in-list '("1.000" "2.000" "4.000"))])
      (define out (open-output-string))
      (call-with-quiet-stderr
       (lambda ()
         (fit (Tabled (frozen-parameter 1000000 d)) (toy-loader 2) #:max-epochs 1 #:logger #f
              #:callbacks (list (model-summary #:out out)))))
      (check-regexp-match (string-append "\n" (regexp-quote megabytes)
                                         " +Total estimated model params size")
                          (get-output-string out))))

  (test-case "D8: moving to its own dtype or device is identity"
    (for ([d (in-list small-integers)])
      (define t (tensor '(1 2) #:dtype d))
      (check-eq? (to t d) t)
      (check-eq? (to t 'cpu) t)
      (check-eq? (to t 'cpu d) t)))

  (test-case "D9: an index is int64, so int8 is refused before the call"
    (define index (to (tensor '((0) (1))) 'int8))
    (check-exn (blamed-here "gather") (lambda () (gather (zeros 2 2) 1 index))))

  (test-case "D7: a tensor prints its values and names its dtype, empty or not"
    (check-equal? (tensor->repr (tensor '(-128 0 127) #:dtype 'int8))
                  "tensor([-128,    0,  127], dtype=torch.int8)")
    (check-equal? (tensor->repr (tensor '((-32768 0) (1 32767)) #:dtype 'int16))
                  "tensor([[-32768,      0],\n        [     1,  32767]], dtype=torch.int16)")
    (check-equal? (tensor->repr (tensor '(-2147483648 2147483647) #:dtype 'int32))
                  "tensor([-2147483648,  2147483647], dtype=torch.int32)")
    (check-equal? (tensor->repr (tensor '() #:dtype 'int8)) "tensor([], dtype=torch.int8)")
    (check-equal? (tensor->repr (tensor '() #:dtype 'int16)) "tensor([], dtype=torch.int16)")
    (check-equal? (tensor->repr (zeros 0 3 #:dtype 'int32))
                  "tensor([], size=(0, 3), dtype=torch.int32)"))

  (define (printed d)
    (define counted (~> (range 1200) tensor (to d)))
    (map tensor->repr
         (list (tensor '() #:dtype d) (zeros 0 3 #:dtype d) (tensor -5 #:dtype d)
               (tensor '((1 -20) (3 4)) #:dtype d)
               (tensor (list (lowest d) 0 (highest d)) #:dtype d)
               counted (reshape counted 2 600))))

  (define (check-against-python path held)
    (define j
      (call-with-python-env #:env (list (cons "RKTORCH_SMALL_INTEGERS" (path->string path)))
                            (lambda () (python-check "small_integers.py"))))
    (test-case "D2: tensor takes and refuses what torch.tensor does"
      (for* ([d (in-list small-integers)]
             [row (in-list (hash-ref (hash-ref j 'made) d))])
        (match-define (list text expected) row)
        (define label (format "~a as ~a" text d))
        (define (make) (tensor (list (string->number text)) #:dtype d))
        (if (exact-integer? expected)
            (check-equal? (contents (make)) (list d '(1) (list expected)) label)
            (check-exn #rx"^tensor: " make label))))
    (test-case "D7: the printed form is PyTorch's"
      (for ([d (in-list small-integers)])
        (check-equal? (printed d) (hash-ref (hash-ref j 'printed) d))))
    (test-case "D6: PyTorch reads the saved file with the same dtype and values"
      (for ([d (in-list small-integers)])
        (define seen (hash-ref (hash-ref j 'saved) d))
        (check-equal? (hash-ref seen 'dtype) (format "torch.~a" d))
        (check-equal? (hash-ref seen 'values) (tensor->list (hash-ref held d))))))

  (define-layer (Trio a b c)
    (define-field* [int8 (Buffer a)]
                   [int16 (Buffer b)]
                   [int32 (Buffer c)])
    (define-forward (x) x))

  (cond
    [(not (python-torch-available?))
     (printf "[small-integers-test] D2, D6, D7 skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (with-temporary-directory (dir #:template "small-~a")
       (define path (build-path dir "trio.safetensors"))
       (define held
         (for/hasheq ([d (in-list small-integers)])
           (values d (tensor (samples d) #:dtype d))))
       (save-state! (apply Trio (map (lambda (d) (hash-ref held d)) small-integers)) path)
       (check-against-python path held))]))
