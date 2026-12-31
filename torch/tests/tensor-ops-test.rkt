#lang racket/base

(module+ test
  (require (only-in ffi/vector f32vector s64vector)
           (only-in racket/contract/base contract-name)
           (only-in racket/list drop)
           (only-in racket/math nan?)
           rackunit
           (only-in "../foreign/ops.rkt" dtype-symbols)
           "../main.rkt"
           (prefix-in long:
                      (only-in "../main.rkt" tensor-device tensor-dtype))
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/tensor-contents.rkt" contents))

  (test-case "tensor-device and tensor-dtype answer as device and dtype"
    (define t (zeros 2 #:dtype 'int64))
    (check-equal? (long:tensor-device t) (device t))
    (check-equal? (long:tensor-dtype t) (dtype t))
    (check-exn exn:fail:contract? (lambda () (long:tensor-device 'cpu)))
    (check-exn exn:fail:contract? (lambda () (long:tensor-dtype 'float32)))
    (check-equal? (device 'cpu) (cpu-device))
    (check-equal? (dtype (zeros 2 #:dtype 'float64)) 'float64))

  (test-case "device accepts one or two arguments"
    (check-equal? (procedure-arity device) '(1 2))
    (check-exn exn:fail:contract:arity? (lambda () (device)))
    (check-exn exn:fail:contract:arity? (lambda () (device 'cuda 0 0))))

  (test-case "device blames its caller for each argument it rejects"
    (for ([arguments (in-list (list (list (zeros 2) 0)
                                    (list 'cuda -1)
                                    (list 'metal)
                                    (list 'mps 1)
                                    (list 'cpu 1)
                                    (list 'cpu 0.0)
                                    (list 'mps 0.0)))])
      (check-exn (blames-caller? "tensor-ops-test")
                 (lambda () (apply device arguments))
                 (format "~s" arguments))))

  (test-case "creation goldens"
    (check-equal? (tensor->list (zeros 2 2)) '(0.0 0.0 0.0 0.0))
    (check-equal? (tensor->list (ones 3)) '(1.0 1.0 1.0))
    (check-equal? (tensor->list (full 7.5 2)) '(7.5 7.5))
    (check-equal? (tensor-shape (zeros '(2 3))) '(2 3) "shape as one list")
    (check-equal? (tensor-shape (ones (tensor-shape (zeros 4 1)))) '(4 1))
    (check-equal? (tensor-shape (zeros '())) '() "0-d from an empty list")
    (check-equal? (dtype (zeros 2 #:dtype 'int64)) 'int64)
    (check-equal? (tensor->list (full 7 2 #:dtype 'int64)) '(7 7))
    (check-equal? (dtype (ones 2 #:dtype 'bool)) 'bool)
    (check-equal? (device (ones 2 #:device 'cpu)) (cpu-device))
    (check-equal? (device (zeros 2 #:device (cpu-device) #:dtype 'float64))
                  (cpu-device))
    (define ref (to (ones 2 3) 'float64))
    (check-equal? (tensor-shape (zeros-like ref)) '(2 3))
    (check-equal? (dtype (zeros-like ref)) 'float64)
    (check-equal? (device (zeros-like ref)) (cpu-device))
    (check-equal? (dtype (zeros-like ref #:dtype 'int64)) 'int64)
    (check-equal? (tensor->list (ones-like (zeros 3))) '(1.0 1.0 1.0))
    (check-equal? (tensor->list (full 9007199254740992 1 #:dtype 'int64))
                  '(9007199254740992))
    (check-equal? (tensor->list (full 9007199254740993 1 #:dtype 'int64))
                  '(9007199254740993) "2^53 + 1 crosses as an int64")
    (check-equal? (tensor->list (full (sub1 (expt 2 63)) 1 #:dtype 'int64))
                  (list (sub1 (expt 2 63))))
    (check-equal? (tensor->list (full -4e18 1 #:dtype 'int64))
                  '(-4000000000000000000))
    (check-exn #rx"from -2\\^63 up to, but not including, 2\\^63"
               (lambda () (full (expt 2 63) 1 #:dtype 'int64)))
    (check-exn #rx"from -2\\^63 up to, but not including, 2\\^63"
               (lambda () (full +nan.0 1 #:dtype 'int64)))
    (check-equal? (tensor->list (full -5/2 1 #:dtype 'int64)) '(-2))
    (check-exn #rx"a float32 fill value must be NaN, infinite or within"
               (lambda () (full 1e300 1 #:dtype 'float32)))
    (check-exn #rx"^full: contract violation.*float32 fill value"
               (lambda () (full 1e300 1)))
    (check-exn #rx"float16 fill value"
               (lambda () (full 65505 1 #:dtype 'float16)))
    (check-exn #rx"float64 fill value"
               (lambda () (full (expt 2 1024) 1 #:dtype 'float64)))
    (check-equal? (tensor->list (full 1e300 1 #:dtype 'float64)) '(1e300))
    (check-equal? (tensor->list (full -inf.0 1 #:dtype 'bfloat16)) '(-inf.0))
    (check-true (nan? (item (full +nan.0 '() #:dtype 'float16))))
    (check-equal? (tensor->list (full 65504 1 #:dtype 'float16)) '(65504.0))
    (check-equal? (contract-name (fill-value/c 'float32)) 'float32-fill-value)
    (check-equal? (contract-name (fill-value/c)) 'float32-fill-value)
    (for ([dtype (in-list (remq 'bool dtype-symbols))])
      (check-exn (regexp (format "^full: contract violation.* ~a fill value"
                                 dtype))
                 (lambda () (full (expt 2 1024) 1 #:dtype dtype))
                 (format "~a is judged by its own range" dtype)))
    (check-exn #rx"^full-like: contract violation.*float32 fill value.*blaming"
               (lambda () (full-like (zeros 2) 1e300)))
    (check-exn #rx"^full-like: contract violation.*uint8 fill value"
               (lambda () (full-like (zeros 2) 300 #:dtype 'uint8)))
    (check-equal? (tensor->list (full-like (zeros 2 #:dtype 'uint8) 1e300
                                           #:dtype 'float64))
                  '(1e300 1e300))
    (check-equal? (tensor->list (full-like (zeros 1 #:dtype 'int64)
                                           (add1 (expt 2 60))))
                  (list (add1 (expt 2 60))))
    (check-equal? (dtype (zeros 2 #:dtype 'float16)) 'float16)
    (check-equal? (dtype (ones 2 #:dtype 'bfloat16)) 'bfloat16)
    (check-exn exn:fail:contract? (lambda () (zeros 2 #:dtype 'float8)))
    (check-exn exn:fail:contract? (lambda () (zeros '(2) 3)))
    (check-equal? (tensor->list (arange 3)) '(0.0 1.0 2.0))
    (check-equal? (tensor->list (arange 1 2.5 0.5)) '(1.0 1.5 2.0))
    (check-equal? (tensor->list (eye 2)) '(1.0 0.0 0.0 1.0))
    (check-equal? (tensor-shape (eye 2 3)) '(2 3))
    (check-equal? (tensor->list (arange 3 #:dtype 'int64)) '(0 1 2))
    (check-equal? (tensor->list (arange 2 5 #:dtype 'int64)) '(2 3 4))
    (check-equal? (dtype (arange 0 1 0.25)) 'float32)
    (check-equal? (device (arange 2 #:device 'cpu)) (cpu-device))
    (check-equal? (tensor->list (eye 2 #:dtype 'int64)) '(1 0 0 1))
    (check-equal? (dtype (eye 2 3 #:dtype 'float64)) 'float64)
    (check-equal? (device (eye 2 #:device (cpu-device))) (cpu-device))
    (check-equal? (tensor->list (full-like (zeros 2) 3)) '(3.0 3.0))
    (check-equal? (dtype (full-like (zeros 2 #:dtype 'int64) 3)) 'int64)
    (check-equal? (tensor-shape (full-like (zeros 2 3) 1 #:dtype 'float64))
                  '(2 3)))

  (test-case "constructors take #:requires-grad?; integer dtypes refuse it"
    (check-true (requires-grad? (zeros 2 #:requires-grad? #t)))
    (check-true (requires-grad? (ones 2 #:requires-grad? #t)))
    (check-true (requires-grad? (full 1.5 2 #:requires-grad? #t)))
    (check-true (requires-grad? (arange 3 #:requires-grad? #t)))
    (check-true (requires-grad? (eye 2 #:requires-grad? #t)))
    (check-true (requires-grad? (randn 2 #:requires-grad? #t)))
    (check-true (requires-grad? (zeros-like (ones 2) #:requires-grad? #t)))
    (check-false (requires-grad? (zeros 2)))
    (check-exn exn:fail? (lambda () (zeros 2 #:dtype 'int64 #:requires-grad? #t)))
    (check-exn exn:fail? (lambda () (eye 2 #:dtype 'int64 #:requires-grad? #t))))

  (test-case "randn/rand take placement, dtype, requires-grad, list shapes"
    (manual-seed! 0)
    (define a (randn 2 2))
    (manual-seed! 0)
    (define b (randn '(2 2)))
    (check-equal? (tensor->list a) (tensor->list b) "a list shape draws alike")
    (check-equal? (dtype (randn 2 #:dtype 'float64)) 'float64)
    (check-equal? (tensor-shape (rand 2 3 #:device 'cpu)) '(2 3))
    (check-exn exn:fail:contract? (lambda () (randn 2 #:dtype 'int64)))
    (check-exn exn:fail:contract? (lambda () (rand 2 #:dtype 'bool)))
    (define r (~> (ones 2 3) (to 'float64) rand-like))
    (check-equal? (dtype r) 'float64)
    (check-equal? (tensor-shape r) '(2 3))
    (check-true (andmap (lambda (v) (and (>= v 0.0) (< v 1.0)))
                        (tensor->list r)))
    (check-equal? (tensor-shape (randn-like (zeros 4))) '(4))
    (check-equal? (dtype (randn-like (zeros 4) #:dtype 'float64))
                  'float64))

  (test-case "the half pair: construction, readback, repr, and raw bytes"
    (define half (tensor '(1.0 0.1 65504.0) #:dtype 'float16))
    (check-equal? (dtype half) 'float16)
    (define hs (tensor->list half))
    (check-= (car hs) 1.0 0.0)
    (check-= (cadr hs) 0.1 1e-4)
    (check-false (= (cadr hs) 0.1) "ten mantissa bits")
    (check-= (caddr hs) 65504.0 0.0 "float16's largest finite value")
    (define brain (to-dtype (tensor '(1.0 0.1 100000.0)) 'bfloat16))
    (check-equal? (dtype brain) 'bfloat16)
    (check-= (caddr (tensor->list brain)) 100000.0 512.0 "float32's range")
    (check-equal? (tensor->repr (tensor '(1.0 2.0) #:dtype 'float16))
                  "tensor([1., 2.], dtype=torch.float16)")
    (check-equal? (tensor->repr (zeros 0 #:dtype 'bfloat16))
                  "tensor([], dtype=torch.bfloat16)")
    (check-equal? (dtype (randn 2 #:dtype 'bfloat16)) 'bfloat16)
    (check-equal? (dtype (full 0.5 2 #:dtype 'float16)) 'float16)
    (check-equal? (dtype (arange 3 #:dtype 'bfloat16)) 'bfloat16)
    (check-equal? (item (to-dtype (tensor 3.0) 'bfloat16)) 3.0)
    ;; IEEE half: 1.0 is 0x3C00, -2.0 is 0xC000; bfloat16 1.0 is 0x3F80
    (check-equal? (tensor->bytes (tensor '(1.0 -2.0) #:dtype 'float16))
                  (bytes #x00 #x3C #x00 #xC0))
    (check-equal? (tensor->bytes (tensor '(1.0 -2.0) #:dtype 'bfloat16))
                  (bytes #x80 #x3F #x00 #xC0))
    (check-equal? (tensor->bytes (tensor '(1 0 1) #:dtype 'uint8))
                  (bytes 1 0 1))
    (check-equal? (bytes-length (tensor->bytes (ones 2 3))) 24)
    (check-equal? (tensor->bytes (zeros 0)) #"")
    (define back (bytes->tensor (bytes #x00 #x3C #x00 #xC0) 'float16 '(2 1)))
    (check-equal? (dtype back) 'float16)
    (check-equal? (tensor-shape back) '(2 1))
    (check-equal? (tensor->list back) '(1.0 -2.0))
    (check-equal? (tensor->list (bytes->tensor (bytes 1 0 1) 'bool '(3)))
                  '(1.0 0.0 1.0))
    (check-equal? (dtype (bytes->tensor #"" 'int64 '(0))) 'int64)
    (check-exn #rx"element size"
               (lambda () (bytes->tensor (bytes 1 2 3) 'float16 '(1))))
    (check-exn exn:fail?
               (lambda () (bytes->tensor (bytes 1 2 3 4) 'float16 '(3)))))

  (test-case "dtype inference mirrors torch.tensor (#44)"
    (check-equal? (dtype (tensor '(1 2 3))) 'int64)
    (check-equal? (tensor->repr (tensor '(1 2 3))) "tensor([1, 2, 3])")
    (check-equal? (dtype (tensor '(1 2.0 3))) 'float32)
    (check-equal? (dtype (tensor '(1.0 2.0))) 'float32)
    (check-equal? (dtype (tensor 5)) 'int64)
    (check-equal? (dtype (tensor 5.0)) 'float32)
    ;; 2^53+1 is unrepresentable as a double — proves no float transit
    (check-equal? (tensor->list (tensor (list (+ (expt 2 53) 1))))
                  (list (+ (expt 2 53) 1)))
    (check-equal? (dtype (tensor '(1 2) #:dtype 'float32)) 'float32)
    ;; 2^24+1 survives the f64 marshal (the f32 path truncates to 16777216)
    (check-equal? (tensor->list (to-dtype (tensor '(16777217)) 'float64))
                  '(16777217.0))
    (check-regexp-match #rx"16777217"
                        (tensor->repr
                         (to-dtype (tensor '(16777217)) 'float64)))
    (check-equal? (tensor->list (tensor '(1.9 -1.9) #:dtype 'int64)) '(1 -1))
    (check-equal? (dtype (tensor '(1 2) #:dtype 'float64)) 'float64)
    (check-equal? (contents (tensor '(1 2 0) #:dtype 'bool)) '(bool (3) (1.0 1.0 0.0)))
    (check-equal? (contents (tensor '((#t #f) (#f #t)))) '(bool (2 2) (1.0 0.0 0.0 1.0)))
    (check-equal? (contents (tensor #t)) '(bool () (1.0)))
    (check-equal? (contents (tensor '(#t 2))) '(int64 (2) (1 2)))
    (check-equal? (contents (tensor '(#t 2.5))) '(float32 (2) (1.0 2.5)))
    (check-equal? (contents (tensor '(#t #f) #:dtype 'uint8)) '(uint8 (2) (1 0)))
    (check-equal? (contents (tensor (bytes 0 1 2) #:dtype 'bool)) '(bool (3) (0.0 1.0 1.0)))
    (check-equal? (contents (tensor (f32vector 0.0 -0.5) #:dtype 'bool)) '(bool (2) (0.0 1.0)))
    (check-equal? (contents (tensor '() #:dtype 'bool)) '(bool (0) ()))
    (check-equal? (tensor->list (tensor '(9223372036854775807) #:dtype 'int64))
                  '(9223372036854775807))
    (check-exn #rx"^tensor: cannot convert value to int64"
               (lambda () (tensor '(9223372036854775808) #:dtype 'int64)))
    (check-equal? (tensor->list (transpose (tensor '((1 2) (3 4))) 0 1))
                  '(1 3 2 4))
    (check-equal? (dtype (tensor '())) 'float32)
    (check-equal? (tensor->repr (tensor '())) "tensor([])")
    (check-equal? (tensor->repr (tensor '() #:dtype 'int64))
                  "tensor([], dtype=torch.int64)")
    (check-equal? (tensor->repr (tensor '(() ())))
                  "tensor([], size=(2, 0))")
    (check-equal? (tensor->repr (tensor '(() ()) #:dtype 'int64))
                  "tensor([], size=(2, 0), dtype=torch.int64)")
    (let ([q (tensor '((1 2 3)) #:device (device 'cpu))])
      (check-equal? (shape q) '(1 3))
      (check-equal? (dtype q) 'int64)
      (check-equal? (numel q) 3)
      (check-equal? (device q) (cpu-device))
      (check-equal? (device 'cuda) (cuda-device 0))
      (check-equal? (device 'cuda 1) (cuda-device 1))
      (check-exn exn:fail:contract? (lambda () (device q 1)))
      (check-exn exn:fail:contract? (lambda () (device 'cpu 1)))
      (check-equal? (device 'cpu 0) (cpu-device)))
    (check-equal? (dtype (eq (tensor '(1 2)) 1)) 'bool)
    (check-equal? (tensor->repr (eq (tensor '(1 2)) 1))
                  "tensor([ True, False])")
    (check-exn #rx"non-finite"
               (lambda () (tensor '(+inf.0) #:dtype 'int64)))
    ;; 2^53 < 2^53+1 must hold exactly — a double transit would flip it
    (check-equal? (tensor->list (lt (tensor (expt 2 53))
                                    (+ (expt 2 53) 1)))
                  '(1.0))
    (check-equal? (tensor->list (eq (tensor (+ (expt 2 53) 1))
                                    (expt 2 53)))
                  '(0.0)))

  (test-case "large tensors summarize like PyTorch (#45)"
    (define r (tensor->repr (zeros 1024 1024)))
    (check-regexp-match #rx"\\.\\.\\." r)
    (check-true (< (string-length r) 400))
    (check-equal?
     (tensor->repr (tensor (build-list 2000 values)))
     "tensor([   0,    1,    2,  ..., 1997, 1998, 1999])")
    (check-false (regexp-match? #rx"\\.\\.\\." (tensor->repr (zeros 1000))))
    (check-regexp-match #rx"\\.\\.\\." (tensor->repr (zeros 1001)))
    (manual-seed! 0)
    (let ([r (tensor->repr (mul (randn 2000) 1e10))])
      (check-regexp-match #rx"e[+][0-9][0-9]" r)
      (check-true (< (string-length r) 400)))
    ;; a dimension of exactly 2*edgeitems (6 rows) never elides
    (let ([r (tensor->repr (zeros 6 200))])
      (check-regexp-match #rx"\\.\\.\\." r)
      (check-false (regexp-match? #rx"\n *\\.\\.\\.," r))
      (check-equal? (length (regexp-match* #rx"\n" r)) 5)))

  (test-case "tensor from nested lists infers the shape"
    (define t (tensor '((1 2 3) (4 5 6))))
    (check-equal? (tensor-shape t) '(2 3))
    (check-equal? (tensor->list t) '(1 2 3 4 5 6))
    (check-equal? (tensor-shape (tensor 5)) '())
    (check-equal? (tensor-shape (tensor '(1 2))) '(2))
    (check-exn exn:fail? (lambda () (tensor '((1 2) (3))))))

  (test-case "shape ops"
    (define t (tensor '((1 2 3) (4 5 6))))
    (check-equal? (tensor-shape (reshape t 3 2)) '(3 2))
    (check-equal? (tensor-shape (reshape t -1)) '(6))
    (check-equal? (tensor-shape (view t 6)) '(6))
    (check-equal? (tensor->list (transpose t 0 1)) '(1 4 2 5 3 6))
    (check-equal? (tensor-shape (permute t 1 0)) '(3 2))
    (check-equal? (tensor-shape (unsqueeze t 0)) '(1 2 3))
    (check-equal? (tensor-shape (squeeze (unsqueeze t 0))) '(2 3))
    (check-equal? (tensor-shape (squeeze (unsqueeze t 0) 0)) '(2 3))
    (check-equal? (tensor-shape (cat (list t t))) '(4 3))
    (check-equal? (tensor-shape (cat (list t t) 1)) '(2 6))
    (check-equal? (tensor-shape (stack (list t t))) '(2 2 3)))

  (test-case "elementwise with scalar dispatch on either side"
    (define x (tensor '(1 -2 3)))
    (check-equal? (tensor->list (+ x x)) '(2 -4 6))
    (check-equal? (tensor->list (+ x 1)) '(2 -1 4))
    (check-equal? (tensor->list (+ 1 x)) '(2 -1 4))
    (check-equal? (tensor->list (- x 1)) '(0 -3 2))
    (check-equal? (tensor->list (- 1 x)) '(0 3 -2))
    (check-equal? (tensor->list (* x 2)) '(2 -4 6))
    (check-equal? (tensor->list (sin (zeros 2))) '(0.0 0.0))
    (check-equal? (tensor->list (cos (zeros 2))) '(1.0 1.0))
    (check-equal? (sin 0) 0)
    (check-equal? (cos 0) 1)
    (check-= (car (tensor->list (sin (tensor '(0.5))))) (sin 0.5) 1e-6)
    (check-= (car (tensor->list (cos (tensor '(0.5))))) (cos 0.5) 1e-6)
    (check-equal? (tensor->list (abs (tensor '(-1.5 2.0 -0.0))))
                  '(1.5 2.0 0.0))
    (check-equal? (abs -3) 3)
    (check-exn exn:fail:contract? (lambda () (abs 1+2i)))
    (check-equal? (item (max (abs (- (tensor '(1.0 -4.0)) (tensor '(2.0 -1.5))))))
                  2.5)
    (check-equal? (tensor->list (/ x 2)) '(0.5 -1.0 1.5))
    (check-equal? (tensor->list (/ 6 (tensor '(1 2 3)))) '(6.0 3.0 2.0))
    (check-equal? (tensor->list (neg x)) '(-1 2 -3))
    (check-equal? (tensor->list (relu x)) '(1 0 3))
    (check-equal? (tensor->list (pow x 2)) '(1 4 9)))

  (test-case "gelu (exact erf form): x * Phi(x)"
    (define g (gelu (tensor '(0.0 1.0 -1.0))))
    (check-= (car (tensor->list g)) 0.0 1e-6)
    (check-= (cadr (tensor->list g)) 0.841345 1e-5)
    (check-= (caddr (tensor->list g)) -0.158655 1e-5)
    (check-equal? (tensor->list (gelu (tensor '(0.0 1.0 -1.0))
                                      #:approximate 'none))
                  (tensor->list g)))

  (test-case "gelu #:approximate 'tanh is GPT-2's tanh form"
    (define g (tensor->list (gelu (tensor '(0.0 1.0 -1.0))
                                  #:approximate 'tanh)))
    (check-= (car g) 0.0 1e-6)
    (check-= (cadr g) 0.841192 1e-5)
    (check-= (caddr g) -0.158808 1e-5)
    (check-exn exn:fail:contract?
               (lambda () (gelu (tensor '(1.0)) #:approximate 'erf))))

  (test-case "silu: x * sigmoid(x)"
    (define y (tensor->list (silu (tensor '(0.0 1.0 -1.0)))))
    (check-= (car y) 0.0 1e-6)
    (check-= (cadr y) 0.7310586 1e-5)
    (check-= (caddr y) -0.2689414 1e-5))

  (test-case "leaky-relu: the negative side is scaled"
    (define y (tensor->list (leaky-relu (tensor '(-2.0 0.0 3.0))
                                        #:negative-slope 0.1)))
    (check-= (car y) -0.2 1e-6)
    (check-= (cadr y) 0.0 1e-6)
    (check-= (caddr y) 3.0 1e-6)
    (check-= (car (tensor->list (leaky-relu (tensor '(-1.0))))) -0.01 1e-7))

  (test-case "linear: x times the transposed weight, plus the bias"
    (define x (tensor '((1.0 2.0))))
    (define w (tensor '((1.0 0.0) (0.0 1.0) (1.0 1.0))))
    (check-equal? (tensor->list (linear x w)) '(1.0 2.0 3.0))
    (check-equal? (tensor->list (linear x w #:bias (tensor '(0.5 0.5 0.5))))
                  '(1.5 2.5 3.5))
    (check-equal? (tensor-shape (linear (randn 5 4 3) (randn 2 3))) '(5 4 2)))

  (test-case "flip: one dim or several"
    (define x (reshape (arange 4) 2 2))
    (check-equal? (tensor->list (flip x 1)) '(1.0 0.0 3.0 2.0))
    (check-equal? (tensor->list (flip x '(0 1))) '(3.0 2.0 1.0 0.0)))

  (test-case "batch-norm: statistics are a pair, required unless training"
    (define x (reshape (tensor '(1.0 3.0 5.0 7.0)) 1 2 1 2))
    (for ([v (in-list (tensor->list (batch-norm x #:training? #t)))]
          [w (in-list '(-1.0 1.0 -1.0 1.0))])
      (check-= v w 1e-4))
    (define mean (zeros 2))
    (define var (ones 2))
    (for ([v (in-list (tensor->list (batch-norm x #:running-mean mean
                                                #:running-var var)))]
          [w (in-list '(1.0 3.0 5.0 7.0))])
      (check-= v w 1e-4))
    (batch-norm x #:running-mean mean #:running-var var #:training? #t)
    (check-= (car (tensor->list mean)) 0.2 1e-5 "updated in place")
    (check-= (car (tensor->list var)) 1.1 1e-5 "unbiased batch variance")
    (check-exn #rx"running statistics" (lambda () (batch-norm x)))
    (check-exn #rx"running statistics"
               (lambda () (batch-norm x #:training? #f)))
    (check-exn #rx"running statistics"
               (lambda () (batch-norm x #:running-mean mean #:training? #t))))

  (test-case "upsample-nearest2d: every pixel becomes a scale by scale block"
    (define x (reshape (arange 4) 1 1 2 2))
    (define y (upsample-nearest2d x))
    (check-equal? (tensor-shape y) '(1 1 4 4))
    (check-equal? (tensor->list y)
                  '(0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0 2.0 2.0 3.0 3.0 2.0 2.0 3.0 3.0))
    (check-equal? (tensor-shape (upsample-nearest2d (randn 2 3 5 7) #:scale 3)) '(2 3 15 21))
    (check-exn #rx"image-batch"
               (lambda () (upsample-nearest2d (randn 2 3 4 4 4)))))

  (test-case "clamp: either bound, both, and ATen's refusal of neither"
    (define x (tensor '(-2.0 -0.5 0.0 0.5 2.0)))
    (check-equal? (tensor->list (clamp x #:min -1)) '(-1.0 -0.5 0.0 0.5 2.0))
    (check-equal? (tensor->list (clamp x #:max 1)) '(-2.0 -0.5 0.0 0.5 1.0))
    (check-equal? (tensor->list (clamp x #:min -1 #:max 1)) '(-1.0 -0.5 0.0 0.5 1.0))
    (check-exn #rx"at least one bound" (lambda () (clamp x))))

  (test-case "conv-transpose2d scatters each pixel over the kernel"
    (define x (reshape (tensor '(1.0 2.0 3.0 4.0)) 1 1 2 2))
    (define w (ones 1 1 2 2))
    (check-equal? (tensor->list (conv-transpose2d x w))
                  '(1.0 3.0 2.0 4.0 10.0 6.0 3.0 7.0 4.0))
    (check-equal? (shape (conv-transpose2d x w #:stride 2 #:output-padding 1))
                  '(1 1 5 5))
    (check-equal? (shape (conv-transpose2d (ones 1 2 2 2) (ones 2 3 2 2)))
                  '(1 3 3 3)
                  "the weight is laid out (in, out, kH, kW)")
    (check-exn #rx"^conv-transpose2d: contract violation"
               (lambda () (conv-transpose2d x w #:stride 0))))

  (test-case "group-norm normalises per group, then affines"
    (define x (reshape (tensor '(1.0 3.0 5.0 7.0)) 1 2 1 2))
    (for ([got (in-list (tensor->list (group-norm x 2)))]
          [want (in-list '(-1.0 1.0 -1.0 1.0))])
      (check-= got want 1e-4))
    (for ([got (in-list (tensor->list (group-norm x 2 #:weight (full 2.0 2)
                                                  #:bias (ones 2))))]
          [want (in-list '(-1.0 3.0 -1.0 3.0))])
      (check-= got want 1e-4))
    (check-exn #rx"^group-norm: contract violation" (lambda () (group-norm x 0))))

  (test-case "tril/triu default diagonal + offsets"
    (define m (reshape (arange 1 10) 3 3))
    (check-equal? (tensor->list (tril m))
                  '(1.0 0.0 0.0 4.0 5.0 0.0 7.0 8.0 9.0))
    (check-equal? (tensor->list (triu m))
                  '(1.0 2.0 3.0 0.0 5.0 6.0 0.0 0.0 9.0))
    (check-equal? (tensor->list (tril m -1))
                  '(0.0 0.0 0.0 4.0 0.0 0.0 7.0 8.0 0.0))
    (check-equal? (tensor->list (triu m 1))
                  '(0.0 2.0 3.0 0.0 0.0 6.0 0.0 0.0 0.0)))

  (test-case "masked-fill: comparison-built bool mask, [T,T] over [B,T,T]"
    (define x (tensor '(10 20 30 40)))
    (define mask (ne (tensor '(0 1 0 1)) 0))
    (check-equal? (tensor->list (masked-fill x mask -100))
                  '(10 -100 30 -100))
    (define causal (eq (tril (ones 2 2)) 0))
    (check-equal? (tensor->list (masked-fill (ones 2 2) causal 0))
                  '(1.0 0.0 1.0 1.0))
    (check-equal? (tensor->list (masked-fill (ones 2 2 2) causal 0))
                  '(1.0 0.0 1.0 1.0 1.0 0.0 1.0 1.0)))

  (test-case "embedding #:padding-idx marshals; ATen's forward ignores it"
    (define weight (reshape (arange 1 9) 4 2))
    (define indices (to-dtype (tensor '(2 0 2)) 'int64))
    (check-equal? (tensor->list (embedding indices weight #:padding-idx 0))
                  (tensor->list (embedding indices weight))))

  (test-case "embedding gathers rows, F.embedding arg order"
    (define weight (reshape (arange 1 9) 4 2))
    (define indices (to-dtype (tensor '(2 0 2)) 'int64))
    (define out (embedding indices weight))
    (check-equal? (tensor-shape out) '(3 2))
    (check-equal? (tensor->list out) '(5.0 6.0 1.0 2.0 5.0 6.0)))

  (test-case "layer-norm: bare + affine, int normalized-shape"
    (define x (tensor '((1.0 2.0 3.0) (4.0 6.0 8.0))))
    (define bare (layer-norm x 3))
    (check-equal? (tensor-shape bare) '(2 3))
    (check-= (car (tensor->list bare)) -1.2247 1e-4)
    (check-= (cadr (tensor->list bare)) 0.0 1e-4)
    (check-= (caddr (tensor->list bare)) 1.2247 1e-4)
    (define affine
      (layer-norm x '(3) #:weight (mul (ones 3) 2) #:bias (ones 3)))
    (for ([a (in-list (tensor->list affine))]
          [b (in-list (tensor->list bare))])
      (check-= a (+ (* 2 b) 1) 1e-4))
    ;; multi-dim normalized-shape: joint stats over the trailing [2,3]
    ;; dims, not per-row
    (define m (tensor '(((1.0 2.0 3.0) (4.0 6.0 8.0))
                        ((10.0 20.0 30.0) (40.0 60.0 80.0)))))
    (define nm (layer-norm m '(2 3)))
    (check-equal? (tensor-shape nm) '(2 2 3))
    (define vals (tensor->list nm))
    (check-= (apply + (take vals 6)) 0.0 1e-3)
    (check-= (apply + (drop vals 6)) 0.0 1e-3)
    (check-true (> (abs (- (apply + (take vals 3))
                           (apply + (take (drop vals 3) 3))))
                   0.1)))

  (test-case "exp/log/sqrt/tanh/max/min fall back to racket/base on numbers"
    (check-equal? (exp 0) 1)
    (check-equal? (log 1) 0)
    (check-equal? (log 8 2) 3.0)
    (check-equal? (sqrt 4) 2)
    (check-equal? (tanh 0) 0)
    (check-= (tanh 0.5) 0.46211715726 1e-9)
    (check-equal? (max 1 2 3) 3)
    (check-equal? (min 1 2 3) 1)
    (check-= (item (tanh (tensor '(0.5)))) 0.4621171 1e-5)
    (define x (tensor '(1 4 9)))
    (check-equal? (tensor->list (sqrt x)) '(1.0 2.0 3.0))
    (check-= (item (exp (tensor 0))) 1.0 1e-6)
    (check-= (item (log (tensor 1))) 0.0 1e-6)
    (check-equal? (item (max x)) 9)
    (check-equal? (item (min x)) 1))

  (test-case "reductions"
    (define t (tensor '((1.0 2.0) (3.0 4.0))))
    (check-equal? (item (sum t)) 10.0)
    (check-equal? (item (mean t)) 2.5)
    (check-equal? (tensor->list (argmax t 1)) '(1 1))
    (check-equal? (item (argmax t)) 3)
    (check-equal? (tensor-shape (argmax t 1 #:keepdim? #t)) '(2 1))
    (define p (softmax t 1))
    (define vals (tensor->list p))
    (check-= (+ (car vals) (cadr vals)) 1.0 1e-6)
    (check-= (item (sum (exp (log-softmax t 1)))) 2.0 1e-5))

  (test-case "linalg"
    (define a (tensor '((1 2) (3 4))))
    (define v (tensor '(1 1)))
    (check-equal? (tensor->list (matmul a a)) '(7 10 15 22))
    (check-equal? (tensor->list (mm a a)) '(7 10 15 22))
    (check-equal? (tensor->list (mv a v)) '(3 7))
    (check-equal? (item (dot v v)) 2)
    (check-exn exn:fail? (lambda () (mv a (tensor '(1 1 1))))))

  (test-case "item and to-dtype"
    ;; 2^53+1 items out exact — the double path would round it
    (check-equal? (item (tensor 42)) 42)
    (check-equal? (item (tensor 42.0)) 42.0)
    (check-equal? (item (tensor (+ (expt 2 53) 1))) (+ (expt 2 53) 1))
    (check-exn exn:fail? (lambda () (item (tensor '(1 2)))))
    (define i (to-dtype (tensor '(1.5 2.5)) 'int64))
    (check-equal? (tensor->list i) '(1 2)))

  (test-case "+ - * / dispatch on tensors and stay racket/base on numbers"
    (check-equal? (+ 1 2 3) 6)
    (check-equal? (* 2 3 4) 24)
    (check-equal? (- 5 1) 4)
    (check-equal? (/ 6 3) 2)
    (check-equal? (+) 0)
    (check-equal? (*) 1)
    (define x (tensor '(1 2)))
    (check-equal? (tensor->list (+ x 1)) '(2 3))
    (check-equal? (tensor->list (+ 1 x 1)) '(3 4))
    (check-equal? (tensor->list (- x)) '(-1 -2))
    (check-equal? (tensor->list (- 3 x)) '(2 1))
    (check-equal? (tensor->list (* x (tensor '(3 4)))) '(3 8))
    (check-equal? (tensor->list (/ x)) '(1.0 0.5))
    (check-equal? (tensor->list (/ x 2)) '(0.5 1.0)))

  (test-case "@ is matmul and chains left like Python"
    (define a (tensor '((1.0 2.0) (3.0 4.0))))
    (define i (eye 2))
    (check-equal? (tensor->list (@ a i)) '(1.0 2.0 3.0 4.0))
    (check-equal? (tensor->list (@ a i a)) (tensor->list (matmul a a))))

  (test-case "t and Σ aliases, threading pipelines"
    (define a (tensor '((1 2) (3 4))))
    (check-equal? (tensor->list (t a 0 1)) (tensor->list (transpose a 0 1)))
    (check-equal? (item (Σ a)) 10)
    (define x (tensor '(1 2 3)))
    (check-equal? (item (~> x (* x) Σ)) 14))

  (test-case "tensor #:requires-grad? marks the leaf at construction"
    (define x (tensor '(1.0 2.0) #:requires-grad? #t))
    (check-true (requires-grad? x))
    (check-false (requires-grad? (tensor '(1.0 2.0))))
    (check-exn exn:fail?
               (lambda () (tensor '(1 2) #:requires-grad? #t))))

  (test-case "sequence ingestion: vectors, math vectors, mixed nesting (#55)"
    (check-equal? (tensor->list (tensor (vector 1 2 3))) '(1 2 3))
    (check-equal? (dtype (tensor (vector 1 2 3))) 'int64)
    (check-equal? (dtype (tensor (vector 1 2.0))) 'float32)
    (check-equal? (shape (tensor (vector (vector 1.0 2.0) (vector 3.0 4.0))))
                  '(2 2))
    (check-equal? (tensor->list (tensor (list (vector 1 2) (list 3 4))))
                  '(1 2 3 4))
    (check-equal? (shape (tensor (vector '((1.0) (2.0)) '((3.0) (4.0)))))
                  '(2 2 1))
    (check-equal? (shape (tensor (list (f32vector 1.0 2.0)
                                       (f32vector 3.0 4.0))))
                  '(2 2))
    (check-equal? (dtype (tensor (list (s64vector 1 2)))) 'int64)
    (check-equal? (tensor->list (tensor (f32vector 1.5 2.5))) '(1.5 2.5))
    (check-equal? (dtype (tensor (f32vector 1.5))) 'float32)
    ;; zero-copy path: content past 2^53 proves no float transit
    (check-equal? (tensor->list (tensor (s64vector (add1 (expt 2 53)))))
                  (list (add1 (expt 2 53))))
    (check-equal? (dtype (tensor (s64vector 1))) 'int64)
    (check-equal? (tensor->list (tensor (f32vector 1.9) #:dtype 'int64))
                  '(1))
    (check-equal? (tensor->list (tensor (s64vector 3) #:dtype 'float32))
                  '(3.0))
    (check-equal? (dtype (tensor (vector))) 'float32)
    (check-equal? (tensor->repr (tensor (vector (vector) (vector))))
                  "tensor([], size=(2, 0))")
    (check-exn #rx"ragged"
               (lambda () (tensor (vector (vector 1 2) (vector 3)))))
    (check-exn #rx"ragged"
               (lambda () (tensor (list (f32vector 1.0 2.0)
                                        (f32vector 3.0)))))
    (check-exn #rx"ragged"
               (lambda ()
                 (tensor (vector (vector 1 2)
                                 (vector (vector 3) (vector 4))))))
    (check-exn #rx"ragged"
               (lambda ()
                 (tensor (list (list 1 2)
                               (vector (vector 3) (vector 4))))))
    (check-exn #rx"ragged"
               (lambda () (tensor (list (list 1) 2)))))

  (test-case "select views and tensor-ref sugar (#46)"
    (define t (tensor '((1 2 3) (4 5 6))))
    (check-equal? (tensor->list (select t 0 1)) '(4 5 6))
    (check-equal? (tensor->list (select t 1 -1)) '(3 6))
    (check-equal? (shape (select t 0 0)) '(3))
    (let ([m (tensor '((1.0 2.0) (3.0 4.0)))])
      (sub! (select m 0 0) (select m 0 0))
      (check-equal? (tensor->list m) '(0.0 0.0 3.0 4.0)))
    (check-equal? (ref t 1 2) 6)
    (check-equal? (tensor-ref t -1 -1) 6)
    (check-equal? (ref (tensor '((1.5 2.5))) 0 1) 2.5)
    (check-equal? (ref (tensor 7)) 7)
    ;; 2^53+1 survives because the walk stays device-resident until item
    (check-equal? (ref (tensor (list (add1 (expt 2 53)))) 0)
                  (add1 (expt 2 53)))
    (check-exn exn:fail? (lambda () (select t 0 5))))

  (test-case "ref mirrors python indexing: slices, ellipsis, None, masks (#46)"
    (define t (tensor '((1 2 3) (4 5 6))))
    (check-equal? (tensor->list (ref t 0)) '(1 2 3))
    (check-equal? (tensor->list (ref (arange 6) (:: 1 3))) '(1.0 2.0))
    (check-equal? (tensor->list (ref (arange 6) (:: #f #f 2))) '(0.0 2.0 4.0))
    (check-equal? (tensor->list (ref t (::) (:: 1 #f))) '(2 3 5 6))
    (check-equal? (shape (ref t (:: 1) (:: 2))) '(1 2))
    (let ([m (tensor '((1.0 2.0) (3.0 4.0)))])
      (sub! (ref m (:: 0 1)) (ref m (:: 0 1)))
      (check-equal? (tensor->list m) '(0.0 0.0 3.0 4.0)))
    (check-equal? (tensor->list (ref t '... 0)) '(1 4))
    (check-equal? (shape (ref t (::) #f)) '(2 1 3))
    (check-equal? (shape (ref t '... #f)) '(2 3 1))
    (check-equal? (tensor->list
                   (ref (tensor '(((1 2) (3 4)) ((5 6) (7 8)))) 1 '... 0))
                  '(5 7))
    (check-equal? (tensor->list (ref t (gt t 4))) '(5 6))
    ;; a rank-1 mask keeps python's dimension semantics: rows where true
    (check-equal? (tensor->list (ref t (ne (tensor '(0 1)) 0)))
                  '(4 5 6))
    (check-equal? (shape (ref t (ne (tensor '(0 1)) 0))) '(1 3))
    (check-equal? (tensor->list (ref t (::) (ne (tensor '(1 0 1)) 0)))
                  '(1 3 4 6))
    (check-equal? (shape (ref t '(0 0 1))) '(3 3))
    (check-equal? (tensor->list (ref t '(1 0) 0)) '(4 1))
    (check-equal? (tensor->list (ref t '(-1 0) 0)) '(4 1))
    (check-equal? (tensor->list (ref t '#(1 0) 0)) '(4 1))
    (check-equal? (tensor->list (ref t '#(-1 0) 0)) '(4 1))
    (check-equal? (tensor->list
                   (ref (arange 5) (to-dtype (tensor '(-1 0)) 'int64)))
                  '(4.0 0.0))
    (check-equal? (ref (gt t 4) 1 2) #t)
    (check-equal? (ref (gt t 4) 0 0) #f)
    (check-exn #rx"too many indices" (lambda () (ref t 0 0 0)))
    (check-exn #rx"at most one" (lambda () (ref t '... '...)))
    (let ([cube (tensor '(((1 2) (3 4)) ((5 6) (7 8))))])
      ;; a rank-m mask consumes m dims: python's masked-dims collapse
      (check-equal? (shape (ref cube (ne (tensor '((1 0) (0 1))) 0))) '(2 2))
      (check-equal? (tensor->list (ref cube (ne (tensor '((1 0) (0 1))) 0)))
                    '(1 2 7 8)))
    (check-exn #rx"too many indices" (lambda () (ref t (gt t 4) 0)))
    (check-exn #rx"mask shape" (lambda () (ref t 0 (ne (tensor '(1 0)) 0))))
    ;; python rejects broadcastable-but-unequal full-rank masks
    (check-exn #rx"mask shape"
               (lambda () (ref t (ne (tensor '((1 0 1))) 0))))
    (check-exn exn:fail:contract?
               (lambda () (ref t (tensor '(0.5 1.0)))))
    (check-exn exn:fail:contract? (lambda () (ref t '#(0.5))))
    (check-exn exn:fail:contract?
               (lambda () (ref t (to-dtype (tensor '((0 1))) 'int64))))
    (check-exn exn:fail:contract?
               (lambda () (ref t 0 (gt (tensor 1) 0))))
    (check-exn exn:fail:contract?
               (lambda () (tensor-ref t (tensor '(0.5 1.0)))))
    (check-exn exn:fail:contract?
               (lambda () (tensor-ref t 0 (gt (tensor 1) 0))))
    (check-exn exn:fail:contract?
               (lambda () (ref t (: "bad" 2))))
    (check-exn exn:fail:contract?
               (lambda () (ref t (: 0 2 1.5))))
    (check-exn exn:fail? (lambda () (ref (arange 6) (:: #f #f -1)))))

  (test-case "ref macro sugar expands to tensor-ref value specs (#46)"
    (define t (tensor '((1 2 3) (4 5 6))))
    (check-equal? (tensor->list (ref t : 0))
                  (tensor->list (tensor-ref t (::) 0)))
    (check-equal? (tensor->list (ref t (: 1 3)))
                  (tensor->list (tensor-ref t (:: 1 3))))
    (check-equal? (tensor->list (ref t (: 2)))
                  (tensor->list (tensor-ref t (:: 2))))
    (check-equal? (tensor->list (ref t (:~ 1)))
                  (tensor->list (tensor-ref t (:: 1 #f))))
    (check-equal? (tensor->list (ref t (: 1 _)))
                  (tensor->list (tensor-ref t (:: 1 #f))))
    (check-equal? (tensor->list (ref t : (: _ _ 2)))
                  (tensor->list (tensor-ref t (::) (:: #f #f 2))))
    (check-equal? (tensor->list (ref t : (:~ 0 2)))
                  (tensor->list (tensor-ref t (::) (:: 0 #f 2))))
    (check-equal? (tensor->list (ref t : (:~ _ 2)))
                  (tensor->list (tensor-ref t (::) (:: #f #f 2))))
    (check-equal? (tensor->list (ref t (:~ 1 _)))
                  (tensor->list (tensor-ref t (:: 1 #f))))
    (check-equal? (tensor->list (ref t : (: 0 _ 2)))
                  (tensor->list (tensor-ref t (::) (:: 0 #f 2))))
    (check-equal? (tensor->list (ref t (: 0 2 _)))
                  (tensor->list (tensor-ref t (:: 0 2))))
    (check-equal? (tensor->list (ref t .. 0))
                  (tensor->list (tensor-ref t '... 0)))
    (check-equal? (shape (ref t : _)) (shape (tensor-ref t (::) #f)))
    (check-equal? (shape (ref t _)) '(1 2 3))
    (let ([lo 0])
      (check-equal? (tensor->list (ref t (: (add1 lo) (+ 1 2)) 0))
                    '(4)))
    (let ([s (:: 1 3)])
      (check-equal? (tensor->list (ref t 0 s)) '(2 3)))
    (check-equal? (tensor->list (ref t (gt t 4))) '(5 6))
    (check-equal? (apply tensor-ref t (list 1 2)) 6)
    ;; `..` survives inside another macro's template (a literal `...`
    ;; there would be the macro ellipsis and fail to expand)
    (let-syntax ([first-of-last-dim
                  (syntax-rules () [(_ x) (ref x .. 0)])])
      (check-equal? (tensor->list (first-of-last-dim t)) '(1 4))))

  (test-case "wrong call shapes get contract blame at the facade"
    (check-exn exn:fail:contract? (lambda () (add 1 2)))
    (check-exn exn:fail:contract? (lambda () (sub 1.0 2.0)))
    (check-exn exn:fail:contract? (lambda () (log (tensor '(1 2)) 2)))
    (check-exn exn:fail:contract? (lambda () (max (tensor '(1 2)) 3)))
    (check-exn exn:fail:contract? (lambda () (argmax even?)))
    (check-exn exn:fail:contract?
               (lambda () (argmax even? '(1 2) #:keepdim? #t))))

  (test-case "rand and uniform! stay in range"
    (manual-seed! 0)
    (define u (rand 64))
    (for ([x (in-list (tensor->list u))])
      (check-true (and (>= x 0.0) (< x 1.0))))
    (define w (zeros 64))
    (uniform! w -2.0 -1.0)
    (for ([x (in-list (tensor->list w))])
      (check-true (and (>= x -2.0) (< x -1.0)))))

  (test-case "comparison dispatchers: tensor rhs and real rhs agree"
    (define a (tensor '(1 2 3)))
    (check-equal? (tensor->list (eq a (tensor '(1 5 3)))) '(1.0 0.0 1.0))
    (check-equal? (tensor->list (< a (tensor '(2 2 2)))) '(1.0 0.0 0.0))
    (check-equal? (tensor->list (>= a 2)) '(0.0 1.0 1.0))
    (check-equal? (tensor->list (ne a 2)) '(1.0 0.0 1.0))
    (check-equal? (tensor->list (> a 2.5)) '(0.0 0.0 1.0)))

  (test-case "the ordering operators dispatch on a tensor and defer on reals"
    (define a (tensor '(1 2 3)))
    (check-equal? (tensor->list (< a 2)) '(1.0 0.0 0.0))
    (check-equal? (tensor->list (<= a (tensor '(2 2 2)))) '(1.0 1.0 0.0))
    (check-equal? (tensor->list (< 2 a)) '(0.0 0.0 1.0) "a real lhs mirrors")
    (check-equal? (tensor->list (>= 2 a)) '(1.0 1.0 0.0) "a real lhs mirrors")
    (check-equal? (dtype (>= a 2)) 'bool)
    (check-true (< 1 2 3))
    (check-false (>= 1 2))
    (check-true (> 3))
    (check-exn #rx"<: a tensor comparison takes two operands"
               (lambda () (< 0 a 3)))
    (check-exn #rx"contract violation" (lambda () (>= "a" 1))))

  (test-case "flatten collapses dims and rejects an invalid range"
    (define t (reshape (arange 120) 2 3 4 5))
    (check-equal? (tensor-shape (flatten t)) '(120))
    (check-equal? (tensor-shape (flatten t 1)) '(2 60))
    (check-equal? (tensor-shape (flatten t 1 2)) '(2 12 5))
    (check-equal? (tensor-shape (flatten t 0 -1)) '(120))
    (check-equal? (tensor-shape (flatten (zeros))) '(1))
    (check-equal? (flatten '(1 (2 3))) '(1 2 3))
    (check-exn #rx"invalid dim range" (lambda () (flatten t 3 1))))

  (test-case "narrow returns a view aliasing the source storage"
    (define t (tensor '(1.0 2.0 3.0 4.0)))
    (define v (narrow t 0 1 2))
    (check-equal? (tensor->list v) '(2.0 3.0))
    (uniform! v 0.0 0.0)
    (check-equal? (tensor->list t) '(1.0 0.0 0.0 4.0))))
