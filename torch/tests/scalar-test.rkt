#lang racket/base

(module+ test
  (require rackunit
           (for-syntax racket/base (only-in syntax/parse/pre ...+ expr))
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           (prefix-in g:
                      (only-in "../generated.rkt"
                               add-scalar clamp foreach-div-scalarlist! foreach-mul-scalar!
                               mul-scalar! pow-tensor-scalar rsub-scalar sum-dim-intlist))
           (only-in "../main.rkt"
                    * + - / < <= > >= add addcdiv! addcmul! clamp cpu-device div dtype eq ge gt
                    index-add! index-fill! item le leaky-relu lt masked-fill masked-fill! mul mul!
                    native-memory-use ne pow reclaim-native-memory! scatter! sub sub! tensor
                    tensor->list tensor-ref! to-dtype where)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/gradcheck.rkt" gradcheck))

  (define no-double-holds (add1 (expt 2 53)))
  (define largest (sub1 (expt 2 63)))
  (define smallest (- (expt 2 63)))

  (define (check-refused op-name call)
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? (format "^~a: contract violation" (regexp-quote op-name))
                                     (exn-message e))))
               call))

  (test-case "an exact integer crosses unrounded and keeps an integer tensor's dtype"
    (for ([n (list 2 0 -1 no-double-holds (- no-double-holds) largest smallest)])
      (define sum (g:add-scalar (tensor '(0)) n 1))
      (check-equal? (dtype sum) 'int64)
      (check-equal? (tensor->list sum) (list n)))
    (check-equal? (~> (tensor '(0 9)) (g:clamp no-double-holds #f) tensor->list)
                  (list no-double-holds no-double-holds))
    (check-equal? (~> (tensor '(3)) (g:pow-tensor-scalar 33) tensor->list) (list (expt 3 33))))

  (test-case "any other real crosses as a double"
    (for ([x '(0.5 1/2)])
      (define sum (g:add-scalar (tensor '(1 2)) x 1))
      (check-equal? (dtype sum) 'float32)
      (check-equal? (tensor->list sum) '(1.5 2.5)))
    (check-equal? (~> (tensor '(1)) (g:add-scalar 2.0 1) dtype) 'float32)
    (check-equal? (~> (tensor '(1.0)) (g:clamp +inf.0 #f) tensor->list) '(+inf.0))
    (check-equal? (~> (tensor '(1.0)) (g:add-scalar +nan.0 1) tensor->list) '(+nan.0)))

  (test-case "a uint8 result wraps, and rsub subtracts before it does"
    (define pixels (tensor '(1 2 3) #:dtype 'uint8))
    (define difference (g:rsub-scalar pixels 2 1))
    (check-equal? (dtype difference) 'uint8)
    (check-equal? (tensor->list difference) '(1 0 255))
    (check-equal? (tensor->list (g:rsub-scalar pixels 2.0 1)) '(1.0 0.0 -1.0)))

  (test-case "an integer outside 64 bits, a boolean and #f are refused before the call, by the op"
    (define t (tensor '(1 2)))
    (for ([v (list (expt 2 63) (sub1 smallest) #t #f 'one)])
      (check-refused "add-scalar" (lambda () (g:add-scalar t v 1)))
      (check-refused "add-scalar" (lambda () (g:add-scalar t 1 v)))
      (check-refused "mul-scalar!" (lambda () (g:mul-scalar! t v))))
    (check-equal? (tensor->list t) '(1 2))
    (for ([v (list (expt 2 63) #t)])
      (check-refused "clamp" (lambda () (g:clamp t v #f)))))

  (test-case "each element of a Scalar list keeps its own exactness"
    (define ts (list (tensor '(1.0)) (tensor '(1.0))))
    (check-equal? (map tensor->list (g:foreach-div-scalarlist! ts '(2 0.5))) '((0.5) (2.0)))
    (check-refused "foreach-div-scalarlist!"
                   (lambda () (g:foreach-div-scalarlist! ts (list 1 (expt 2 63)))))
    (check-refused "foreach-div-scalarlist!" (lambda () (g:foreach-div-scalarlist! ts '(1 #f))))
    (check-equal? (~> (list (tensor '(1)))
                      (g:foreach-mul-scalar! no-double-holds)
                      (map tensor->list _))
                  (list (list no-double-holds))))

  (define integer-dtypes '(int64 uint8))
  (define arithmetic (list + - *))

  (define (as-int32 values)
    (g:sum-dim-intlist (tensor (list values)) '(0) #f 'int32))

  (define (int32-values t)
    (~> (tensor '(0)) (+ t) tensor->list))

  (define (values-of t)
    (list (dtype t) (tensor->list t)))

  (define (random-below n [below 1])
    (if (>= below n)
        0
        (+ (* below (random 65536)) (random-below n (* below 65536)))))

  (define (random-integer dtype)
    (case dtype
      [(uint8) (random 256)]
      [else (+ smallest (modulo (random-below (expt 2 64)) (expt 2 64)))]))

  (define (random-integers dtype)
    (for/list ([_ (in-range 4)]) (random-integer dtype)))

  (define-syntax-parse-rule (with-random-seed seed:expr body:expr ...+)
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed seed)
      body ...))

  (test-case "+ - * pow and clamp keep an integer tensor's dtype under an exact integer"
    (for* ([dt integer-dtypes]
           [s '(0 1 3)]
           [op (list + - * pow
                     (lambda (t s) (clamp t #:min s))
                     (lambda (t s) (clamp t #:max s))
                     (lambda (t s) (+ s t))
                     (lambda (t s) (- s t))
                     (lambda (t s) (* s t)))])
      (check-equal? (~> (tensor '(1 2 3) #:dtype dt) (op s) dtype) dt)))

  (test-case "an int32 result wraps at 32 bits, so it stayed int32"
    (define largest-int32 (sub1 (expt 2 31)))
    (define smallest-int32 (- (expt 2 31)))
    (check-equal? (~> (list largest-int32) as-int32 (+ 1) int32-values) (list smallest-int32))
    (check-equal? (~> (list smallest-int32) as-int32 (- 1) int32-values) (list largest-int32))
    (check-equal? (~> (list largest-int32) as-int32 (- -2 _) int32-values) (list largest-int32))
    (check-equal? (~> '(65536 3) as-int32 (* 65536) int32-values) '(0 196608))
    (check-equal? (~> '(65536 3) as-int32 (pow 2) int32-values) '(0 9))
    (check-equal? (~> (list largest-int32) as-int32 (clamp #:min 0) int32-values)
                  (list largest-int32)))

  (test-case "an exact scalar acts as a tensor of the other operand's dtype, on either side"
    (with-random-seed 60
      (for* ([dt integer-dtypes] [_ (in-range 20)])
        (define t (~> (random-integers dt) (tensor #:dtype dt)))
        (define s (random-integer dt))
        (define s-tensor (tensor s #:dtype dt))
        (for ([op arithmetic])
          (check-equal? (values-of (op t s)) (values-of (op t s-tensor)))
          (check-equal? (values-of (op s t)) (values-of (op s-tensor t)))))))

  (test-case "subtracting an int64 scalar undoes adding it, wrap included"
    (with-random-seed 61
      (for ([_ (in-range 50)])
        (define elements (random-integers 'int64))
        (define s (random-integer 'int64))
        (check-equal? (~> (tensor elements) (+ s) (- s) tensor->list) elements))))

  (test-case "an exact integer past 2^53 reaches the sum unrounded"
    (for ([n (list no-double-holds (- no-double-holds) largest smallest)])
      (check-equal? (~> (tensor 0) (+ n) item) n)
      (check-equal? (~> (tensor 0) (+ n _) item) n)))

  (test-case "an inexact or fractional scalar gives float32, and a float tensor keeps its dtype"
    (for* ([dt integer-dtypes] [s '(2.0 0.5 1/2)] [op arithmetic])
      (define t (tensor '(1 2) #:dtype dt))
      (check-equal? (dtype (op t s)) 'float32)
      (check-equal? (dtype (op s t)) 'float32))
    (for* ([dt '(float16 bfloat16 float32 float64)] [s '(3 -3 2.0 1/2)] [op (list* / pow arithmetic)])
      (check-equal? (~> (tensor '(1.0 2.0) #:dtype dt) (op s) dtype) dt)))

  (test-case "a scalar minus a uint8 tensor subtracts before it wraps"
    (define pixels (tensor '(1 2 3) #:dtype 'uint8))
    (check-equal? (values-of (- 2.0 pixels)) '(float32 (1.0 0.0 -1.0)))
    (check-equal? (values-of (- 2 pixels)) '(uint8 (1 0 255))))

  (test-case "a scalar over an int64 tensor is a float quotient"
    (define t (tensor '(1 -2 3 7)))
    (for ([s '(1 6 -5 0)])
      (define quotient (/ s t))
      (check-equal? (dtype quotient) 'float32)
      (check-within (tensor->list quotient) (~> (tensor s) (/ t) tensor->list) 1e-6))
    (check-equal? (tensor->list (/ t)) (tensor->list (/ 1 t))))

  (test-case "an exact integer outside 64 bits is refused, and blames the caller"
    (define blames-this-test? (blames-caller? "scalar-test"))
    (define (floats) (tensor '(1.0 2.0)))
    (define ints (tensor '(1 2)))
    (define rows (tensor '(0)))
    (define mask (to-dtype (tensor '(1 0)) 'bool))
    (for ([too-big (list (expt 2 63) (sub1 smallest))])
      (for ([op (list add sub mul div eq ne lt le gt ge pow)])
        (check-exn blames-this-test? (lambda () (op ints too-big))))
      (for ([op (list add sub mul div)])
        (check-exn blames-this-test? (lambda () (op too-big ints))))
      (for ([call (list (lambda () (clamp ints #:min too-big))
                        (lambda () (clamp ints #:max too-big))
                        (lambda () (masked-fill ints mask too-big))
                        (lambda () (where mask ints too-big))
                        (lambda () (where mask too-big ints))
                        (lambda () (where mask too-big 1))
                        (lambda () (index-add! (floats) 0 rows (tensor '(1.0)) #:alpha too-big))
                        (lambda () (index-fill! (floats) 0 rows too-big))
                        (lambda () (scatter! (tensor '(1 2)) 0 rows too-big))
                        (lambda () (masked-fill! (floats) mask too-big))
                        (lambda () (tensor-ref! (tensor '(1 2)) too-big 0))
                        (lambda () (tensor-ref! (tensor '(1 2)) too-big mask))
                        (lambda () (sub! (floats) (floats) #:alpha too-big))
                        (lambda () (mul! (floats) too-big))
                        (lambda () (addcmul! (floats) (floats) (floats) #:value too-big))
                        (lambda () (addcdiv! (floats) (floats) (floats) #:value too-big))
                        (lambda () (leaky-relu (floats) #:negative-slope too-big)))])
        (check-exn blames-this-test? call))
      (for ([write! (list (lambda (t) (scatter! t 0 rows too-big))
                          (lambda (t) (tensor-ref! t too-big 0))
                          (lambda (t) (tensor-ref! t too-big mask)))])
        (define t (floats))
        (write! t)
        (check-equal? (tensor->list t) (list (real->double-flonum too-big) 2.0)))))

  (test-case "the operators carry no contract, name themselves and offer a tensor"
    (define t (tensor '(1 2)))
    (for ([op (list + - * / < <= > >=)]
          [name '("add" "sub" "mul" "div" "<" "<=" ">" ">=")])
      (for* ([wrong (list (expt 2 63) (expt 2 64) #t "a")]
             [call (list (lambda () (op t wrong)) (lambda () (op wrong t)))])
        (check-refused name call)
        (check-exn #rx"expected: \\(or/c tensor[?] int64-or-other-real\\)" call)
        (check-exn (lambda (e) (not (regexp-match? #rx"blaming" (exn-message e)))) call))))

  (test-case "a contracted op's message says what a scalar may be"
    (check-exn #rx"int64-or-other-real" (lambda () (pow (tensor '(1 4)) "a")))
    (check-equal? (~> (tensor '(1 4)) (pow 1/2) tensor->list) '(1.0 2.0)))

  (test-case "gradients through exact scalars"
    (for ([f (list (lambda (x) (* x 3))
                   (lambda (x) (pow x 2))
                   (lambda (x) (- 2 x))
                   (lambda (x) (/ 2 x)))])
      (check-true (gradcheck f (list (tensor '(0.5 -1.5 2.0) #:dtype 'float64))))))

  (test-case "the results of 10^5 scalar additions are released"
    (define t (tensor (build-list 256 values)))
    (define (cpu-bytes)
      (reclaim-native-memory!)
      (cond
        [(assoc (cpu-device) (native-memory-use)) => cdr]
        [else 0]))
    (define baseline (cpu-bytes))
    (for ([_ (in-range 100000)])
      (+ t 1))
    (check-true (< (- (cpu-bytes) baseline) (* 64 1024)))))
