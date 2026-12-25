#lang racket/base

(module+ test
  (require rackunit
           (prefix-in g:
                      (only-in "../generated.rkt"
                               add-scalar clamp foreach-div-scalarlist! foreach-mul-scalar!
                               mul-scalar! pow-tensor-scalar rsub-scalar sum-dim-intlist))
           (only-in "../main.rkt"
                    * + - / add addcdiv! addcmul! clamp cpu-device div dtype eq ge gt index-add!
                    index-fill! item le leaky-relu lt masked-fill masked-fill! mul mul!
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
    (check-equal? (tensor->list (g:clamp (tensor '(0 9)) no-double-holds #f))
                  (list no-double-holds no-double-holds))
    (check-equal? (tensor->list (g:pow-tensor-scalar (tensor '(3)) 33)) (list (expt 3 33))))

  (test-case "any other real crosses as a double"
    (for ([x '(0.5 1/2)])
      (define sum (g:add-scalar (tensor '(1 2)) x 1))
      (check-equal? (dtype sum) 'float32)
      (check-equal? (tensor->list sum) '(1.5 2.5)))
    (check-equal? (dtype (g:add-scalar (tensor '(1)) 2.0 1)) 'float32)
    (check-equal? (tensor->list (g:clamp (tensor '(1.0)) +inf.0 #f)) '(+inf.0))
    (check-equal? (tensor->list (g:add-scalar (tensor '(1.0)) +nan.0 1)) '(+nan.0)))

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
    (check-equal? (map tensor->list (g:foreach-mul-scalar! (list (tensor '(1))) no-double-holds))
                  (list (list no-double-holds))))

  (define integer-dtypes '(int64 uint8))
  (define arithmetic (list + - *))

  (define (as-int32 values)
    (g:sum-dim-intlist (tensor (list values)) '(0) #f 'int32))

  (define (int32-values t)
    (tensor->list (+ (tensor '(0)) t)))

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

  (define-syntax-rule (with-random-seed seed body ...)
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed seed)
      body ...))

  (test-case "S1: + - * pow and clamp keep an integer tensor's dtype under an exact integer"
    (for* ([dt integer-dtypes]
           [s '(0 1 3)]
           [op (list + - * pow
                     (lambda (t s) (clamp t #:min s))
                     (lambda (t s) (clamp t #:max s))
                     (lambda (t s) (+ s t))
                     (lambda (t s) (- s t))
                     (lambda (t s) (* s t)))])
      (check-equal? (dtype (op (tensor '(1 2 3) #:dtype dt) s)) dt)))

  (test-case "S1: an int32 result wraps at 32 bits, so it stayed int32"
    (define largest-int32 (sub1 (expt 2 31)))
    (define smallest-int32 (- (expt 2 31)))
    (check-equal? (int32-values (+ (as-int32 (list largest-int32)) 1)) (list smallest-int32))
    (check-equal? (int32-values (- (as-int32 (list smallest-int32)) 1)) (list largest-int32))
    (check-equal? (int32-values (- -2 (as-int32 (list largest-int32)))) (list largest-int32))
    (check-equal? (int32-values (* (as-int32 '(65536 3)) 65536)) '(0 196608))
    (check-equal? (int32-values (pow (as-int32 '(65536 3)) 2)) '(0 9))
    (check-equal? (int32-values (clamp (as-int32 (list largest-int32)) #:min 0))
                  (list largest-int32)))

  (test-case "S2: an exact scalar acts as a tensor of the other operand's dtype, on either side"
    (with-random-seed 60
      (for* ([dt integer-dtypes] [_ (in-range 20)])
        (define t (tensor (for/list ([_ (in-range 4)]) (random-integer dt)) #:dtype dt))
        (define s (random-integer dt))
        (define s-tensor (tensor s #:dtype dt))
        (for ([op arithmetic])
          (check-equal? (values-of (op t s)) (values-of (op t s-tensor)))
          (check-equal? (values-of (op s t)) (values-of (op s-tensor t)))))))

  (test-case "S3: subtracting an int64 scalar undoes adding it, wrap included"
    (with-random-seed 61
      (for ([_ (in-range 50)])
        (define elements (for/list ([_ (in-range 4)]) (random-integer 'int64)))
        (define s (random-integer 'int64))
        (check-equal? (tensor->list (- (+ (tensor elements) s) s)) elements))))

  (test-case "S4: an exact integer past 2^53 reaches the sum unrounded"
    (for ([n (list no-double-holds (- no-double-holds) largest smallest)])
      (check-equal? (item (+ (tensor 0) n)) n)
      (check-equal? (item (+ n (tensor 0))) n)))

  (test-case "S5: an inexact or fractional scalar gives float32, and a float tensor keeps its dtype"
    (for* ([dt integer-dtypes] [s '(2.0 0.5 1/2)] [op arithmetic])
      (define t (tensor '(1 2) #:dtype dt))
      (check-equal? (dtype (op t s)) 'float32)
      (check-equal? (dtype (op s t)) 'float32))
    (for* ([dt '(float16 bfloat16 float32 float64)] [s '(3 -3 2.0 1/2)] [op (list* / pow arithmetic)])
      (check-equal? (dtype (op (tensor '(1.0 2.0) #:dtype dt) s)) dt)))

  (test-case "S8: a scalar minus a uint8 tensor subtracts before it wraps"
    (define pixels (tensor '(1 2 3) #:dtype 'uint8))
    (check-equal? (values-of (- 2.0 pixels)) '(float32 (1.0 0.0 -1.0)))
    (check-equal? (values-of (- 2 pixels)) '(uint8 (1 0 255))))

  (test-case "S9: a scalar over an int64 tensor is a float quotient"
    (define t (tensor '(1 -2 3 7)))
    (for ([s '(1 6 -5 0)])
      (define quotient (/ s t))
      (check-equal? (dtype quotient) 'float32)
      (check-within (tensor->list quotient) (tensor->list (/ (tensor s) t)) 1e-6))
    (check-equal? (tensor->list (/ t)) (tensor->list (/ 1 t))))

  (test-case "S10: an exact integer outside 64 bits is refused, and blames the caller"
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
                        (lambda () (scatter! (floats) 0 rows too-big))
                        (lambda () (masked-fill! (floats) mask too-big))
                        (lambda () (tensor-ref! (floats) too-big 0))
                        (lambda () (tensor-ref! (floats) too-big mask))
                        (lambda () (sub! (floats) (floats) too-big))
                        (lambda () (mul! (floats) too-big))
                        (lambda () (addcmul! (floats) (floats) (floats) too-big))
                        (lambda () (addcdiv! (floats) (floats) (floats) too-big))
                        (lambda () (leaky-relu (floats) #:negative-slope too-big)))])
        (check-exn blames-this-test? call))))

  (test-case "S10: + - * and / carry no contract, and name the op themselves"
    (define t (tensor '(1 2)))
    (for ([op (list + - * /)] [name '("add" "sub" "mul" "div")])
      (for ([wrong (list (expt 2 63) #t)])
        (check-refused name (lambda () (op t wrong)))
        (check-refused name (lambda () (op wrong t))))))

  (test-case "S11: gradients through exact scalars"
    (for ([f (list (lambda (x) (* x 3))
                   (lambda (x) (pow x 2))
                   (lambda (x) (- 2 x))
                   (lambda (x) (/ 2 x)))])
      (check-true (gradcheck f (list (tensor '(0.5 -1.5 2.0) #:dtype 'float64))))))

  (test-case "S12: the results of 10^5 scalar additions are released"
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
