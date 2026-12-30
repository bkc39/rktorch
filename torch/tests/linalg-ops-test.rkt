#lang racket/base

(module+ test
  (require (only-in racket/list last make-list)
           (only-in racket/math nan?)
           (only-in racket/string string-append*)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" check-refusals refused-by?)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" check-contents contents integers)
           (only-in "private/within.rkt" bounded-test))

  (define (doubles rows)
    (tensor rows #:dtype 'float64))

  (define (check-close got want [tolerance 1e-10])
    (check-equal? (list (dtype got) (shape got)) (list (dtype want) (shape want)))
    (check-within (tensor->list got) (tensor->list want) tolerance))

  (define (identity n)
    (eye n #:dtype 'float64))

  (define (identity-like t)
    (+ (zeros-like t) (~> (shape t) last identity)))

  (define (rows->columns t)
    (transpose t -2 -1))

  (define small (doubles '((2.0 1.0) (1.0 3.0))))
  (define dense (doubles '((4.0 1.0 -2.0) (0.5 3.0 1.0) (1.0 -1.0 5.0))))
  (define batch
    (doubles '(((2.0 1.0) (1.0 3.0)) ((1.0 -2.0) (0.5 4.0)) ((-3.0 0.0) (1.0 1.0)))))

  (test-case "law 1: a batch of products is the product of each pair"
    (for* ([n (in-list '(0 1 3))] [k (in-list '(0 2))])
      (define a (integers n 2 k))
      (define b (integers n k 3))
      (define products (bmm a b))
      (check-equal? (shape products) (list n 2 3))
      (for ([i (in-range n)])
        (check-equal? (contents (ref products i)) (contents (@ (ref a i) (ref b i))))))
    (check-contents (bmm (integers 2 2 3) (integers 2 3 2))
                    '(int64 (2 2 2) (10 13 28 40 172 193 244 274))))

  (test-case "law 2: the outer product is a column by a row"
    (define a (integers 4))
    (define b (tensor '(3 -1 2)))
    (check-equal? (contents (outer a b)) (contents (@ (reshape a -1 1) (reshape b 1 -1))))
    (check-equal? (contents (T (outer a b))) (contents (outer b a)))
    (check-contents (outer (tensor '(1 2)) (tensor '(1 2 3))) '(int64 (2 3) (1 2 3 2 4 6)))
    (check-contents (outer (tensor '(1 2)) (tensor '(0.5))) '(float32 (2 1) (0.5 1.0))))

  (test-case "law 3: the cross product is antisymmetric and orthogonal to its factors"
    (define a (tensor '((1 2 3) (0 -1 4))))
    (define b (tensor '((4 5 6) (2 2 -7))))
    (check-equal? (contents (linalg-cross a b)) (contents (- (linalg-cross b a))))
    (check-equal? (tensor->list (sum (* a (linalg-cross a b)) 1)) '(0 0))
    (check-contents (linalg-cross (tensor '(1 2 3)) (tensor '(4 5 6))) '(int64 (3) (-3 6 -3)))
    (check-equal? (contents (linalg-cross (tensor '((1 2 3))) b))
                  (contents (linalg-cross (tensor '((1 2 3) (1 2 3))) b)))
    (check-equal? (contents (T (linalg-cross (T a) (T b) 0))) (contents (linalg-cross a b))))

  (test-case "law 4: the determinant"
    (check-contents (linalg-det small) '(float64 () (5.0)))
    (check-contents (linalg-det (identity 3)) '(float64 () (1.0)))
    (check-contents (linalg-det (zeros 0 0)) '(float32 () (1.0)))
    (check-contents (linalg-det (doubles '((1.0 3.0) (2.0 1.0)))) '(float64 () (-5.0)))
    (check-contents (linalg-det batch) '(float64 (3) (5.0 5.0 -3.0)))
    (define other (doubles '((1.0 2.0 0.0) (-1.0 0.5 3.0) (2.0 2.0 1.0))))
    (check-close (linalg-det (T dense)) (linalg-det dense))
    (check-close (linalg-det (@ dense other)) (* (linalg-det dense) (linalg-det other))))

  (test-case "law 5: a matrix by its inverse is the identity"
    (for ([a (in-list (list small dense batch))])
      (check-close (@ a (linalg-inv a)) (identity-like a) 1e-12))
    (check-contents (linalg-inv small) '(float64 (2 2) (0.6 -0.2 -0.2 0.4))))

  (define (solves a b #:left? [left? #t])
    (define x (linalg-solve a b #:left? left?))
    (check-close (if left? (@ a x) (@ x a)) b))

  (test-case "law 6: a solution satisfies its equations"
    (define matrix (doubles '((1.0 0.0 -2.0) (3.0 1.0 0.5))))
    (solves small (doubles '(1.0 2.0)))
    (solves small matrix)
    (solves batch (stack (list matrix matrix (* 2 matrix))))
    (solves small (T matrix) #:left? #f)
    (solves batch (stack (list (T matrix) (* 3 (T matrix)) (T matrix))) #:left? #f)
    (define vectors (doubles '((1.0 2.0) (0.0 -1.0) (4.0 4.0))))
    (define x (linalg-solve batch vectors))
    (check-close (squeeze (@ batch (unsqueeze x 2)) 2) vectors)
    (check-close (@ batch (linalg-solve batch matrix)) (stack (list matrix matrix matrix)))
    (check-contents (linalg-solve small (doubles '(1.0 2.0))) '(float64 (2) (0.2 0.6))))

  (test-case "law 7: b is a batch of vectors when its shape is a's without the last dim"
    (define (solution-shape . dims)
      (shape (linalg-solve batch (ones dims #:dtype 'float64))))
    (check-equal? (solution-shape 2) '(3 2))
    (check-equal? (solution-shape 3 2) '(3 2))
    (check-equal? (solution-shape 2 4) '(3 2 4)))

  (define (rebuilt a)
    (define-values (u s vh) (linalg-svd a #:full-matrices? #f))
    (@ (* u (unsqueeze s -2)) vh))

  (test-case "law 8: the singular value decomposition rebuilds its matrix"
    (define wide (doubles '((3.0 1.0 1.0) (-1.0 3.0 1.0))))
    (for ([a (in-list (list small dense wide (T wide) batch))])
      (define-values (u s vh) (linalg-svd a #:full-matrices? #f))
      (check-close (rebuilt a) a)
      (for ([gram (in-list (list (@ (rows->columns u) u) (@ vh (rows->columns vh))))])
        (check-close gram (identity-like gram)))
      (define-values (descending _) (sort s #:descending? #t))
      (check-equal? (contents s) (contents descending))
      (check-equal? (item (all (>= s 0))) 1.0))
    (define (shapes full?)
      (define-values (u s vh) (linalg-svd wide #:full-matrices? full?))
      (map shape (list u s vh)))
    (check-equal? (shapes #t) '((2 2) (2) (3 3)))
    (check-equal? (shapes #f) '((2 2) (2) (2 3)))
    (define-values (_u singular _vh) (linalg-svd (doubles '((3.0 0.0) (0.0 2.0) (0.0 0.0)))))
    (check-contents singular '(float64 (2) (3.0 2.0))))

  (test-case "law 9: einsum is its definition"
    (define m (tensor '((1 2 3) (4 5 6))))
    (define n (tensor '((1 0) (-1 2) (3 1))))
    (define square (tensor '((1 2) (3 4))))
    (define-values (a b) (values (integers 2 2 3) (integers 2 3 2)))
    (define (same? got want)
      (check-equal? (contents got) (contents want)))
    (same? (einsum "ij,jk->ik" m n) (@ m n))
    (same? (einsum "ii" square) (tensor 5))
    (same? (einsum "ij->ji" m) (T m))
    (same? (einsum "ij->" m) (sum m))
    (same? (einsum "i,j" (tensor '(1 2)) (tensor '(3 4 5)))
           (outer (tensor '(1 2)) (tensor '(3 4 5))))
    (same? (einsum "bij,bjk->bik" a b) (bmm a b))
    (same? (einsum "...ij->...ji" a) (transpose a 1 2))
    (same? (einsum "ba" m) (T m))
    (same? (einsum "aB" m) (T m))
    (same? (einsum "i,i->i" (tensor '(2)) (tensor '(1 2 3))) (tensor '(2 4 6)))
    (same? (einsum "" (tensor 3)) (tensor 3)))

  (test-case "einsum promotes dtypes, except in a product that is summed"
    (define whole (tensor '((1 2 3) (4 5 6))))
    (define halves (tensor '(0.5 1.0 2.0)))
    (check-contents (einsum "ij,j->ij" whole halves) '(float32 (2 3) (0.5 2.0 6.0 2.0 5.0 12.0)))
    (check-contents (einsum "ij,j->j" whole halves) '(float32 (3) (2.5 7.0 18.0)))
    (check-contents (einsum "...,...->..." halves (tensor '(2 4 6))) '(float32 (3) (1.0 4.0 12.0)))
    (check-contents (einsum "ij,j" (tensor '((2))) (tensor '(0.5))) '(float32 (1) (1.0)))
    (check-equal? (shape (einsum "ij,j->i" (ones 0 3) (tensor '(1 2 3)))) '(0))
    (check-contents (einsum "ij,j->" (tensor '((1 2) (3 4)) #:dtype 'uint8) (tensor '(3 4)))
                    '(int64 () (36))))

  (test-case "law 10: the operands may be one list, and spaces do not count"
    (define m (integers 2 3))
    (define v (tensor '(1 0 2)))
    (define product (contents (einsum "ij,j->i" m v)))
    (check-equal? (contents (einsum "ij,j->i" (list m v))) product)
    (check-equal? (contents (einsum " i j , j -> i " m v)) product))

  (define refusals
    (let ([m (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0)))]
          [v (tensor '(1.0 2.0))]
          [square (tensor '((1.0 2.0) (3.0 4.0)))])
      `((bmm ,(lambda () (bmm m m)) ,(lambda () (bmm (ones 2 2 2) (ones 1 2 2)))
             ,(lambda () (bmm (ones 1 3 2) (ones 1 3 2)))
             ,(lambda () (bmm (ones 1 2 2) (integers 1 2 2))))
        (outer ,(lambda () (outer m v)) ,(lambda () (outer v (tensor 1.0))))
        (linalg-cross ,(lambda () (linalg-cross v v))
                      ,(lambda () (linalg-cross m (tensor '(1.0 2.0 3.0))))
                      ,(lambda () (linalg-cross m m 5))
                      ,(lambda () (linalg-cross m m 0))
                      ,(lambda () (linalg-cross (tensor 1.0) (tensor 1.0)))
                      ,(lambda () (linalg-cross m (integers 2 3))))
        (linalg-det ,(lambda () (linalg-det m)) ,(lambda () (linalg-det v))
                    ,(lambda () (linalg-det (integers 2 2)))
                    ,(lambda () (linalg-det (to square 'float16))))
        (linalg-inv ,(lambda () (linalg-inv m)) ,(lambda () (linalg-inv v))
                    ,(lambda () (linalg-inv (integers 2 2)))
                    ,(lambda () (linalg-inv (to square 'float16))))
        (linalg-solve ,(lambda () (linalg-solve square (tensor '(1.0 2.0 3.0))))
                      ,(lambda () (linalg-solve small v))
                      ,(lambda () (linalg-solve square v #:left? #f))
                      ,(lambda () (linalg-solve square (tensor 1.0)))
                      ,(lambda () (linalg-solve square m #:left? #f)))
        (linalg-svd ,(lambda () (linalg-svd v)) ,(lambda () (linalg-svd (integers 2 2))))
        (einsum ,(lambda () (einsum "i")) ,(lambda () (einsum "ij,j" m))
                ,(lambda () (einsum "ij" v)) ,(lambda () (einsum "...ij" v))
                ,(lambda () (einsum "ii" m))
                ,(lambda () (einsum "ii" (ones 1 3)))
                ,(lambda () (einsum "ij,j" m v))
                ,(lambda () (einsum "ij,j" square (tensor '(1 2))))
                ,(lambda () (einsum "...j,...j->j" square (integers 2 2)))
                ,(lambda () (einsum "...i,i" (ones 2 1 2) (tensor '(1 2))))
                ,(lambda () (einsum "...i,...i" (ones 2 2) (ones 3 2)))
                ,(lambda () (einsum 'ij m))))))

  (test-case "law 43: what an op cannot take is refused, blaming the caller"
    (check-refusals "linalg-ops-test" refusals))

  (define ((libtorch-error? rx) e)
    (and (exn:fail? e) (not (exn:fail:contract? e)) (regexp-match? rx (exn-message e))))

  (test-case "a singular matrix and the text of an equation are libtorch's to refuse"
    (define singular (tensor '((1.0 1.0) (1.0 1.0))))
    (check-exn (libtorch-error? #rx"singular") (lambda () (linalg-inv singular)))
    (check-exn (libtorch-error? #rx"singular")
               (lambda () (linalg-solve singular (tensor '(1.0 2.0)))))
    (check-exn (libtorch-error? #rx"einsum") (lambda () (einsum "i.j" (ones 2 2))))
    (check-contents (linalg-det singular) '(float32 () (0.0))))

  (define (check-refused who thunk)
    (check-exn (refused-by? "linalg-ops-test" who) thunk))

  (test-case "three operands are libtorch's to refuse"
    (define whole (tensor '((1 2) (3 4))))
    (check-exn (libtorch-error? #rx"expected scalar type")
               (lambda () (einsum "ij,j,i" whole (tensor '(1.0 2.0)) (tensor '(1 1)))))
    (check-contents (einsum "i,i,i->i" (tensor '(1 2)) (tensor '(0.5 1.5)) (tensor '(2 2)))
                    '(float32 (2) (1.0 6.0))))

  (test-case "under autocast float dtypes other than float64 meet"
    (define-values (single half double)
      (apply values (for/list ([d (in-list '(float32 bfloat16 float64))])
                      (+ (eye 2 #:dtype d) 1))))
    (define (batched t) (unsqueeze t 0))
    (check-refused "bmm" (lambda () (bmm (batched single) (batched half))))
    (check-refused "linalg-solve" (lambda () (linalg-solve single half)))
    (with-autocast #:device 'cpu
      (check-equal? (dtype (bmm (batched single) (batched half))) 'bfloat16)
      (check-equal? (dtype (linalg-solve single half)) 'float32)
      (check-equal? (dtype (einsum "ij,jk->ik" single half)) 'bfloat16)
      (check-equal? (dtype (bmm (batched double) (batched double))) 'float64)
      (check-equal? (dtype (linalg-solve double double)) 'float64)
      (check-refused "bmm" (lambda () (bmm (batched single) (batched double))))
      (check-refused "bmm" (lambda () (bmm (batched half) (integers 1 2 2))))
      (check-refused "linalg-solve" (lambda () (linalg-solve single double)))
      (check-refused "linalg-solve" (lambda () (linalg-solve double half)))
      (check-refused "einsum" (lambda () (einsum "ij,jk->ik" single double)))
      (check-refused "linalg-cross"
                     (lambda () (linalg-cross (ones 3) (ones 3 #:dtype 'bfloat16))))))

  (test-case "under the CPU's autocast linear algebra casts a half to float32"
    (define m (+ (eye 2) 1))
    (for ([half (in-list '(float16 bfloat16))])
      (define h (to m half))
      (with-autocast #:device 'cpu
        (check-equal? (contents (linalg-inv h)) (contents (linalg-inv m)))
        (check-equal? (contents (linalg-solve h h)) (contents (linalg-solve m m)))
        (define-values (_u s _vh) (linalg-svd h))
        (define-values (_u32 s32 _vh32) (linalg-svd m))
        (check-equal? (contents s) (contents s32))
        (check-equal? (dtype (linalg-inv (@ m m))) 'float32)
        (check-refused "linalg-det" (lambda () (linalg-det h)))
        (check-refused "linalg-inv" (lambda () (linalg-inv (integers 2 2)))))
      (check-refused "linalg-inv" (lambda () (linalg-inv h)))
      (check-refused "linalg-solve" (lambda () (linalg-solve h h)))
      (check-refused "linalg-svd" (lambda () (linalg-svd h)))))

  (bounded-test "an equation is read in time linear in its length"
    (define (refused equation)
      (check-exn (libtorch-error? #rx"einsum") (lambda () (einsum equation (ones 2)))))
    (for ([blank (in-list '(" " "a" " a"))] [end (in-list '("i!" "i..!" "...i!"))])
      (define blanks (string-append* (make-list 200000 blank)))
      (refused (string-append blanks end))))

  (test-case "law 44: gradients agree with finite differences"
    (define v (doubles '(0.3 -0.7 1.1)))
    (define w (doubles '(1.3 0.4 -0.2)))
    (define left (/ (- (integers 2 2 3) (doubles 5.0)) 7))
    (define right (/ (+ (integers 2 3 2) (doubles 1.0)) 5))
    (define (singular-values a)
      (define-values (_u s _vh) (linalg-svd a))
      s)
    (check-true (gradcheck bmm (list left right)))
    (check-true (gradcheck outer (list v w)))
    (check-true (gradcheck linalg-cross (list v w)))
    (check-true (gradcheck linalg-det (list dense)))
    (check-true (gradcheck linalg-inv (list dense)))
    (check-true (gradcheck linalg-solve (list dense v)))
    (check-true (gradcheck (lambda (a b) (linalg-solve a b #:left? #f))
                           (list dense (unsqueeze w 0))))
    (check-true (gradcheck singular-values (list dense)))
    (check-true (gradcheck rebuilt (list dense)))
    (check-true (gradcheck (lambda (a b) (einsum "bij,bjk->ik" a b)) (list left right)))
    (check-true (gradcheck (lambda (a) (einsum "ii->i" a)) (list dense))))

  (test-case "the gradient of a vector of singular values that are equal is no number"
    (define a (requires-grad! (identity 2)))
    (define-values (u _s _vh) (linalg-svd a))
    (~> u sum backward!)
    (check-true (ormap nan? (tensor->list (grad a)))))

  (define calls
    (list (lambda (x) (bmm (unsqueeze x 0) (unsqueeze x 0)))
          (lambda (x) (outer (ref x 0) (ref x 1)))
          (lambda (x) (linalg-cross (narrow x 1 0 3) (narrow x 1 1 3)))
          linalg-det
          linalg-inv
          (lambda (x) (linalg-solve x x))
          (lambda (x) (call-with-values (lambda () (linalg-svd x)) list))
          (lambda (x) (einsum "ij,jk,k" x x (ref x 0)))
          (lambda (x) (einsum "ij->ji" (list x)))
          (lambda (x) (check-exn #rx"singular" (lambda () (linalg-inv (* 0 x)))))))

  (for ([(f position) (in-indexed calls)])
    (bounded-test (format "law 46: a thousand calls leave nothing, case ~a" position)
      (define x (+ (eye 4) 1))
      (check-nothing-stays 1000 65536 (lambda () (f x)))))

  ;; racket's own blame report keeps a few hundred bytes for each violation
  (bounded-test "law 46: a hundred refused calls leave no tensor"
    (define x (eye 4))
    (check-nothing-stays 100 65536
                         (lambda () (check-exn exn:fail:contract? (lambda () (bmm x x)))))))
