#lang racket/base

(module+ test
  (require (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" contents integers)
           (only-in "private/within.rkt" bounded-test))

  (define shapes '((5) (2 3 4) (1 6)))

  (define (each-dim f)
    (for* ([dims (in-list shapes)]
           [rank (in-value (length dims))]
           [dim (in-range (- rank) rank)])
      (define t (apply integers dims))
      (with-check-info (['shape dims] ['dim dim])
        (f t dim (list-ref dims (if (negative? dim) (+ dim rank) dim))))))

  (define (check-same got want)
    (check-equal? (contents got) (contents want)))

  (test-case "S1: the pieces join back into the tensor"
    (each-dim
     (lambda (t dim n)
       (for ([size (in-list (list 1 2 n (add1 n)))])
         (check-same (cat (split t size dim) dim) t)
         (check-same (cat (chunk t size dim) dim) t))
       (for ([sizes (in-list (list (list n) (list 0 1 (sub1 n))))])
         (check-same (cat (split t sizes dim) dim) t)
         (check-same (cat (split-with-sizes t sizes dim) dim) t))
       (check-same (stack (unbind t dim) dim) t))))

  (define (lengths pieces)
    (map (lambda (piece) (numel piece)) pieces))

  (test-case "S2: the lengths of the pieces"
    (check-equal? (lengths (split (arange 5) 2)) '(2 2 1))
    (check-equal? (lengths (split (arange 5) 9)) '(5))
    (check-equal? (lengths (split (arange 5) '(1 4))) '(1 4))
    (check-equal? (lengths (split-with-sizes (arange 5) '(3 0 2))) '(3 0 2))
    (check-equal? (lengths (chunk (arange 6) 4)) '(2 2 2))
    (check-equal? (lengths (chunk (arange 7) 10)) (make-list 7 1))
    (check-equal? (map shape (chunk (zeros 0 2) 3)) (make-list 3 '(0 2)))
    (check-equal? (map shape (split (zeros 0 2) 0)) '((0 2)))
    (check-equal? (unbind (zeros 0 3)) '())
    (check-equal? (map contents (unbind (tensor '((1 2) (3 4))) 1))
                  '((int64 (2) (1 3)) (int64 (2) (2 4))))
    (check-equal? (map contents (unbind (tensor '(7 8)))) '((int64 () (7)) (int64 () (8)))))

  (test-case "S3: diag builds a matrix from a vector, and reads the vector back"
    (define v (tensor '(5 6 7)))
    (for ([k (in-range -2 3)])
      (define matrix (diag v k))
      (check-equal? (shape matrix) (list (+ 3 (abs k)) (+ 3 (abs k))))
      (check-same (diag matrix k) v)
      (check-equal? (item (sum matrix)) 18))
    (check-equal? (contents (diag (tensor '(1 2)))) '(int64 (2 2) (1 0 0 2)))
    (check-equal? (contents (diag (integers 2 3) 1)) '(int64 (2) (1 5)))
    (check-equal? (contents (diag (integers 2 3) -1)) '(int64 (1) (3)))
    (check-equal? (contents (diag (integers 2 3) 9)) '(int64 (0) ())))

  (define (copies t count dim)
    (cat (make-list count t) dim))

  (test-case "S4: repeat is cat of copies along each axis"
    (define t (integers 2 3))
    (for* ([a (in-range 1 3)] [b (in-range 1 4)] [lead (in-range 1 3)])
      (define tiled (copies (copies t b 1) a 0))
      (check-same (repeat t a b) tiled)
      (check-same (repeat t (list a b)) tiled)
      (check-same (repeat t lead a b) (stack (make-list lead tiled))))
    (check-equal? (contents (repeat (tensor '(1 2)) 2 3))
                  '(int64 (2 6) (1 2 1 2 1 2 1 2 1 2 1 2)))
    (check-equal? (shape (repeat t 0 1)) '(0 3))
    (check-equal? (contents (repeat (tensor 4) 2)) '(int64 (2) (4 4))))

  (test-case "S5: repeat-interleave picks each index in a row"
    (each-dim
     (lambda (t dim n)
       (for ([times (in-range 3)])
         (define picks
           (tensor (for*/list ([i (in-range n)] [_ (in-range times)]) i) #:dtype 'int64))
         (define want (index-select t dim picks))
         (check-same (repeat-interleave t times dim) want)
         (for ([counts (in-list (list (full times n) (full times 1) (tensor times)))])
           (check-same (repeat-interleave t counts dim) want))
         (check-same (repeat-interleave t times)
                     (repeat-interleave (reshape t -1) times 0)))))
    (for ([d (in-list '(uint8 int8 int16 int32 int64))])
      (check-equal? (contents (repeat-interleave (tensor '((1 2) (3 4)))
                                                 (tensor '(1 2) #:dtype d) 0))
                    '(int64 (3 2) (1 2 3 4 3 4))))
    (check-equal? (contents (repeat-interleave (tensor '(1 2)) 2)) '(int64 (4) (1 1 2 2)))
    (check-equal? (contents (repeat-interleave (tensor 7) 2)) '(int64 (2) (7 7))))

  (test-case "S6: expand stretches as adding zeros of the size does"
    (define t (integers 2 1 3))
    (for ([sizes (in-list '((2 1 3) (2 4 3) (5 2 4 3) (2 0 3)))])
      (define want (+ t (zeros sizes #:dtype 'int64)))
      (check-same (apply expand t sizes) want)
      (check-same (expand t sizes) want))
    (check-same (expand t -1 4 -1) (expand t 2 4 3))
    (check-equal? (item (sum (expand t 4 -1 -1 -1))) (* 4 (item (sum t))))
    (check-equal? (contents (expand (tensor '((1) (2))) -1 3)) '(int64 (2 3) (1 1 1 2 2 2)))
    (check-equal? (contents (expand (tensor 5) 2)) '(int64 (2) (5 5)))
    (check-equal? (numel (expand (ones 1) (expt 2 61))) (expt 2 61)))

  (test-case "S7: a grid holds its vector's coordinate at every point"
    (define x (tensor '(10 11)))
    (define y (tensor '(20 21 22)))
    (match-define (list rows columns) (meshgrid x y))
    (for* ([i (in-range 2)] [j (in-range 3)])
      (check-equal? (ref rows i j) (ref x i))
      (check-equal? (ref columns i j) (ref y j)))
    (define z (tensor '(0 1 2 3)))
    (for ([grid (in-list (meshgrid x y z))]
          [swapped (in-list (meshgrid (list x y z) #:indexing 'xy))])
      (check-same swapped (transpose grid 0 1)))
    (check-equal? (map contents (meshgrid (arange 2) (arange 3)))
                  '((int64 (2 3) (0 0 0 1 1 1)) (int64 (2 3) (0 1 2 0 1 2))))
    (check-equal? (map contents (meshgrid (arange 2) (tensor 9) #:indexing 'xy))
                  '((int64 (1 2) (0 1)) (int64 (1 2) (9 9)))))

  (define (survives-fill? op)
    (define t (integers 2 3))
    (for ([result (in-list (op t))])
      (fill! result -1))
    (equal? (contents t) (contents (integers 2 3))))

  (test-case "S8: diag, repeat, repeat-interleave and clone copy; the pieces are views"
    (define ((alone f) t)
      (list (f t)))
    (for ([copy (in-list (list diag clone
                               (lambda (t) (repeat t 1 1))
                               (lambda (t) (repeat-interleave t 1 0))
                               (lambda (t) (~> t (reshape 6) diag))))])
      (check-true (survives-fill? (alone copy))))
    (for ([pieces (in-list (list (lambda (t) (split t 1))
                                 (lambda (t) (split t '(1 1)))
                                 (lambda (t) (split-with-sizes t '(1 1)))
                                 (lambda (t) (chunk t 2))
                                 unbind))])
      (check-false (survives-fill? pieces)))
    (define t (arange 3))
    (define results (cons (expand t 2 3) (meshgrid t t)))
    (fill! t 9)
    (for ([result (in-list results)])
      (check-equal? (tensor->list result) (make-list (numel result) 9))))

  (test-case "S9: one-hot puts a single 1 at the class"
    (define classes (tensor '((2 0) (1 3))))
    (for ([n (in-list '(4 6))])
      (define hot (one-hot classes n))
      (check-equal? (shape hot) (list 2 2 n))
      (check-same (argmax hot -1) classes)
      (check-same (sum hot -1) (full 1 2 2)))
    (check-same (one-hot classes) (one-hot classes 4))
    (check-equal? (contents (one-hot (tensor '(0 2)))) '(int64 (2 3) (1 0 0 0 0 1)))
    (check-equal? (shape (one-hot (zeros 0 #:dtype 'int64) 3)) '(0 3)))

  (test-case "S10: unique is ascending, and its other values rebuild and count the input"
    (define t (tensor '((3 1 3) (2 1 3))))
    (define-values (entries inverse counts)
      (unique t #:return-inverse? #t #:return-counts? #t))
    (check-equal? (contents entries) '(int64 (3) (1 2 3)))
    (check-equal? (contents inverse) '(int64 (2 3) (2 0 2 1 0 2)))
    (check-equal? (contents counts) '(int64 (3) (2 1 3)))
    (check-same (reshape (index-select entries 0 (reshape inverse -1)) 2 3) t)
    (check-equal? (item (sum counts)) (numel t))
    (check-same (unique t) entries)
    (define-values (_same places) (unique t #:return-inverse? #t))
    (check-same places inverse)
    (define-values (_again occurrences) (unique t #:return-counts? #t))
    (check-same occurrences counts)
    (check-equal? (contents (unique (tensor '(+nan.0 0.0 -0.0 +nan.0 -1.0))))
                  '(float32 (4) (-1.0 0.0 +nan.0 +nan.0)))
    (check-equal? (contents (unique (tensor '(#t #f #t)))) '(bool (2) (0.0 1.0))))

  (define refusals
    (let ([v (arange 5)] [m (integers 2 3)] [point (tensor 1)] [x (tensor '(1.0 2.0))])
      `((diag ,(lambda () (diag point)) ,(lambda () (diag (integers 2 1 2)))
              ,(lambda () (diag m 1.0)))
        (clone ,(lambda () (clone 3)))
        (split ,(lambda () (split point 1)) ,(lambda () (split v 0)) ,(lambda () (split v -1))
               ,(lambda () (split v '(1 3))) ,(lambda () (split v '(6 -1)))
               ,(lambda () (split v 1 1)) ,(lambda () (split v 1 -2)) ,(lambda () (split v '())))
        (split-with-sizes ,(lambda () (split-with-sizes v 5))
                          ,(lambda () (split-with-sizes v '(1 3)))
                          ,(lambda () (split-with-sizes point '(1)))
                          ,(lambda () (split-with-sizes m '(2) 2)))
        (chunk ,(lambda () (chunk v 0)) ,(lambda () (chunk point 1)) ,(lambda () (chunk m 1 2)))
        (unbind ,(lambda () (unbind point)) ,(lambda () (unbind m 2)) ,(lambda () (unbind m -3)))
        (repeat-interleave ,(lambda () (repeat-interleave v -1))
                           ,(lambda () (repeat-interleave v x))
                           ,(lambda () (repeat-interleave v (tensor '(#t))))
                           ,(lambda () (repeat-interleave v '(1 1 1 1 1)))
                           ,(lambda () (repeat-interleave v (tensor '(1 2)) 0))
                           ,(lambda () (repeat-interleave m (tensor '(1 2))))
                           ,(lambda () (repeat-interleave m m 0))
                           ,(lambda () (repeat-interleave v 2 1))
                           ,(lambda () (repeat-interleave point 2 0)))
        (repeat ,(lambda () (repeat m 2)) ,(lambda () (repeat v -1)) ,(lambda () (repeat m '(2)))
                ,(lambda () (repeat v)))
        (expand ,(lambda () (expand (integers 3 1) 4 1)) ,(lambda () (expand v -1 -1 5))
                ,(lambda () (expand m 3)) ,(lambda () (expand v -2)) ,(lambda () (expand v 0))
                ,(lambda () (expand (ones 1 1) (expt 2 40) (expt 2 40)))
                ,(lambda () (expand (ones 1 1) (expt 2 32) (expt 2 31))))
        (meshgrid ,meshgrid ,(lambda () (meshgrid '())) ,(lambda () (meshgrid v m))
                  ,(lambda () (meshgrid v x)) ,(lambda () (meshgrid v #:indexing 'xz))
                  ,(lambda () (meshgrid v 1)))
        (one-hot ,(lambda () (one-hot (tensor '(1) #:dtype 'int32))) ,(lambda () (one-hot x))
                 ,(lambda () (one-hot (zeros 0 #:dtype 'int64)))
                 ,(lambda () (one-hot v 0)) ,(lambda () (one-hot v -2)))
        (unique ,(lambda () (unique '(1 1)))))))

  (test-case "S11: what an op cannot take is refused, blaming the caller"
    (check-refusals "shape-ops-test" refusals))

  (test-case "a class one-hot has no room for is libtorch's error, and the next call works"
    (check-exn #rx"^one-hot: .*smaller than num_classes" (lambda () (one-hot (arange 3) 2)))
    (check-equal? (shape (one-hot (arange 3) 3)) '(3 3)))

  (define (check-gradients f . inputs)
    (check-true (gradcheck f inputs)))

  (test-case "S12: gradients flow through every op"
    (define v (randn 3))
    (define m (randn 3 4))
    (check-gradients diag v)
    (check-gradients (lambda (z) (diag z -1)) v)
    (check-gradients (lambda (z) (diag z 1)) m)
    (check-gradients clone m)
    (check-gradients (lambda (z) (repeat-interleave z 2)) m)
    (check-gradients (lambda (z) (repeat-interleave z 2 1)) m)
    (check-gradients (lambda (z) (repeat-interleave z (tensor '(2 0 1)) 0)) m)
    (check-gradients (lambda (z) (repeat z 2 1 2)) m)
    (check-gradients (lambda (z) (expand z 2 3)) v)
    (check-gradients (lambda (a b) (apply * (meshgrid a b))) v (randn 2))
    (for* ([i (in-range 2)]
           [pieces (in-list (list (lambda (z) (split z 2)) (lambda (z) (split z '(1 2)))
                                   (lambda (z) (split-with-sizes z '(3 1) 1))
                                   (lambda (z) (chunk z 2 1)) unbind))])
      (check-gradients (lambda (z) (list-ref (pieces z) i)) m)))

  (test-case "S13: unique has no gradient, and says so"
    (define x (tensor '(1.0 2.0 1.0) #:requires-grad? #t))
    (check-exn #rx"derivative for '_unique2' is not implemented"
               (lambda () (backward! (sum (unique x)))))
    (check-equal? (contents (unique x)) '(float32 (2) (1.0 2.0))))

  (test-case "a piece of a tracked tensor is not written in place"
    (define x (ones 4 #:requires-grad? #t))
    (check-exn #rx"Output 0 of Split is a view" (lambda () (fill! (car (split (* x 1) 2)) 0))))

  (test-case "S14: beside a value that is no tensor, expand is racket's"
    (define ns (make-base-namespace))
    (parameterize ([current-namespace ns])
      (check-equal? (syntax->datum (expand '(let ([x 1]) x)))
                    '(let-values (((x) '1)) x))))

  (define m (integers 4 4))
  (define calls
    (list (lambda () (diag m)) (lambda () (clone m)) (lambda () (split m 1))
          (lambda () (split-with-sizes m '(1 3))) (lambda () (chunk m 2)) (lambda () (unbind m))
          (lambda () (repeat-interleave m 2 0)) (lambda () (repeat m 1 2))
          (lambda () (expand m 2 4 4)) (lambda () (meshgrid (ref m 0) (ref m 1)))
          (lambda () (one-hot m 16))
          (lambda () (unique m #:return-inverse? #t #:return-counts? #t))))

  (for ([(call position) (in-indexed calls)])
    (bounded-test (format "S15: a thousand calls leave nothing, case ~a" position)
      (check-nothing-stays 1000 65536 (lambda () (call-with-values call void))))))
