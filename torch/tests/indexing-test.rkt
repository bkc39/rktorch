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

  (define m (integers 3 4))
  (define cube (integers 2 3 4))

  (define (check-same got want)
    (check-equal? (contents got) (contents want)))

  (define (spread-over n count)
    (for/list ([k (in-range count)])
      (- (modulo (* 7 k) (* 2 n)) n)))

  (test-case "X1: index vectors pair up, one element for each pair"
    (check-equal? (contents (ref m '(0 1) '(1 2))) '(int64 (2) (1 6)))
    (define rows (spread-over 3 20))
    (define columns (spread-over 4 20))
    (check-equal? (tensor->list (ref m rows columns))
                  (map (lambda (i j) (ref m i j)) rows columns))
    (check-equal? (contents (ref m '(-1) '(0 1 2))) '(int64 (3) (8 9 10)))
    (check-equal? (contents (ref m '#(0 1) (tensor '(1 2)))) '(int64 (2) (1 6))))

  (test-case "X2: where the paired dims land"
    (check-equal? (contents (ref cube '(0 1) : '(1 2))) '(int64 (2 3) (1 5 9 14 18 22)))
    (check-equal? (contents (ref cube 0 : '(0 1))) '(int64 (3 2) (0 1 4 5 8 9)))
    (check-equal? (contents (ref cube '(0 1) _ '(1 2)))
                  '(int64 (2 1 4) (4 5 6 7 20 21 22 23)))
    (check-equal? (contents (ref cube .. '(0 1) '(1 2))) '(int64 (2 2) (1 6 13 18)))
    (check-equal? (contents (ref cube '(0 1) 1 '(1 2))) '(int64 (2) (5 18)))
    (check-equal? (contents (ref cube (: 1 2) '(0 2) '(3 0))) '(int64 (1 2) (15 20))))

  (define flags (tensor '(#t #f #t)))

  (test-case "X3: a block takes two steps, and a mask stands for its true positions"
    (check-equal? (contents (ref (ref m '(0 1)) : '(1 2))) '(int64 (2 2) (1 2 5 6)))
    (check-equal? (contents (ref m flags '(1 2))) '(int64 (2) (1 10)))
    (check-equal? (contents (ref m flags)) '(int64 (2 4) (0 1 2 3 8 9 10 11)))
    (check-equal? (contents (ref m : (tensor '(#t #f #f #t)))) '(int64 (3 2) (0 3 4 7 8 11)))
    (check-equal? (contents (ref m (> m 9))) '(int64 (2) (10 11)))
    (define pairs (> (integers 2 3) 3))
    (check-equal? (contents (ref cube pairs '(1 3))) '(int64 (2) (17 23)))
    (check-equal? (contents (ref cube pairs)) '(int64 (2 4) (16 17 18 19 20 21 22 23))))

  (test-case "X3: an index tensor of any rank gives its shape, and one of none is an integer"
    (define block (tensor '((0 2) (-1 0))))
    (check-equal? (shape (ref cube : block)) '(2 2 2 4))
    (check-equal? (contents (ref m block 1)) '(int64 (2 2) (1 9 9 1)))
    (for ([d (in-list '(int32 int64))])
      (define rows (tensor '(-1 0) #:dtype d))
      (check-equal? (contents (ref m rows)) '(int64 (2 4) (8 9 10 11 0 1 2 3)))
      (check-equal? (contents (ref m rows rows)) '(int64 (2) (11 0)))
      (check-equal? (ref m (tensor 1 #:dtype d) (tensor -1 #:dtype d)) 7)
      (check-same (ref m : (tensor 1 #:dtype d)) (ref m : 1)))
    (check-equal? (shape (ref m '())) '(0 4))
    (check-equal? (shape (ref m '() '())) '(0)))

  (test-case "X4: only an index vector or a mask copies"
    (for ([pick (in-list (list (lambda (t) (ref t '(0 1))) (lambda (t) (ref t '(0 1) '(1 2)))
                               (lambda (t) (ref t flags)) (lambda (t) (ref t (> t -1)))))])
      (define t (integers 3 4))
      (fill! (pick t) -1)
      (check-same t m))
    (for ([pick (in-list (list (lambda (t) (ref t 0)) (lambda (t) (ref t : (: 1 2)))
                               (lambda (t) (ref t _ ..)) (lambda (t) (ref t (tensor 0)))
                               (lambda (t) (ref t ..)) (lambda (t) (ref t))))])
      (define t (integers 3 4))
      (define view (pick t))
      (check-not-eq? view t)
      (fill! view -1)
      (check-equal? (ref t 0 1) -1)))

  (define (written t write!)
    (write! t)
    t)

  (test-case "X5: what is written through index vectors is read back, and nothing else moves"
    (define rows '(0 2 -2))
    (define columns '(3 0 1))
    (define names (list (list 0 3) (list 2 0) (list 1 1)))
    (for ([value (in-list (list 50 (tensor '(50 60 70)) (tensor '(((50 60 70)))) (tensor '(50))
                                (tensor 50)))])
      (define t (integers 3 4))
      (ref! t rows columns value)
      (check-same (ref t rows columns)
                  (if (tensor? value) (+ (reshape value -1) (zeros 3 #:dtype 'int64)) (full 50 3)))
      (for* ([i (in-range 3)] [j (in-range 4)] #:unless (member (list i j) names))
        (check-equal? (ref t i j) (ref m i j))))
    (check-equal? (contents (written (zeros 2 3) (lambda (t) (ref! t '(0 1) '(1 2) 7))))
                  '(float32 (2 3) (0.0 7.0 0.0 0.0 0.0 7.0)))
    (check-equal? (contents (written (integers 2 3)
                                     (lambda (t) (ref! t : '(2 0) (tensor '(7 8))))))
                  '(int64 (2 3) (8 1 7 8 4 7)))
    (check-equal? (contents (written (integers 3 4)
                                     (lambda (t) (ref! t (: 1 _) '(0 3) (tensor '((7) (8)))))))
                  '(int64 (3 4) (0 1 2 3 7 5 6 7 8 9 10 8)))
    (check-equal? (contents (written (integers 3 4) (lambda (t) (ref! t flags '(1 2) -5))))
                  '(int64 (3 4) (0 -5 2 3 4 5 6 7 8 9 -5 11)))
    (check-equal? (contents (written (integers 3 4)
                                     (lambda (t) (ref! t : (tensor '(#t #f #f #t)) -5))))
                  '(int64 (3 4) (-5 1 2 -5 -5 5 6 -5 -5 9 10 -5)))
    (check-equal? (contents (written (integers 2 2) (lambda (t) (ref! t (tensor 1) 0 9))))
                  '(int64 (2 2) (0 1 9 3)))
    (check-same (written (integers 3 4) (lambda (t) (ref! t '() 9))) m)
    (check-equal? (contents (written (integers 2 2) (lambda (t) (ref! t 0 1 (tensor '((9)))))))
                  '(int64 (2 2) (0 9 2 3))))

  (define dtypes '(bool uint8 int8 int16 int32 int64 float16 bfloat16 float32 float64))
  (define numbers
    (list #t #f 0 1 -1 2.5 -0.5 127 127.5 128 -128.5 255 255.5 256 -255 -256
          65519.0 65520.0 70000 -1e9 3.39e38 1e39 (- (expt 2 63)) (+ (expt 2 60) (expt 2 36) 1) 7/2 +inf.0 +nan.0))

  (define (stored-or-refused make)
    (with-handlers ([exn:fail:contract? (lambda (_e) 'refused)])
      (contents (make))))

  (define (check-stored writes expected)
    (for* ([d (in-list dtypes)] [v (in-list numbers)] [(write! position) (in-indexed writes)])
      (check-equal? (stored-or-refused
                     (lambda ()
                       (define t (zeros 2 #:dtype d))
                       (write! t v)
                       (narrow t 0 0 1)))
                    (stored-or-refused (lambda () (expected v d)))
                    (format "~a into ~a, write ~a" v d position))))

  (define (filled v d)
    (full v 1 #:dtype d))

  (test-case "X6: a number is stored as full stores it, or refused as full refuses it"
    (define at (tensor '(0)))
    (check-stored (list (lambda (t v) (scatter! t 0 at v)) (lambda (t v) (copy! t (scatter t 0 at v))))
                  filled))

  (test-case "X6: ref! stores what full does, and rounds to a half dtype, past its largest to inf"
    (define first? (tensor '(#t #f)))
    (define both? (tensor '(#t #t)))
    (check-stored (list (lambda (t v) (ref! t '(0) v)) (lambda (t v) (ref! t (: 1) v))
                        (lambda (t v) (ref! t first? v)) (lambda (t v) (ref! t 0 v))
                        (lambda (t v) (ref! t (tensor '((0))) v)) (lambda (t v) (ref! t v))
                        (lambda (t v) (ref! t _ first? v)) (lambda (t v) (ref! t both? v)))
                  (lambda (v d)
                    (if (memq d '(float16 bfloat16)) (tensor (list v) #:dtype d) (filled v d))))
    (define h (zeros 2 #:dtype 'float16))
    (ref! h first? -1e9)
    (check-equal? (tensor->list h) '(-inf.0 0.0)))

  (define mask (tensor '((#f #t #t) (#t #f #f))))

  (test-case "X12: a write from the storage it writes to is refused, not misread"
    (define t (reshape (arange 6.0) 2 3))
    (define shared? #rx"refer to a single memory location")
    (check-exn shared? (lambda () (ref! t mask (narrow (reshape t 6) 0 0 3))))
    (check-exn shared? (lambda () (ref! t (tensor '(#t #f)) (ref t 1))))
    (check-equal? (tensor->list t) '(0.0 1.0 2.0 3.0 4.0 5.0))
    (define b (tensor '(#t #f)))
    (check-exn shared? (lambda () (ref! b b (tensor '(#f #t)))))
    (check-equal? (tensor->list b) '(1.0 0.0))
    (ref! b b #f)
    (check-equal? (tensor->list b) '(0.0 0.0)))

  (test-case "X12: a slice may be written from the tensor's own elements, in one shape or stretched"
    (define (after write! . dims)
      (define t (apply reshape (arange 6.0) dims))
      (tensor->list (written t write!)))
    (check-equal? (after (lambda (t) (ref! t : (ref t 1))) 3 2) '(2.0 3.0 2.0 3.0 2.0 3.0))
    (check-equal? (after (lambda (t) (ref! t .. (list-ref (unbind t) 2))) 6)
                  '(2.0 2.0 2.0 2.0 2.0 2.0))
    (check-equal? (after (lambda (t) (ref! t .. t)) 1 2 3) '(0.0 1.0 2.0 3.0 4.0 5.0))
    (check-equal? (after (lambda (t) (ref! t (: 1 2) (ref t (: 1 2)))) 3 2)
                  '(0.0 1.0 2.0 3.0 4.0 5.0))
    (check-exn exn:fail? (lambda () (after (lambda (t) (ref! t : (ones 4))) 3 2))))

  (define (stretched)
    (expand (arange 3.0) 2 3))

  (test-case "X12: an expanded tensor is written where no two elements share a place, or by a mask"
    (for ([row (in-list (list (list (lambda (t) (ref! t mask (tensor '(7.0 8.0 9.0)))) '(9.0 7.0 8.0))
                              (list (lambda (t) (ref! t mask 7)) '(7.0 7.0 7.0))
                              (list (lambda (t) (ref! t 0 5)) '(5.0 5.0 5.0))
                              (list (lambda (t) (ref! t 0 1 5)) '(0.0 5.0 2.0))
                              (list (lambda (t) (ref! t (: 0 1) 5)) '(5.0 5.0 5.0))
                              (list (lambda (t) (ref! t : (: 3 _) 5)) '(0.0 1.0 2.0))))])
      (match-define (list write! want) row)
      (check-equal? (tensor->list (written (stretched) write!)) (append want want)))
    (check-equal? (tensor->list (written (expand (zeros 1 0) 2 0) (lambda (t) (ref! t : 5)))) '()))

  (test-case "X13: one element of another dtype is cast where one mask picks the places"
    (define half? (tensor '(#t #f)))
    (define columns? (tensor '(#t #f #t)))
    (for* ([v (in-list (list (tensor 7) (tensor '((7))) (tensor 7.0 #:dtype 'float64)))]
           [row (in-list (list (list (lambda (t) (ref! t mask v)) '(0.0 7.0 7.0 7.0 0.0 0.0))
                               (list (lambda (t) (ref! t half? 1 v)) '(0.0 7.0 0.0 0.0 0.0 0.0))
                               (list (lambda (t) (ref! t half? (tensor 1) v))
                                     '(0.0 7.0 0.0 0.0 0.0 0.0))
                               (list (lambda (t) (ref! t : columns? v)) '(7.0 0.0 7.0 7.0 0.0 7.0))
                               (list (lambda (t) (ref! t half? _ v)) '(7.0 7.0 7.0 0.0 0.0 0.0))
                               (list (lambda (t) (ref! t half? .. v)) '(7.0 7.0 7.0 0.0 0.0 0.0))))])
      (match-define (list write! want) row)
      (check-equal? (contents (written (zeros 2 3) write!)) (list 'float32 '(2 3) want)))
    (check-equal? (tensor->list (written (zeros 2 #:dtype 'uint8)
                                         (lambda (t) (ref! t half? (tensor 2.5)))))
                  '(2 0))
    (define v (tensor '(2.0) #:dtype 'float64 #:requires-grad? #t))
    (define t (zeros 2 3))
    (ref! t mask v)
    (~> (* t t) sum backward!)
    (check-equal? (contents (grad v)) '(float64 (1) (12.0))))

  (define places (tensor '((2 0) (1 3) (0 1))))
  (define values-to-scatter (tensor '((50 51) (52 53) (54 55))))

  (test-case "X7: gather reads back what scatter wrote, and scatter copies"
    (define scattered (scatter m 1 places values-to-scatter))
    (check-same (gather scattered 1 places) values-to-scatter)
    (check-equal? (contents scattered) '(int64 (3 4) (51 1 50 3 4 52 6 53 54 55 10 11)))
    (check-equal? (contents (scatter (zeros 2 3) 1 (tensor '((2) (0))) 1))
                  '(float32 (2 3) (0.0 0.0 1.0 1.0 0.0 0.0)))
    (check-equal? (contents (scatter (zeros 2 3) -1 (tensor '((0 0 2 2 2) (1 1 1 1 1))) 1))
                  '(float32 (2 3) (1.0 0.0 1.0 0.0 1.0 0.0)))
    (check-same m (integers 3 4))
    (for ([source (in-list (list values-to-scatter 9))])
      (check-same (scatter m 1 places source)
                  (written (integers 3 4) (lambda (t) (scatter! t 1 places source)))))
    (for ([lengths (in-list '((0 4) (0) (3 0) (0 0 0)))])
      (define nowhere (zeros lengths #:dtype 'int64))
      (check-same (scatter m 0 nowhere 9) m)
      (check-same (scatter m 0 nowhere (tensor '(9))) m)
      (check-same (written (integers 3 4) (lambda (t) (scatter! t 0 nowhere 9))) m)
      (check-same (written (integers 3 4) (lambda (t) (scatter-add! t 0 nowhere m))) m)
      (check-same (gather m 0 nowhere) nowhere)))

  (test-case "X7: a tensor without dimensions scatters and gathers as a vector of one"
    (for* ([target (in-list '(5 (5)))] [index (in-list '(0 (0)))] [source (in-list '(9 (9)))]
           [dim (in-list '(0 -1))])
      (define t (tensor target))
      (define places (tensor index))
      (check-same (scatter t dim places (tensor source)) (full 9 (shape t)))
      (check-same (scatter t dim places 9) (full 9 (shape t)))
      (check-same (written (tensor target) (lambda (t) (scatter-add! t dim places (tensor source))))
                  (full 14 (shape t)))
      (check-same (gather t dim places) (full 5 (shape places))))
    (check-equal? (contents (gather (tensor 5) 0 (tensor '(0 0)))) '(int64 (2) (5 5))))

  (test-case "X7: an int32 index names what an int64 one does"
    (define narrowed (to places 'int32))
    (define row (tensor '(2 0) #:dtype 'int32))
    (check-same (gather m 1 narrowed) (gather m 1 places))
    (check-same (scatter m 1 narrowed 9) (scatter m 1 places 9))
    (check-same (index-select m 0 row) (index-select m 0 (tensor '(2 0))))
    (for ([write! (in-list
                   (list (lambda (t index) (scatter! t 1 index values-to-scatter))
                         (lambda (t index) (scatter-add! t 1 index values-to-scatter))
                         (lambda (t index) (index-add! t 1 (ref index : 0) (integers 3 3)))))])
      (check-same (written (integers 3 4) (lambda (t) (write! t narrowed)))
                  (written (integers 3 4) (lambda (t) (write! t places))))))

  (define x (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))
  (define small (tensor '((1 2) (3 4)) #:dtype 'uint8))

  (define (index-refusals scatter)
    (list (lambda () (scatter x 1 (zeros 3 1 #:dtype 'int64) x))
          (lambda () (scatter x 0 (zeros 1 4 #:dtype 'int64) (ones 1 4)))
          (lambda () (scatter x 1 (zeros 2 4 #:dtype 'int64) x))
          (lambda () (scatter x 1 (tensor '((0) (1))) (to x 'float64)))
          (lambda () (scatter x 1 (tensor '((0) (1)) #:dtype 'int16) x))
          (lambda () (scatter x 1 (tensor '((0) (1)) #:dtype 'uint8) x))
          (lambda () (scatter x 1 (tensor '(0 1)) x))
          (lambda () (scatter x 1 (tensor '((0) (1))) (ones 2)))
          (lambda () (scatter x 2 (tensor '((0) (1))) x))
          (lambda () (scatter x 0 (zeros 0 #:dtype 'int16) x))
          (lambda () (scatter (tensor 5.0) 0 (tensor '((0))) (tensor 5.0)))
          (lambda () (scatter (tensor 5.0) 1 (tensor '(0)) (tensor 5.0)))))

  (define read-refusals
    (list (lambda () (ref m 3)) (lambda () (ref m -4)) (lambda () (ref m 0 4))
          (lambda () (ref m '(0 3))) (lambda () (ref m : '(-5))) (lambda () (ref m '#(3)))
          (lambda () (ref m .. '(4))) (lambda () (ref m _ '(3)))
          (lambda () (ref m (tensor '(0 1) #:dtype 'uint8)))
          (lambda () (ref m (tensor '(0 1) #:dtype 'int16)))
          (lambda () (ref m (tensor '(0.0 1.0))))
          (lambda () (ref m (tensor '(#t #f)))) (lambda () (ref m : flags))
          (lambda () (ref m (> (integers 4 3) 0)))
          (lambda () (ref m '(0) '(0) '(0))) (lambda () (ref m (> m 0) 0))
          (lambda () (ref m .. 0 ..)) (lambda () (ref m '(0.5)))))

  (define write-refusals
    (list (lambda () (ref! x 2 0)) (lambda () (ref! x '(2) 0)) (lambda () (ref! x flags 0))
          (lambda () (ref! x '(0) (tensor '(1 2 3)))) (lambda () (ref! x (> x 2) (tensor '(1 2 3 4))))
          (lambda () (ref! x '(0) (tensor 1))) (lambda () (ref! x (tensor '(#t #f)) '(0) (tensor 1)))
          (lambda () (ref! x (tensor '(#t #f)) (tensor '(#t #f #f)) (tensor 1)))
          (lambda () (ref! small (> small 1) (tensor 300.0))) (lambda () (ref! x 0 0 1e39))
          (lambda () (ref! (stretched) : 5)) (lambda () (ref! (stretched) 5))
          (lambda () (ref! (stretched) .. 1 5)) (lambda () (ref! (stretched) _ 5))
          (lambda () (ref! small '(0) 300)) (lambda () (ref! small (: 1) 300))
          (lambda () (ref! small (> small 1) 300)) (lambda () (ref! small 0 0 +nan.0))))

  (test-case "X8: what an index cannot name is refused, blaming the caller"
    (check-refusals
     "indexing-test"
     (list (cons 'tensor-ref read-refusals)
           (cons 'tensor-ref! write-refusals)
           (list* 'scatter (lambda () (scatter small 1 (tensor '((0) (1))) 300))
                  (index-refusals scatter))
           (list* 'scatter! (lambda () (scatter! small 1 (tensor '((0) (1))) 300))
                  (index-refusals scatter!))
           (cons 'scatter-add! (index-refusals scatter-add!))
           (list 'index-copy! (lambda () (index-copy! x 0 (tensor '(0) #:dtype 'int32) (ones 1 3))))
           (list 'index-fill! (lambda () (index-fill! x 0 (tensor '(0) #:dtype 'int32) 1)))))
    (check-equal? (contents x) '(float32 (2 3) (1.0 2.0 3.0 4.0 5.0 6.0))))

  (test-case "X8: the message names the position, the mask or the count"
    (check-exn #rx"index 3 is out of range for a dim of length 3" (lambda () (ref m '(0 3))))
    (check-exn #rx"the mask shape \\(2\\) is not that of the dims it covers, \\(3\\)"
               (lambda () (ref m (tensor '(#t #f)))))
    (check-exn #rx"too many indices for a 2-d tensor" (lambda () (ref m 0 0 0)))
    (check-exn #rx"at most one '\\.\\.\\. is allowed" (lambda () (ref m .. ..)))
    (check-exn #rx"too long for a target of shape \\(2 3\\)"
               (lambda () (scatter x 1 (zeros 3 1 #:dtype 'int64) 0))))

  (test-case "a position read from a tensor is libtorch's to refuse, and the next call works"
    (for ([pick (in-list (list (lambda () (ref m (tensor '(0 3))))
                               (lambda () (ref m (tensor '(0 3)) '(0 1)))
                               (lambda () (ref m (tensor 3)))))])
      (check-exn #rx"out of (range|bounds)" pick))
    (check-exn #rx"could not be broadcast|cannot be broadcast"
               (lambda () (ref m '(0 1 2) '(0 1))))
    (check-equal? (ref m 0 1) 1))

  (define (check-gradients f . inputs)
    (check-true (gradcheck f inputs)))

  (define ((writing . specs) t v)
    (define copy (clone t))
    (apply tensor-ref! copy v specs)
    copy)

  (test-case "X9: gradients flow through what is picked, and through both sides of a write"
    (define a (randn 3 4))
    (check-gradients (lambda (z) (ref z '(0 2) '(1 3))) a)
    (check-gradients (lambda (z) (ref z '(0 0) '(1 1))) a)
    (check-gradients (lambda (z) (ref z '(2 0))) a)
    (check-gradients (lambda (z) (ref z flags)) a)
    (check-gradients (lambda (z) (ref z : (tensor '((0 1) (1 3))))) a)
    (check-gradients (writing '(0 2) '(1 3)) a (randn 2))
    (check-gradients (writing (::) '(1 3)) a (randn 3 2))
    (check-gradients (lambda (z s) (scatter z 1 places s)) a (randn 3 2))
    (check-gradients (lambda (z) (scatter z 1 places 5)) a)
    (match-define (list t v) (list (ones 3 #:requires-grad? #t) (ones 1 #:requires-grad? #t)))
    (define kept (* t 1))
    (ref! kept '(1) v)
    (backward! (sum kept))
    (check-equal? (tensor->list (grad t)) '(1.0 0.0 1.0))
    (check-equal? (tensor->list (grad v)) '(1.0)))

  (define rows (tensor '(0 1)))
  (define calls
    (let ([t (integers 3 4)])
      (list (lambda () (ref t '(0 1) '(1 2))) (lambda () (ref t rows rows))
            (lambda () (ref t rows)) (lambda () (ref t flags '(0 1)))
            (lambda () (ref! t '(0 1) '(1 2) 7)) (lambda () (ref! t rows : (ones 2 4 #:dtype 'int64)))
            (lambda () (ref! t flags 7)) (lambda () (scatter t 1 places 7))
            (lambda () (scatter t 1 places values-to-scatter)))))

  (for ([(call position) (in-indexed calls)])
    (bounded-test (format "X10: a thousand calls leave nothing, case ~a" position)
      (check-nothing-stays 1000 65536 (lambda () (void (call)))))))
