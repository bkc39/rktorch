#lang racket/base

(module+ test
  (require (only-in racket/list range)
           (only-in racket/match match-define)
           (only-in racket/math exact-floor nan?)
           (only-in racket/contract/combinator exn:fail:contract:blame?)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" check-contents contents integers)
           (only-in "private/within.rkt" bounded-test))

  (define (check-near t expected)
    (check-within (contents t) expected 1e-6))

  (define (reals . dims)
    (to (apply integers dims) 'float32))

  (test-case "law 11: elu and softplus"
    (define x (tensor '(-2.0 0.0 1.0)))
    (check-near (elu x) '(float32 (3) (-0.8646647 0.0 1.0)))
    (check-near (elu x #:alpha 2) '(float32 (3) (-1.7293294 0.0 1.0)))
    (check-near (elu x #:alpha 0) (contents (relu x)))
    (define y (tensor '(-1.0 0.0 1.0)))
    (check-near (softplus y) '(float32 (3) (0.3132617 0.6931472 1.3132617)))
    (check-near (- (softplus y) (softplus (- y))) (contents y))
    (check-near (softplus y #:beta 2) (~> (* 2 y) softplus (/ 2) contents))
    (check-near (softplus (tensor '(1.0 3.0)) #:threshold 2) '(float32 (2) (1.3132617 3.0))))

  (test-case "law 12: cosine-similarity"
    (define a (tensor '((1.0 0.0) (0.0 2.0))))
    (define b (tensor '((1.0 1.0) (0.0 -3.0))))
    (check-near (cosine-similarity a a) '(float32 (2) (1.0 1.0)))
    (check-near (cosine-similarity a (- a)) '(float32 (2) (-1.0 -1.0)))
    (check-near (cosine-similarity a b) '(float32 (2) (0.70710677 -1.0)))
    (check-near (cosine-similarity (* 2 a) b) (contents (cosine-similarity a b)))
    (check-near (cosine-similarity a b 0) (contents (cosine-similarity (T a) (T b))))
    (check-near (cosine-similarity a (zeros 2 2)) '(float32 (2) (0.0 0.0)))
    (check-near (cosine-similarity a (tensor '(1 1)) 1) '(float32 (2) (0.70710677 0.70710677)))
    (check-near (cosine-similarity (tensor '(3.0 4.0)) (tensor '(3.0 4.0)) 0 #:eps 50)
                '(float32 () (0.01))))

  (test-case "law 13: pixel-shuffle moves channels into space"
    (define t (integers 2 8 3 2))
    (check-equal? (contents (pixel-shuffle t 1)) (contents t))
    (check-equal? (shape (pixel-shuffle t 2)) '(2 2 6 4))
    (check-equal? (item (sum (pixel-shuffle t 2))) (item (sum t)))
    (check-contents (pixel-shuffle (integers 1 4 1 2) 2)
                    '(int64 (1 1 2 4) (0 2 1 3 4 6 5 7)))
    (check-equal? (shape (pixel-shuffle (integers 9 1 1) 3)) '(1 3 3)))

  (define six (tensor (list (range 1.0 7.0))))

  (test-case "law 14: avg-pool1d is avg-pool2d over a dimension of length one"
    (define t (reals 2 3 7))
    (for* ([k (in-list '(1 2 3))]
           [stride (in-list '(#f 1 2 3))]
           [p (in-range (add1 (quotient k 2)))]
           [ceil? (in-list '(#f #t))]
           [count? (in-list '(#f #t))])
      (define flat
        (avg-pool2d (unsqueeze t 2) (list 1 k)
                    #:stride (and stride (list 1 stride))
                    #:padding (list 0 p)
                    #:ceil-mode? ceil?
                    #:count-include-pad? count?))
      (check-equal? (contents (avg-pool1d t k #:stride stride #:padding p
                                          #:ceil-mode? ceil? #:count-include-pad? count?))
                    (contents (squeeze flat 2))
                    (format "~a" (list k stride p ceil? count?))))
    (check-contents (avg-pool1d six 2) '(float32 (1 3) (1.5 3.5 5.5)))
    (check-contents (avg-pool1d six '(2) #:stride '(2)) '(float32 (1 3) (1.5 3.5 5.5)))
    (check-contents (avg-pool1d six 3 #:stride 2 #:padding 1) '(float32 (1 3) (1.0 3.0 5.0)))
    (check-contents (avg-pool1d six 3 #:stride 2 #:padding '(1) #:count-include-pad? #f)
                    '(float32 (1 3) (1.5 3.0 5.0)))
    (check-contents (avg-pool1d six 4 #:ceil-mode? #t) '(float32 (1 2) (2.5 5.5))))

  (test-case "the pools' values"
    (define image (+ (reals 1 4 4) 1))
    (check-contents (max-pool2d image 3 #:stride 2) '(float32 (1 1 1) (11.0)))
    (check-contents (max-pool2d image 3 #:stride 2 #:ceil-mode? #t)
                    '(float32 (1 2 2) (11.0 12.0 15.0 16.0)))
    (check-contents (avg-pool2d image 2) '(float32 (1 2 2) (3.5 5.5 11.5 13.5)))
    (check-contents (avg-pool2d image 2 #:divisor-override 1)
                    '(float32 (1 2 2) (14.0 22.0 46.0 54.0)))
    (check-contents (avg-pool2d image '(2 4) #:stride 1)
                    '(float32 (1 3 1) (4.5 8.5 12.5)))
    (check-contents (adaptive-avg-pool2d image '(#f 2))
                    '(float32 (1 4 2) (1.5 3.5 5.5 7.5 9.5 11.5 13.5 15.5)))
    (check-equal? (contents (adaptive-avg-pool2d image '(#f #f))) (contents image))
    (check-contents (adaptive-avg-pool2d image 1) '(float32 (1 1 1) (8.5)))
    (check-equal? (shape (adaptive-avg-pool2d (reals 1 2 3 5) '(2 #f))) '(1 2 2 5))
    (check-equal? (shape (adaptive-avg-pool2d image 0)) '(1 0 0)))

  (test-case "law 15: a crop undoes a pad, and the fill is outside"
    (define t (integers 2 3 4))
    (for ([p (in-list '(() (0 0) (1 2) (1 0 0 2) (3 1 2 0 1 1)))])
      (define padded (pad t p #:value 9))
      (check-equal? (contents (pad padded (map - p))) (contents t))
      (define inside (pad (ones-like t) p))
      (check-equal? (item (all (logical-or (eq inside 1) (eq padded 9)))) 1.0))
    (check-equal? (shape (pad t '(1 2 3 4))) '(2 10 7))
    (define m (tensor '((1 2 3) (4 5 6))))
    (check-contents (pad m '(1 2)) '(int64 (2 6) (0 1 2 3 0 0 0 4 5 6 0 0)))
    (check-contents (pad m '(0 0 1 0) #:value 9) '(int64 (3 3) (9 9 9 1 2 3 4 5 6)))
    (check-contents (pad m '(-1 1)) '(int64 (2 3) (2 3 0 5 6 0)))
    (check-equal? (contents (pad (tensor '(1.0)) '(0 1) #:value -inf.0))
                  '(float32 (2) (1.0 -inf.0)))
    (check-contents (pad (tensor '(#t)) '(1 0)) '(bool (2) (0.0 1.0))))

  (define (source mode i n)
    (case mode
      [(reflect) (let ([j (abs i)]) (if (< j n) j (- (* 2 (sub1 n)) j)))]
      [(replicate) (max 0 (min i (sub1 n)))]
      [(circular) (modulo i n)]))

  (test-case "law 16: the other modes of pad read the element at a computed place"
    (define n 4)
    (define t (integers 2 n))
    (for* ([mode (in-list '(reflect replicate circular))]
           [least (in-value (if (eq? mode 'circular) 0 -1))]
           [before (in-range least n)]
           [after (in-range least n)])
      (define places
        (for/list ([i (in-range (- before) (+ n after))]) (source mode i n)))
      (check-equal? (contents (pad t (list before after) #:mode mode))
                    (contents (index-select t 1 (tensor places)))
                    (format "~a" (list mode before after))))
    (define m (tensor '((1 2 3) (4 5 6))))
    (check-contents (pad m '(1 1) #:mode 'reflect) '(int64 (2 5) (2 1 2 3 2 5 4 5 6 5)))
    (check-contents (pad m '(1 1) #:mode 'replicate) '(int64 (2 5) (1 1 2 3 3 4 4 5 6 6)))
    (check-contents (pad m '(1 1) #:mode 'circular) '(int64 (2 5) (3 1 2 3 1 6 4 5 6 4)))
    (check-contents (pad (tensor '((1.0 2.0))) '(4 0) #:mode 'replicate #:value 0)
                    '(float32 (1 6) (1.0 1.0 1.0 1.0 1.0 2.0))))

  (test-case "law 16: a circular pad wraps what its own crop leaves"
    (define t (integers 2 4))
    (check-equal? (contents (pad t '(-1 3) #:mode 'circular))
                  (contents (pad (pad t '(-1 0)) '(0 3) #:mode 'circular)))
    (check-contents (pad t '(-4 0) #:mode 'circular) '(int64 (2 0) ())))

  (test-case "law 16: two and three dims at once are one after the other"
    (define t (reals 1 3 3 3))
    (for ([mode (in-list '(reflect replicate circular))])
      (define (along dim before after)
        (tensor (for/list ([i (in-range (- before) (+ 3 after))]) (source mode i 3))))
      (define rows (index-select t 3 (along 3 1 2)))
      (define both (index-select rows 2 (along 2 2 0)))
      (check-equal? (contents (pad t '(1 2 2 0) #:mode mode)) (contents both))
      (check-equal? (contents (pad t '(1 2 2 0 0 1) #:mode mode))
                    (contents (index-select both 1 (along 1 0 1))))))

  (test-case "law 17: a padded tensor is a copy"
    (for* ([mode (in-list '(constant reflect replicate circular))]
           [p (in-list '((0 0) (-1 0) (1 1)))])
      (define t (reals 2 3))
      (define before (contents t))
      (fill! (pad t p #:mode mode) 7)
      (check-equal? (contents t) before (format "~a ~a" mode p))))

  (test-case "a constant pad reads its value only where it adds an element"
    (define bytes (tensor '(1 2 3) #:dtype 'uint8))
    (check-contents (pad bytes '(0 0) #:value 300) '(uint8 (3) (1 2 3)))
    (check-contents (pad bytes '(-1 0) #:value +nan.0) '(uint8 (2) (2 3)))
    (check-contents (pad bytes '() #:value -1) '(uint8 (3) (1 2 3)))
    (check-contents (pad bytes '(1 0) #:value 2.5) '(uint8 (4) (2 1 2 3)))
    (check-contents (pad (tensor '(1)) '(0 0) #:value (sub1 (expt 2 63))) '(int64 (1) (1)))
    (check-contents (pad (tensor '(#f)) '(1 1) #:value 300) '(bool (3) (1.0 0.0 1.0)))
    (check-exn (lambda (e)
                 (and (exn:fail:contract:blame? e)
                      (regexp-match? #rx"but not including, 256; a fraction" (exn-message e))))
               (lambda () (pad bytes '(1 1) #:value -1))))

  (test-case "a reflect pad of three dims leaves an element in each"
    (define t (requires-grad! (ones 1 3 3 3)))
    (~> t (pad '(-2 0 1 1 1 1) #:mode 'reflect) sum backward!)
    (check-equal? (item (sum (grad t))) 25.0))

  (define line (reals 1 2 5))
  (define image (reshape (tensor '(0.5 -1.0 2.0 3.5 4.0 -2.5 1.0 0.0 6.0 7.0 -3.0 2.5)) 1 1 3 4))
  (define volume (reals 1 1 2 3 2))

  (define resizings
    (append (for*/list ([mode (in-list '(nearest nearest-exact area))]
                        [t (in-list (list line image volume))])
              (list mode t))
            `((linear ,line) (bilinear ,image) (bicubic ,image) (trilinear ,volume))))

  (define (spatial t) (cddr (shape t)))

  (test-case "law 18: resizing to its own size changes nothing"
    (for ([resizing (in-list resizings)])
      (match-define (list mode t) resizing)
      (check-near (interpolate t #:size (spatial t) #:mode mode) (contents t)))
    (check-near (interpolate image #:size '(3 4) #:mode 'bicubic #:align-corners? #t)
                (contents image)))

  (test-case "law 18: interpolate is the ops torch has for one mode"
    (check-equal? (contents (interpolate image #:scale-factor 2))
                  (contents (upsample-nearest2d image)))
    (for ([corners? (in-list '(#f #t))])
      (check-equal? (contents (interpolate image #:size '(5 7) #:mode 'bicubic
                                           #:align-corners? corners?))
                    (contents (upsample-bicubic2d image '(5 7) #:align-corners? corners?))))
    (check-equal? (contents (interpolate image #:size '(2 3) #:mode 'area))
                  (contents (adaptive-avg-pool2d image '(2 3)))))

  (test-case "law 19: the scale is used, not the size alone"
    (define t (tensor '(((0 1 2))) #:dtype 'float32))
    (check-contents (interpolate t #:scale-factor 2.6)
                    '(float32 (1 1 7) (0.0 0.0 0.0 1.0 1.0 1.0 2.0)))
    (check-contents (interpolate t #:size 7)
                    '(float32 (1 1 7) (0.0 0.0 0.0 1.0 1.0 2.0 2.0))))

  (test-case "nearest-exact reads the element under each new one's centre"
    (define (resized t scale mode)
      (tensor->list (interpolate t #:scale-factor scale #:mode mode)))
    (for ([(dims+scale places) (in-hash (hash '((1 1 3) 1.7) '(0 0 1 2 2)
                                              '((1 1 2 3) 1.7) '(0 0 1 2 2 0 0 1 2 2 3 3 4 5 5)
                                              '((1 1 2 3) 0.7) '(0 2)
                                              '((1 1 2 1 2) 1.5) '(0 1 1 2 3 3 2 3 3)))])
      (match-define (list dims scale) dims+scale)
      (define t (apply reals dims))
      (check-equal? (resized t scale 'nearest-exact) (map exact->inexact places))
      (check-not-equal? (resized t scale 'nearest) (map exact->inexact places))))

  (test-case "area takes an output length of zero"
    (define (resized-shape t #:size [size #f] #:scale-factor [scale #f])
      (define empty (interpolate t #:size size #:scale-factor scale #:mode 'area))
      (list (dtype empty) (shape empty)))
    (check-equal? (resized-shape line #:scale-factor 0.1) '(float32 (1 2 0)))
    (check-equal? (resized-shape line #:scale-factor 0) '(float32 (1 2 0)))
    (check-equal? (resized-shape image #:size '(0 2)) '(float32 (1 1 0 2)))
    (check-equal? (resized-shape image #:size 0) '(float32 (1 1 0 0)))
    (check-equal? (resized-shape volume #:scale-factor '(1/2 1/4 1)) '(float32 (1 1 1 0 2)))
    (check-equal? (resized-shape (integers 1 1 3) #:scale-factor 0.1) '(int64 (1 1 0)))
    (check-equal? (resized-shape (ones 1 0 3 3) #:size 2) '(float32 (1 0 2 2)))
    (check-equal? (resized-shape (ones 1 0 2 2 2) #:size 1) '(float32 (1 0 1 1 1))))

  (test-case "area to lengths of one is the mean, NaN of no elements"
    (check-true (nan? (item (interpolate (ones 1 1 0) #:size 1 #:mode 'area))))
    (check-true (nan? (item (interpolate (ones 1 1 0 2) #:size '(1 1) #:mode 'area)))))

  (test-case "law 20: a length by its scale is rounded down, in doubles"
    (for* ([n (in-range 1 13)] [scale (in-list '(1/3 0.7 1.1 2.6))])
      (define t (ones 1 1 n))
      (define expected (exact-floor (* n (real->double-flonum scale))))
      (define (resized) (interpolate t #:scale-factor scale))
      (if (zero? expected)
          (check-exn #rx"none may be 0" resized)
          (check-equal? (shape (resized)) (list 1 1 expected))))
    (check-equal? (shape (interpolate (ones 1 1 9) #:scale-factor 1/3)) '(1 1 3))
    (check-equal? (shape (interpolate image #:scale-factor '(2 1/2))) '(1 1 6 2)))

  (test-case "law 21: interpolate's values"
    (define m (tensor '((((1.0 2.0) (3.0 4.0))))))
    (check-near (interpolate m #:size 3 #:mode 'bilinear)
                '(float32 (1 1 3 3) (1.0 1.5 2.0 2.0 2.5 3.0 3.0 3.5 4.0)))
    (check-near (interpolate m #:size 4 #:mode 'bilinear #:align-corners? #t)
                (contents (interpolate m #:scale-factor 2 #:mode 'bilinear #:align-corners? #t)))
    (check-contents (interpolate m #:scale-factor 2)
                    '(float32 (1 1 4 4) (1.0 1.0 2.0 2.0 1.0 1.0 2.0 2.0
                                         3.0 3.0 4.0 4.0 3.0 3.0 4.0 4.0)))
    (check-contents (interpolate m #:size '(1 2) #:mode 'area) '(float32 (1 1 1 2) (2.0 3.0)))
    (define shrunk (interpolate (reals 1 1 10) #:scale-factor 0.7 #:mode 'linear))
    (check-equal? (shape shrunk) '(1 1 7))
    (check-near (narrow shrunk 2 0 2) '(float32 (1 1 2) (0.2142857 1.6428572)))
    (define step (tensor '((((0.0 0.0 0.0 8.0))))))
    (check-near (interpolate step #:size '(1 2) #:mode 'bilinear) '(float32 (1 1 1 2) (0.0 4.0)))
    (check-near (interpolate step #:size '(1 2) #:mode 'bilinear #:antialias? #t)
                '(float32 (1 1 1 2) (0.0 3.4285714)))
    (check-near (interpolate step #:size '(1 2) #:mode 'bicubic) '(float32 (1 1 1 2) (0.0 4.0)))
    (check-near (interpolate step #:size '(1 2) #:mode 'bicubic #:antialias? #t)
                '(float32 (1 1 1 2) (-0.2975207 3.6694214)))
    (check-contents (interpolate (tensor '((((1 3)))) #:dtype 'uint8) #:scale-factor 2)
                    '(uint8 (1 1 2 4) (1 1 3 3 1 1 3 3))))

  (define refusals
    (let ([v (tensor '(1.0 2.0 3.0))] [m (reals 2 3)] [whole (integers 2 3)])
      `((elu ,(lambda () (elu whole)) ,(lambda () (elu (> m 1))) ,(lambda () (elu m #:alpha 'x)))
        (softplus ,(lambda () (softplus whole)) ,(lambda () (softplus (> m 1))))
        (cosine-similarity ,(lambda () (cosine-similarity whole whole))
                           ,(lambda () (cosine-similarity m m 2))
                           ,(lambda () (cosine-similarity v v))
                           ,(lambda () (cosine-similarity m m 1 #:eps -1e-8)))
        (pixel-shuffle ,(lambda () (pixel-shuffle (ones 1 3 2 2) 2))
                       ,(lambda () (pixel-shuffle (ones 4 4) 2))
                       ,(lambda () (pixel-shuffle (ones 1 4 2 2) 0)))
        (avg-pool1d ,(lambda () (avg-pool1d v 2)) ,(lambda () (avg-pool1d image 2))
                    ,(lambda () (avg-pool1d m 0)) ,(lambda () (avg-pool1d m 2 #:stride 0))
                    ,(lambda () (avg-pool1d m 3 #:padding 2)))
        (avg-pool2d ,(lambda () (avg-pool2d image 0)) ,(lambda () (avg-pool2d image 2 #:stride 0))
                    ,(lambda () (avg-pool2d image '(4 3) #:padding '(2 2)))
                    ,(lambda () (avg-pool2d image 3 #:padding -1))
                    ,(lambda () (avg-pool2d image 3 #:padding 2)))
        (adaptive-avg-pool2d ,(lambda () (adaptive-avg-pool2d image #f))
                             ,(lambda () (adaptive-avg-pool2d image -1))
                             ,(lambda () (adaptive-avg-pool2d image '(2)))
                             ,(lambda () (adaptive-avg-pool2d (tensor 1.0) 1))
                             ,(lambda () (adaptive-avg-pool2d (ones 3 3) '(#f 2)))
                             ,(lambda () (adaptive-avg-pool2d (ones 1 1 1 1 1) 1))
                             ,(lambda () (adaptive-avg-pool2d image '(2 -1))))
        (pad ,(lambda () (pad m '(1))) ,(lambda () (pad v '(1 1 1 1)))
             ,(lambda () (pad v '(-2 -2))) ,(lambda () (pad v '(-4 3)))
             ,(lambda () (pad v '(1 1) #:mode 'reflect))
             ,(lambda () (pad m '(0 3) #:mode 'reflect))
             ,(lambda () (pad m '(1 1) #:mode 'reflect #:value 5))
             ,(lambda () (pad m '() #:mode 'replicate))
             ,(lambda () (pad (ones 1 1 2 2 2 2) '(1 1 1 1 1 1 1 1) #:mode 'replicate))
             ,(lambda () (pad m '(4 0) #:mode 'circular))
             ,(lambda () (pad m '(-3 1) #:mode 'circular))
             ,(lambda () (pad m '(2 -2) #:mode 'circular))
             ,(lambda () (pad m '(1 1) #:mode 'edge))
             ,(lambda () (pad (to whole 'uint8) '(1 1) #:value 300))
             ,(lambda () (pad (to whole 'uint8) '(-1 1) #:value -1))
             ,(lambda () (pad whole '(1 1) #:value +nan.0))
             ,(lambda () (pad (ones 1 3 3 3) '(-3 0 0 0 0 0) #:mode 'reflect))
             ,(lambda () (pad (ones 1 1 3 3 3) '(1 1 -2 -1 1 1) #:mode 'reflect))
             ,(lambda () (pad whole '(1 1) #:value (sub1 (expt 2 63)))))
        (interpolate ,(lambda () (interpolate image))
                     ,(lambda () (interpolate image #:size 2 #:scale-factor 2))
                     ,(lambda () (interpolate m #:size 2))
                     ,(lambda () (interpolate (ones 1 1 1 1 1 1) #:size 2))
                     ,(lambda () (interpolate image #:size 2 #:mode 'linear))
                     ,(lambda () (interpolate line #:size 2 #:mode 'bilinear))
                     ,(lambda () (interpolate image #:size '(2)))
                     ,(lambda () (interpolate image #:scale-factor '(2 2 2)))
                     ,(lambda () (interpolate image #:size 2 #:align-corners? #f))
                     ,(lambda () (interpolate image #:size 2 #:antialias? #t))
                     ,(lambda () (interpolate (ones 1 1 2) #:scale-factor 0.1))
                     ,(lambda () (interpolate (ones 1 1 0) #:size 2))
                     ,(lambda () (interpolate (ones 1 1 0) #:size 0 #:mode 'area))
                     ,(lambda () (interpolate image #:scale-factor 0))
                     ,(lambda () (interpolate image #:size 0))
                     ,(lambda () (interpolate image #:scale-factor -0.1 #:mode 'area))
                     ,(lambda () (interpolate (ones 1 0 2 2 2) #:size 0 #:mode 'area))
                     ,(lambda () (interpolate (integers 1 1 2 2 2) #:size 0 #:mode 'area))
                     ,(lambda () (interpolate (integers 1 1 2 2) #:size 1 #:mode 'area))
                     ,(lambda () (interpolate (integers 0 2 4 2) #:size 1 #:mode 'area))
                     ,(lambda () (interpolate (integers 1 0 4 2) #:size 1 #:mode 'area))
                     ,(lambda () (interpolate (integers 0 2 4) #:size 1 #:mode 'area))
                     ,(lambda () (interpolate (ones 1 1 0 2) #:size '(1 2) #:mode 'area))
                     ,(lambda () (interpolate image #:scale-factor (expt 10 400)))
                     ,(lambda () (interpolate image #:scale-factor 1e308 #:mode 'area))
                     ,(lambda () (interpolate image #:scale-factor (list 1 1e19)))
                     ,(lambda () (interpolate image #:scale-factor +inf.0))
                     ,(lambda () (interpolate image #:size 2.5))))))

  (test-case "law 43: what an op cannot take is refused, blaming the caller"
    (check-refusals "spatial-ops-test" refusals))

  (test-case "law 44: gradients agree with finite differences"
    (define x (tensor '((0.3 -0.7 1.1) (2.2 -1.4 0.9))))
    (define y (tensor '((-0.2 0.5 0.6) (1.0 1.7 -0.8))))
    (check-true (gradcheck elu (list x)))
    (check-true (gradcheck (lambda (x) (elu x #:alpha 0.5)) (list x)))
    (check-true (gradcheck (lambda (x) (softplus x #:beta 2)) (list x)))
    (check-true (gradcheck cosine-similarity (list x y)))
    (check-true (gradcheck (lambda (t) (pixel-shuffle t 2)) (list (reals 1 4 1 2))))
    (check-true (gradcheck (lambda (t) (avg-pool1d t 2 #:stride 1 #:padding 1)) (list x)))
    (check-true (gradcheck (lambda (t) (adaptive-avg-pool2d t '(2 #f))) (list image)))
    (for ([mode (in-list '(constant reflect replicate circular))])
      (check-true (gradcheck (lambda (t) (pad t '(1 2) #:mode mode)) (list x))
                  (symbol->string mode)))
    (for ([resizing (in-list resizings)])
      (match-define (list mode t) resizing)
      (check-true (gradcheck (lambda (t) (interpolate t #:scale-factor 1.7 #:mode mode)) (list t))
                  (format "~a ~a" mode (shape t)))))

  (define calls
    (append
     (list elu
           softplus
           (lambda (x) (cosine-similarity x x))
           (lambda (x) (pixel-shuffle x 2))
           (lambda (x) (avg-pool1d (ref x 0) 2))
           (lambda (x) (avg-pool2d x 2))
           (lambda (x) (adaptive-avg-pool2d x '(#f 1)))
           (lambda (x) (pad x '(1 1))))
     (for/list ([mode (in-list '(reflect replicate circular))])
       (lambda (x) (pad x '(1 1 1 1) #:mode mode)))
     (for/list ([mode (in-list '(nearest nearest-exact area bilinear bicubic))])
       (lambda (x) (interpolate x #:scale-factor 1.5 #:mode mode)))))

  (for ([(f position) (in-indexed calls)])
    (bounded-test (format "law 46: a thousand calls leave nothing, case ~a" position)
      (define x (ones 1 4 4 4))
      (check-nothing-stays 1000 65536 (lambda () (f x)))))

  ;; racket's own blame report keeps a few hundred bytes for each violation
  (bounded-test "law 46: a hundred refused calls leave no tensor"
    (define x (ones 4 4))
    (check-nothing-stays 100 65536
                         (lambda () (check-exn exn:fail:contract? (lambda () (pad x '(1))))))))
