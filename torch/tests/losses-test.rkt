#lang racket/base

(module+ test
  (require (only-in racket/list remove-duplicates)
           (only-in racket/match match-define)
           (only-in racket/string string-split)
           rackunit
           "../main.rkt"
           "../nn.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/child.rkt" run-child)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/tensor-contents.rkt" check-contents check-near contents)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr)
           (only-in "private/within.rkt" bounded-test))

  (define (drawn64 . dims)
    (randn dims #:dtype 'float64 #:generator (make-generator (apply + dims))))

  (test-case "law 25: mse-loss is the mean of a squared difference"
    (define (check-mean x y)
      (define d (- x y))
      (define expected (mean (* d d)))
      (check-near (mse-loss x y) expected (* 1e-6 (item expected))))
    (manual-seed! 0)
    (for ([dims (in-list '((3) (7) (4 5) (64) (2 3 5) (1000) (33 65)))])
      (check-mean (* 3 (apply randn dims)) (apply randn dims)))
    (call-with-quiet-stderr (lambda () (check-mean (randn 4 1) (randn 4)))))

  (define (half-dtypes)
    (define x (ones 2 3 #:dtype 'bfloat16))
    (define classes (tensor '(0 2)))
    (for/hasheq ([(name loss)
                  (in-hash
                   (hasheq 'mse-loss (mse-loss x x)
                           'l1-loss (l1-loss x x)
                           'smooth-l1-loss (smooth-l1-loss x x)
                           'huber-loss (huber-loss x x)
                           'kl-div (kl-div x x #:reduction 'sum)
                           'binary-cross-entropy (binary-cross-entropy x x)
                           'binary-cross-entropy-with-logits (binary-cross-entropy-with-logits x x)
                           'cross-entropy (cross-entropy x classes)
                           'nll-loss (nll-loss x classes)))])
      (values name (dtype loss))))

  (test-case "law 26: autocast takes a loss in float32"
    (define cast (with-autocast #:device 'cpu (half-dtypes)))
    (check-equal? (remove-duplicates (hash-values cast)) '(float32))
    (check-equal? (hash-ref (half-dtypes) 'mse-loss) 'bfloat16)
    (when (python-torch-available?)
      (check-equal? (for/hasheq ([(name d) (in-hash cast)]) (values name (symbol->string d)))
                    (hash-ref (python-check "autocast_cpu.py") 'loss_dtypes))))

  (define frames (drawn64 5 3 4))
  (define labels (tensor '((1 2) (3 0) (2 2))))
  (define label-lengths '(2 1 2))

  (define (ctc frames targets #:reduction [reduction 'mean])
    (ctc-loss (log-softmax frames 2) targets
              #:input-lengths '(5 5 4) #:target-lengths label-lengths
              #:reduction reduction))

  (define rows
    (let* ([x (drawn64 2 3)]
           [p (~> (drawn64 3 2) T sigmoid)]
           [logits (drawn64 4 3)]
           [classes (tensor '(2 0 1 2))])
      (list (list mse-loss x p)
            (list l1-loss x p)
            (list smooth-l1-loss x p)
            (list huber-loss x p)
            (list kl-div (log (sigmoid x)) p)
            (list binary-cross-entropy (sigmoid x) p)
            (list binary-cross-entropy-with-logits x p)
            (list cross-entropy logits classes)
            (list cross-entropy logits (softmax (drawn64 4 3) 0))
            (list nll-loss logits classes)
            (list ctc frames labels))))

  (test-case "law 22: 'sum and 'mean reduce what 'none answers"
    (for ([row (in-list rows)])
      (match-define (list loss input target) row)
      (define who (format "~a" (object-name loss)))
      (define (reduced reduction)
        (call-with-quiet-stderr (lambda () (loss input target #:reduction reduction))))
      (define each (reduced 'none))
      (define averaged
        (mean (if (eq? loss ctc) (/ each (tensor label-lengths)) each)))
      (check-= (item (reduced 'sum)) (item (sum each)) 1e-12 who)
      (check-= (item (reduced 'mean)) (item averaged) 1e-12 who)
      (define by-default (call-with-quiet-stderr (lambda () (loss input target))))
      (check-equal? (item by-default) (item (reduced 'mean)) who)))

  (test-case "law 22: a weight moves the mean of cross-entropy and nll-loss"
    (define logits (tensor '((1.0 2.0 3.0) (1.0 0.0 0.0))))
    (define classes (tensor '(2 0)))
    (define weight (tensor '(1.0 2.0 3.0)))
    (for ([loss (in-list (list cross-entropy nll-loss))])
      (define (reduced reduction)
        (loss logits classes #:weight weight #:reduction reduction))
      (check-near (reduced 'sum) (sum (reduced 'none)))
      (check-near (reduced 'mean) (/ (reduced 'sum) 4))))

  (define y (tensor '(1.0 2.0 3.0)))
  (define target (tensor '(1.0 2.5 6.0)))

  (test-case "law 23: the pointwise losses' values"
    (define (check-each loss expected)
      (check-contents loss (list 'float32 '(3) expected)))
    (check-each (mse-loss y target #:reduction 'none) '(0.0 0.25 9.0))
    (check-each (l1-loss y target #:reduction 'none) '(0.0 0.5 3.0))
    (check-each (smooth-l1-loss y target #:reduction 'none) '(0.0 0.125 2.5))
    (check-each (huber-loss y target #:reduction 'none #:delta 2) '(0.0 0.125 4.0))
    (check-each (smooth-l1-loss y target #:reduction 'none #:beta 2) '(0.0 0.0625 2.0)))

  (test-case "law 24: smooth-l1-loss is l1-loss at 0, and huber-loss over its width"
    (for ([reduction (in-list '(none mean sum))])
      (check-near (smooth-l1-loss y target #:beta 0 #:reduction reduction)
                  (l1-loss y target #:reduction reduction))
      (for ([width (in-list '(1/2 1 2.5))])
        (check-near (huber-loss y target #:delta width #:reduction reduction)
                    (* width (smooth-l1-loss y target #:beta width #:reduction reduction))))))

  (test-case "law 27: kl-div"
    (define p (softmax (tensor '((0.0 1.0 2.0) (3.0 0.0 1.0))) 1))
    (define q (softmax (tensor '((1.0 1.0 0.0) (0.0 2.0 1.0))) 1))
    (check-near (kl-div (log p) p #:reduction 'sum) 0.0)
    (define total (kl-div (log p) q #:reduction 'sum))
    (check-near (kl-div (log p) q #:reduction 'batchmean) (/ total 2))
    (check-near (call-with-quiet-stderr (lambda () (kl-div (log p) q))) (/ total 6))
    (for ([reduction (in-list '(none sum batchmean))])
      (check-near (kl-div (log p) (log q) #:log-target? #t #:reduction reduction)
                  (kl-div (log p) q #:reduction reduction)))
    (check-near (kl-div (log-softmax (tensor '((0.0 1.0))) 1) (tensor '((0.5 0.5)))
                        #:reduction 'batchmean)
                0.12011446)
    (check-near (kl-div (tensor 0.0) (tensor 1.0) #:reduction 'batchmean) 0.0))

  (test-case "law 28: binary-cross-entropy"
    (define x (tensor '((-3.0 0.5) (2.0 0.0))))
    (define t (tensor '((0.0 1.0) (0.25 0.5))))
    (define weight (tensor '(1.0 3.0)))
    (for ([reduction (in-list '(none mean sum))])
      (check-near (binary-cross-entropy (sigmoid x) t #:reduction reduction #:weight weight)
                  (binary-cross-entropy-with-logits x t #:reduction reduction #:weight weight)))
    (check-equal? (item (binary-cross-entropy (tensor '(0.0)) (tensor '(1.0)))) 100.0))

  (define float-dtypes '(float16 bfloat16 float32 float64))

  (test-case "binary-cross-entropy-with-logits takes two float dtypes and has the targets'"
    (define x (tensor '((-3.0 0.5) (2.0 0.0))))
    (define t (tensor '((0.0 1.0) (0.25 0.5))))
    (define expected (item (binary-cross-entropy-with-logits x t)))
    (for* ([given (in-list float-dtypes)] [wanted (in-list float-dtypes)])
      (check-near (binary-cross-entropy-with-logits (to x given) (to t wanted))
                  `(,wanted () (,expected))
                  0.005))
    (with-autocast #:device 'cpu
      (check-near (binary-cross-entropy-with-logits x (to t 'bfloat16)) expected)))

  (define broadcasting-losses (list mse-loss l1-loss smooth-l1-loss huber-loss))

  (test-case "law 33: shapes that differ broadcast, and so do the gradients"
    (define column (drawn64 3 1))
    (define row (drawn64 4))
    (define nothing (zeros 3 4 #:dtype 'float64))
    (define-values (wide tall) (values (+ column nothing) (+ row nothing)))
    (for ([loss (in-list broadcasting-losses)])
      (call-with-quiet-stderr
       (lambda ()
         (for ([reduction (in-list '(none mean sum))])
           (check-equal? (contents (loss column row #:reduction reduction))
                         (contents (loss wide tall #:reduction reduction))))
         (check-true (gradcheck loss (list column row)) (format "~a" (object-name loss)))))))

  (define (warnings-of . body)
    (define-values (status _answer said)
      (run-child `(begin
                    (require (only-in torch cpu-device manual-seed! ones tensor)
                             (only-in torch/nn huber-loss kl-div l1-loss mse-loss smooth-l1-loss))
                    (define column (ones 4 1))
                    (define row (ones 4))
                    (define (refused loss)
                      (with-handlers ([exn:fail? void]) (loss row (ones 3)) (error "taken")))
                    ,@body
                    (write 'done))))
    (check-equal? status 0)
    (string-split said "\n"))

  (define (warning who)
    (regexp (format "^rktorch: ~a: the shapes [(]4 1[)] and [(]4[)] differ" who)))

  (test-case "law 33: the first call whose shapes differ warns on stderr, once for each loss"
    (define said
      (warnings-of '(for* ([_ (in-range 3)] [loss (list mse-loss l1-loss smooth-l1-loss huber-loss)])
                      (loss column row))))
    (check-equal? (length said) 4)
    (for ([line (in-list said)]
          [who (in-list '(mse-loss l1-loss smooth-l1-loss huber-loss))])
      (check-regexp-match (warning who) line)))

  (test-case "a call whose shapes do not broadcast says nothing and leaves the warning"
    (define said
      (warnings-of '(for-each refused (list mse-loss l1-loss smooth-l1-loss huber-loss kl-div))
                   '(mse-loss column row)
                   '(kl-div row row)))
    (check-equal? (length said) 2)
    (check-regexp-match (warning 'mse-loss) (car said)))

  (test-case "a warning that cannot be written does not fail the loss"
    (check-equal? (warnings-of '(define closed (open-output-string))
                               '(close-output-port closed)
                               '(parameterize ([current-error-port closed])
                                  (mse-loss column row)
                                  (kl-div row row)))
                  '()))

  (test-case "a break gets through a warning whose port blocks"
    (check-equal? (warnings-of '(define-values (_in full) (make-pipe 1))
                               '(define outcome #f)
                               '(define (warned-loss)
                                  (with-handlers ([exn:break? (lambda (_e) (set! outcome 'broken))])
                                    (mse-loss column row)
                                    (set! outcome 'answered)))
                               '(define warning
                                  (parameterize ([current-error-port full]) (thread warned-loss)))
                               '(let loop ()
                                  (when (zero? (pipe-content-length full)) (sleep) (loop)))
                               '(break-thread warning)
                               '(thread-wait warning)
                               '(unless (eq? outcome 'broken) (error "the break was swallowed")))
                  '()))

  (test-case "law 33: threads that race to warn print one whole line for each loss"
    (define said
      (warnings-of '(for ([loss (list mse-loss l1-loss smooth-l1-loss huber-loss)])
                      (define gate (make-semaphore 0))
                      (define threads
                        (for/list ([_ (in-range 8)])
                          (thread (lambda () (semaphore-wait gate) (loss column row))
                                  #:pool 'own)))
                      (for ([_ (in-list threads)]) (semaphore-post gate))
                      (for-each thread-wait threads))))
    (check-equal? (length said) 4)
    (for ([line (in-list said)]
          [who (in-list '(mse-loss l1-loss smooth-l1-loss huber-loss))])
      (check-regexp-match (warning who) line)))

  (test-case "law 33: a call overtaken between reading the claim and taking it says nothing"
    (define said
      (warnings-of '(require (only-in (submod torch/foreign/raw/cas private) site-cas))
                   '(define primitive (unbox site-cas))
                   '(define overtaken? #f)
                   '(define (overtake site target old new)
                      (when (and (eq? site 'claim) (eq? new #t) (not overtaken?))
                        (set! overtaken? #t)
                        (mse-loss column row))
                      (primitive site target old new))
                   '(set-box! site-cas overtake)
                   '(mse-loss column row)
                   '(unless overtaken? (error "no claim was taken"))))
    (check-equal? (length said) 1)
    (check-regexp-match (warning 'mse-loss) (car said)))

  (test-case "law 33: kl-div warns of 'mean alone, and equal shapes say nothing"
    (define said
      (warnings-of '(for ([loss (list mse-loss l1-loss smooth-l1-loss huber-loss)])
                      (loss row row))
                   '(for ([reduction '(none sum batchmean)])
                      (kl-div row row #:reduction reduction))
                   '(kl-div row row)
                   '(kl-div row row #:reduction 'mean)))
    (check-equal? (length said) 1)
    (check-regexp-match #rx"^rktorch: kl-div: .*'batchmean" (car said)))

  (define logits (tensor '((1.0 2.0 3.0) (1.0 0.0 0.0))))
  (define classes (tensor '(2 0)))

  (test-case "law 29: cross-entropy is nll-loss over log-softmax, at every rank"
    (define weight (tensor '(1.0 2.0 0.5) #:dtype 'float64))
    (for* ([row (in-list '(((3) 0)
                           ((4 3) (2 0 1 2))
                           ((4 3 2) ((0 1) (2 0) (1 1) (2 2)))
                           ((2 3 2 2) (((0 1) (2 0)) ((1 1) (0 2))))))]
           [weight (in-list (list #f weight))]
           [ignored (in-list '(-100 1))]
           [reduction (in-list '(none mean sum))])
      (match-define (list dims classes) row)
      (define x (apply drawn64 dims))
      (define targets (tensor classes))
      (define class-dim (min 1 (sub1 (length dims))))
      (define (reduced loss x)
        (loss x targets #:weight weight #:ignore-index ignored #:reduction reduction))
      (define got (reduced cross-entropy x))
      (check-within (contents got)
                    (contents (reduced nll-loss (log-softmax x class-dim)))
                    1e-6
                    (format "~s ~a ~a ~a" dims weight ignored reduction))
      (check-equal? (shape got) (if (eq? reduction 'none) (shape targets) '()))))

  (test-case "law 30: a class is the one-hot distribution of its probability"
    (define hot (tensor '((0.0 0.0 1.0) (1.0 0.0 0.0))))
    (define weight (tensor '(1.0 2.0 3.0)))
    (for* ([smoothing (in-list '(0 0.1))] [reduction (in-list '(none mean sum))])
      (define (smoothed targets)
        (cross-entropy logits targets #:label-smoothing smoothing #:reduction reduction))
      (check-near (smoothed hot) (smoothed classes)))
    (define (weighted targets reduction)
      (cross-entropy logits targets #:weight weight #:reduction reduction))
    (check-near (weighted hot 'sum) (weighted classes 'sum))
    (check-near (weighted hot 'mean) (/ (weighted classes 'sum) 2))
    (check-near (weighted classes 'mean) (/ (weighted classes 'sum) 4))
    (check-near (cross-entropy logits (tensor '((0.0 0.0 1.0) (0.5 0.5 0.0)))) 0.72952527))

  (test-case "law 31: cross-entropy's values"
    (check-near (cross-entropy logits classes) 0.4795253)
    (check-near (cross-entropy logits classes #:weight (tensor '(1.0 2.0 3.0))) 0.4435656)
    (check-near (cross-entropy logits classes #:ignore-index 0) 0.4076059)
    (check-near (cross-entropy logits classes #:label-smoothing 0.1) 0.5628586)
    (check-equal? (contents (cross-entropy logits (to classes 'uint8)))
                  (contents (cross-entropy logits classes)))
    (check-equal? (item (cross-entropy logits (tensor '(1 1)) #:ignore-index 1)) +nan.0)
    (check-near (cross-entropy (ref logits 1) (tensor 0)) 0.5514447)
    (check-equal? (contents (cross-entropy (ref logits 1) (tensor '(0))))
                  (contents (cross-entropy (ref logits 1) (tensor 0)))))

  (test-case "a uint8 target is taken at every rank"
    (define x (drawn64 2 3 2 2))
    (define targets (tensor '(((0 1) (2 0)) ((1 1) (0 2)))))
    (for ([loss (in-list (list cross-entropy nll-loss))])
      (check-equal? (contents (loss x (to targets 'uint8))) (contents (loss x targets)))))

  (test-case "a weight of any dtype weighs class probabilities"
    (define weights (tensor '(1.0 2.0 3.0)))
    (define hot (tensor '((0.0 0.0 1.0) (0.5 0.5 0.0))))
    (for ([smoothing (in-list '(0 0.1))])
      (define (weighted weight)
        (cross-entropy logits hot #:weight weight #:label-smoothing smoothing))
      (define expected (item (weighted weights)))
      (for ([weight-dtype (in-list '(float64 float16 bfloat16 int64 uint8))]
            [loss-dtype (in-list '(float64 float32 float32 float32 float32))])
        (check-near (weighted (to weights weight-dtype)) `(,loss-dtype () (,expected))))))

  (test-case "law 32: label smoothing mixes in the mean over the classes"
    (define smoothing 0.3)
    (define every-class
      (mean (stack (for/list ([c (in-range 3)]) (cross-entropy logits (tensor (list c c)))))))
    (check-near (cross-entropy logits classes #:label-smoothing smoothing)
                (+ (* (- 1 smoothing) (cross-entropy logits classes)) (* smoothing every-class)))
    (check-near (cross-entropy logits classes #:label-smoothing 1) every-class))

  (test-case "under autocast the losses take logits and a weight of other float dtypes"
    (define weight (tensor '(1.0 2.0 3.0)))
    (define half (to logits 'bfloat16))
    (with-autocast #:device 'cpu
      (check-near (cross-entropy half classes #:weight weight) 0.4435656)
      (check-near (binary-cross-entropy-with-logits half (zeros 2 3))
                  (binary-cross-entropy-with-logits logits (zeros 2 3)))))

  (define refusals
    (let ([v (tensor '(1.0 2.0 3.0))]
          [m (ones 2 3)]
          [whole (tensor '(1 2 3))]
          [logits (ones 2 3)]
          [classes (tensor '(2 0))]
          [weight (ones 3)])
      (define (class-refusals loss)
        (define (cast d) (lambda () (loss logits (to classes d))))
        (list (cast 'int8)
              (cast 'int16)
              (cast 'int32)
              (cast 'bool)
              (lambda () (loss logits (tensor '(2.7 0.2))))
              (lambda () (loss logits (ones 3 2)))
              (lambda () (loss logits (tensor '(0 1 2))))
              (lambda () (loss logits (tensor '((0 1 2) (0 1 2)))))
              (lambda () (loss (tensor 1.0) (tensor 0)))
              (lambda () (loss logits classes #:weight (ones 2)))
              (lambda () (loss logits classes #:weight (ones 1 3)))
              (lambda () (loss logits classes #:weight (ones 3 #:dtype 'float64)))
              (lambda () (loss logits classes #:weight (ones 3 #:dtype 'int64)))
              (lambda () (loss logits classes #:ignore-index (expt 2 63)))
              (lambda () (loss logits classes #:reduction 'average))
              (lambda () (loss logits classes #:reduction 'batchmean))))
      (define (reductions loss x t)
        (list (lambda () (loss x t #:reduction 'average))
              (lambda () (loss x t #:reduction 'batchmean))))
      (define (paired-refusals loss)
        (append (reductions loss v v)
                (list (lambda () (loss (ones 4) (ones 1)))
                      (lambda () (loss (ones 2 2) (ones 1 2)))
                      (lambda () (loss v whole))
                      (lambda () (loss whole whole))
                      (lambda () (loss v (to v 'uint8)))
                      (lambda () (loss v (to v 'bool)))
                      (lambda () (loss v v #:weight 2)))))
      (define (shape-refusals loss)
        (list (lambda () (loss v (ones 4)))
              (lambda () (loss m (ones 2)))
              (lambda () (loss m (ones 2 0)))))
      (define (pointwise-refusals loss)
        (append (reductions loss v v) (shape-refusals loss)))
      `((mse-loss ,@(pointwise-refusals mse-loss))
        (l1-loss ,@(pointwise-refusals l1-loss))
        (smooth-l1-loss ,@(pointwise-refusals smooth-l1-loss)
                        ,(lambda () (smooth-l1-loss v v #:beta -1)))
        (huber-loss ,@(pointwise-refusals huber-loss)
                    ,(lambda () (huber-loss v v #:delta 0)))
        (kl-div ,(lambda () (kl-div v v #:reduction 'average))
                ,@(shape-refusals kl-div)
                ,(lambda () (kl-div v whole))
                ,(lambda () (kl-div whole v)))
        (binary-cross-entropy ,@(paired-refusals binary-cross-entropy)
                              ,(lambda () (binary-cross-entropy v (to v 'float64))))
        (binary-cross-entropy-with-logits
         ,@(paired-refusals binary-cross-entropy-with-logits)
         ,(lambda () (binary-cross-entropy-with-logits v v #:pos-weight 2)))
        (cross-entropy ,@(class-refusals cross-entropy)
                       ,(lambda () (cross-entropy logits m #:ignore-index 1))
                       ,(lambda () (cross-entropy logits (to m 'int64)))
                       ,(lambda () (cross-entropy logits m #:weight (ones 1)))
                       ,(lambda () (cross-entropy logits m #:weight (ones 4)))
                       ,(lambda () (cross-entropy logits m #:weight (ones 1 3)))
                       ,(lambda () (cross-entropy logits classes #:label-smoothing 0.1
                                                  #:weight (ones 3 #:dtype 'float64)))
                       ,(lambda () (cross-entropy logits classes #:label-smoothing 1.5)))
        (nll-loss ,@(class-refusals nll-loss)
                  ,(lambda () (nll-loss logits m)))
        (ctc-loss ,@(reductions ctc frames labels)))))

  (test-case "law 43: what a loss cannot take is refused, blaming the caller"
    (check-refusals "losses-test" refusals))

  (test-case "law 44: gradients agree with finite differences"
    (for ([row (in-list rows)])
      (match-define (list loss input target) row)
      (define floats? (eq? 'float64 (dtype target)))
      (for ([reduction (in-list '(none mean sum))])
        (define (reduced input [target target])
          (loss input target #:reduction reduction))
        (check-true (call-with-quiet-stderr
                     (lambda () (gradcheck reduced (if floats? (list input target) (list input)))))
                    (format "~a ~a" (object-name loss) reduction)))))

  (for ([(row position) (in-indexed rows)])
    (match-define (list loss input target) row)
    (bounded-test (format "law 46: a thousand calls leave nothing, case ~a" position)
      (call-with-quiet-stderr
       (lambda () (check-nothing-stays 1000 65536 (lambda () (loss input target)))))))

  (bounded-test "law 46: broadcasting and a hundred refused calls leave no tensor"
    (define column (ones 4 1))
    (define row (ones 4))
    (call-with-quiet-stderr
     (lambda ()
       (check-nothing-stays 1000 65536 (lambda () (mse-loss column row)))
       (check-nothing-stays 100 65536
                            (lambda ()
                              (check-exn exn:fail:contract?
                                         (lambda () (cross-entropy column row)))))))))
