#lang racket/base

(require (only-in racket/flonum flsingle)
         rackunit
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt"
                  * + arange index-select make-generator manual-seed! randn tensor tensor->list)
         (only-in "../../nn.rkt"
                  BatchNorm1d Dropout Flatten Linear Sequential adamw cross-entropy parameters)
         "../../train.rkt"
         (only-in "comparable.rkt" host-bytes)
         (only-in "trainer-kit.rkt" apply-keywords))

(provide check-logged
         classes
         direct-scores
         images
         indexed-loader
         labels-of
         Noisy
         pictures
         seed!
         tiny-evaluator
         tiny-fit)

(define classes 4)

(define (labels-of n)
  (for/list ([i (in-range n)]) (modulo i classes)))

(define (pictures n generator [labels (labels-of n)])
  (define centres (randn classes 1 2 2 #:generator (make-generator 5)))
  (+ (index-select centres 0 (tensor labels))
     (* 0.5 (randn n 1 2 2 #:generator generator))))

(define (labelled n seed)
  (tensor-dataset (pictures n (make-generator seed)) (tensor (labels-of n))))

(define images (labelled 48 6))

(define-trainer Noisy (net head sink)
  (define-init (s)
    (set! net (Sequential (Flatten) (Linear 4 8) (BatchNorm1d 8) (Dropout #:p 0.5)))
    (set! head (Linear 8 classes))
    (set! sink s))
  (define-forward (x) (net x))
  (define-optimizers (adamw (parameters net) #:lr 0.1))
  (define-training-step (x y i)
    (define loss (~> (net x) head (cross-entropy y)))
    (set-box! sink (cons (list (host-bytes loss) (tensor->list i)) (unbox sink)))
    loss)
  (define-validation-step (x y _i) (log! 'val-loss (~> (net x) head (cross-entropy y))))
  (define-test-step (x y _i) (log! 'test-loss (~> (net x) head (cross-entropy y))))
  (define-predict-step (x _y _i) (net x)))

(define (indexed-loader n #:generator [g #f] #:shuffle? [shuffle? #t])
  (dataloader (tensor-dataset (pictures n (make-generator 7)) (tensor (labels-of n)) (arange n))
              #:batch-size 4 #:shuffle? shuffle? #:generator g))

(define tiny-protocol
  '((#:k . 5) (#:max-iter . 10) (#:pool . #f) (#:select-per-class . 4)
    (#:weight-decays . (1e-4 1e-2))))

(define ((with-defaults defaults proc) kws vals . positional)
  (define given (map cons kws vals))
  (define defaulted (filter (lambda (d) (~> (car d) (assq given) not)) defaults))
  (apply apply-keywords proc (append given defaulted) positional))

(define tiny-evaluator
  (make-keyword-procedure (with-defaults tiny-protocol probe-evaluator)))

(define tiny-fit
  (make-keyword-procedure
   (lambda (kws vals [tr (Noisy (box '()))])
     ((with-defaults '((#:logger . #f)) fit) kws vals tr (indexed-loader 16)))))

(define (direct-scores features #:split-seed [seed 0] #:k [k 5] #:temperature [t 0.07])
  (define-values (fit-set select-set) (probe-split features #:select-per-class 4 #:seed seed))
  (define p (linear-probe fit-set select-set #:weight-decays '(1e-4 1e-2) #:max-iter 10))
  (hasheq 'train-acc (probe-accuracy p fit-set)
          'val-acc (probe-accuracy p select-set)
          'knn-train-acc (knn-accuracy fit-set #:k k #:temperature t)
          'knn-val-acc (knn-accuracy fit-set select-set #:k k #:temperature t)
          'weight-decay (linear-probe-weight-decay p)))

(define (seed! n)
  (manual-seed! n)
  (random-seed n))

(define (check-logged r prefix want)
  (for ([(key v) (in-hash want)])
    (define name (format "~a~a" prefix key))
    (check-equal? (run-metric r (string->symbol name)) (flsingle (real->double-flonum v)) name)))
