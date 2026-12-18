#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../main.rkt" * narrow reshape tensor tensor->list to-dtype zeros)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/online-world.rkt"
                    classes featured loader logged one-epoch val-pairs z-dim)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" bounded-test))

  (define-trainer Plain (net)
    (define-init () (set! net (Linear 4 z-dim)))
    (define-optimizers (sgd (parameters net) #:lr 0.0))
    (define-training-step (x _y _i) (mse-loss (net x) (* 0 (net x)))))

  (define-trainer Emitting (net emit)
    (define-init (e) (set! net (Linear 4 z-dim)) (set! emit e))
    (define-optimizers (sgd (parameters net) #:lr 0.0))
    (define-training-step (x _y _i)
      (define z (net x))
      (values (mse-loss z (* 0 z)) (emit z))))

  (define (online) (ssl-online-evaluator z-dim #:classes classes))

  (define (fractional n)
    (tensor (for/list ([i (in-range n)]) (+ 0.7 (modulo i classes)))))

  (define ((blames-test-with message) e)
    (and ((blames-caller? "ssl-online-evaluator-checks-test") e)
         (regexp-match? message (exn-message e))))

  (test-case "O13: a bad argument blames the caller"
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? #rx"ssl-online-evaluator\n.*required keyword: #:classes"
                                     (exn-message e))))
               (lambda () (ssl-online-evaluator z-dim))
               "a missing #:classes is Racket's application error, which carries no blame")
    (for ([call (in-list (list (lambda () (ssl-online-evaluator 0 #:classes classes))
                               (lambda () (ssl-online-evaluator z-dim #:classes 0))
                               (lambda () (ssl-online-evaluator z-dim #:classes classes #:lr 0))))]
          [i (in-naturals)])
      (check-exn (blames-caller? "ssl-online-evaluator-checks-test") call (format "case ~a" i))))

  (bounded-test "O13: features or labels the head cannot take blame the caller, default or not"
    (for ([case
           (in-list
            (list
             (list (lambda ()
                     (one-epoch (ssl-online-evaluator
                                 z-dim #:classes classes
                                 #:features (lambda (extra _x y _i)
                                              (values (reshape extra 2 2 -1) y)))))
                   #rx"online-features/c")
             (list (lambda ()
                     (one-epoch (ssl-online-evaluator
                                 z-dim #:classes classes
                                 #:features (lambda (extra _x y _i)
                                              (values extra (to-dtype y 'float32))))))
                   #rx"online-labels/c")
             (list (lambda ()
                     (fit (Emitting values) (loader 8 #:labels (fractional 8)) #:max-epochs 1
                          #:logger #f #:callbacks (list (online))))
                   #rx"online-labels/c")
             (list (lambda () (one-epoch (online) (Emitting (lambda (z) (to-dtype z 'int64)))))
                   #rx"online-features/c")
             (list (lambda () (one-epoch (online) (Emitting (lambda (_z) (zeros 0 z-dim)))))
                   #rx"online-features/c")
             (list (lambda ()
                     (one-epoch (ssl-online-evaluator
                                 z-dim #:classes classes
                                 #:val-features (lambda (out _x y _i)
                                                  (values out (to-dtype y 'float32))))
                                #:val (loader 4)))
                   #rx"online-labels/c")))]
          [i (in-naturals)])
      (match-define (list call message) case)
      (check-exn (blames-test-with message) call (format "case ~a" i))))

  (bounded-test "O14: a batch the head cannot read raises, naming the callback"
    (for ([case
           (in-list
            (list
             (list (lambda () (one-epoch (online) (Plain)))
                   #rx"return \\(values loss features\\) or pass #:features")
             (list (lambda () (one-epoch (ssl-online-evaluator 5 #:classes classes)))
                   #rx"z-dim")
             (list (lambda ()
                     (one-epoch (ssl-online-evaluator z-dim #:classes classes
                                                      #:features
                                                      (lambda (extra _x y _i)
                                                        (values extra (narrow y 0 0 2))))))
                   #rx"one label per")
             (list (lambda () (one-epoch (ssl-online-evaluator z-dim #:classes 1)))
                   #rx"classes")))]
          [i (in-naturals)])
      (match-define (list go message) case)
      (check-exn (lambda (e)
                   (and (exn:fail? e)
                        (regexp-match? #rx"^ssl-online-evaluator: " (exn-message e))
                        (regexp-match? message (exn-message e))))
                 go
                 (format "case ~a" i))))

  (define (label-at bad call)
    (define calls (box 0))
    (lambda (out _x y _i)
      (set-box! calls (add1 (unbox calls)))
      (match-define (cons _ rest) (tensor->list y))
      (values out (if (= (unbox calls) call) (tensor (cons bad rest)) y))))

  (define (range-checked #:train [train val-pairs] #:val [val val-pairs])
    (ssl-online-evaluator z-dim #:classes classes #:features train #:val-features val))

  (define (range-fit cb #:epochs [epochs 1])
    (fit (featured) (loader 8) #:val (loader 8) #:max-epochs epochs #:logger #f
         #:callbacks (list cb)))

  (define out-of-range #rx"^ssl-online-evaluator: a label is outside \\[0, classes\\)")

  (define (unchecked-bound e)
    (and (regexp-match? #rx"out of bounds" (exn-message e))
         (not (regexp-match? out-of-range (exn-message e)))))

  (bounded-test "O14: the first training and first validation batch check the range, past -100"
    (for ([make (in-list (list (lambda (bad) (range-checked #:train (label-at bad 1)))
                               (lambda (bad) (range-checked #:val (label-at bad 1)))))]
          [where (in-list '("training" "validation"))])
      (check-exn out-of-range (lambda () (range-fit (make classes)))
                 (format "a label of classes in the first ~a batch" where))
      (check-exn out-of-range (lambda () (range-fit (make -1)))
                 (format "a label of -1 in the first ~a batch" where))
      (check-not-exn (lambda () (range-fit (make -100)))
                     (format "-100, which cross-entropy ignores, in the first ~a batch" where))))

  (bounded-test "O14: only a fit's first training and first validation batch check the range"
    (check-exn unchecked-bound (lambda () (range-fit (range-checked #:train (label-at classes 2))))
               "the second training batch is left to cross-entropy")
    (check-exn unchecked-bound (lambda () (range-fit (range-checked #:val (label-at classes 2))))
               "the second validation batch is left to cross-entropy")
    (check-exn unchecked-bound
               (lambda () (range-fit (range-checked #:train (label-at classes 3)) #:epochs 2))
               "a later epoch's first batch is left to cross-entropy")
    (define again (range-checked #:train (label-at classes 3)))
    (range-fit again)
    (check-exn out-of-range (lambda () (range-fit again))
               "a second fit of the same callback checks its first batch"))

  (bounded-test "O15: two names log side by side, and one name twice is a clash"
    (define l (collecting-logger))
    (fit (featured) (loader 8) #:max-epochs 1 #:logger l #:log-every-n-steps 1
         #:callbacks (list (online) (ssl-online-evaluator z-dim #:classes classes #:name 'other)))
    (define rows (collecting-steps l))
    (check-equal? (length (logged rows 'online/train-acc)) 2)
    (check-equal? (length (logged rows 'other/train-loss)) 2)
    (check-exn #rx"state key"
               (lambda ()
                 (fit (featured) (loader 8) #:max-epochs 1 #:logger #f
                      #:callbacks (list (online) (online)))))))
