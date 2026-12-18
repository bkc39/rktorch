#lang racket/base

(require (only-in racket/match match)
         rackunit
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt"
                  * + / arange backward! current-generator detach index-select make-generator
                  manual-seed! randn
                  tensor tensor->list to to-dtype)
         (only-in "../../nn.rkt"
                  Dropout Linear Sequential adam adamw child-ref cross-entropy parameters step!
                  zero-grads!)
         "../../train.rkt"
         (only-in "comparable.rkt" comparable host-bytes layer-bytes)
         (only-in "trainer-kit.rkt" callback-state))

(provide classes
         event-log
         Featured
         featured
         head-of
         labels-of
         loader
         logged
         one-epoch
         points
         push!
         recording
         replay
         seed!
         trajectory-spy
         val-pairs
         z-dim)

(define classes 4)
(define z-dim 8)

(define (labels-of n)
  (for/list ([i (in-range n)]) (modulo i classes)))

(define (points n seed)
  (+ (index-select (randn classes 4 #:generator (make-generator 5)) 0 (tensor (labels-of n)))
     (* 0.5 (randn n 4 #:generator (make-generator seed)))))

(define (loader n #:batch-size [b 4] #:shuffle? [shuffle? #t] #:generator [g #f]
                #:labels [labels (tensor (labels-of n))])
  (dataloader (tensor-dataset (points n 7) labels (arange n))
              #:batch-size b #:shuffle? shuffle? #:generator g))

(define (never _epoch _batch) #f)

(define-trainer Featured (net head sink calls drop?)
  (define-init (s c #:drop [d never])
    (set! net (Sequential (Linear 4 z-dim) (Dropout #:p 0.25)))
    (set! head (Linear z-dim classes))
    (set! sink s)
    (set! calls c)
    (set! drop? d))
  (define-optimizers (adamw (append (parameters net) (parameters head)) #:lr 0.05))
  (define-training-step (x y i)
    (set-box! calls (add1 (unbox calls)))
    (define z (net x))
    (define loss (~> z head (cross-entropy y)))
    (set-box! sink (cons (list (host-bytes loss) (tensor->list i)) (unbox sink)))
    (log! 'train-loss loss)
    (if (drop? (run-epoch run) (run-batch-index run)) #f (values loss z)))
  (define-validation-step (x y _i)
    (set-box! calls (add1 (unbox calls)))
    (define z (net x))
    (log! 'val-loss (~> z head (cross-entropy y)))
    z))

(define (featured #:drop [drop never] #:sink [sink (box '())] #:calls [calls (box 0)])
  (Featured sink calls #:drop drop))

(define (val-pairs out _x y _i)
  (values out y))

(define (head-of cb) (child-ref cb "head"))

(define (seed! n)
  (manual-seed! n)
  (random-seed n))

(define (logged rows key)
  (for/list ([row (in-list rows)] #:when (hash-has-key? (cdr row) key))
    (hash-ref (cdr row) key)))

(define (one-epoch cb [tr (featured)] #:val [val #f])
  (fit tr (loader 8) #:val val #:max-epochs 1 #:logger #f #:callbacks (list cb)))

(define (event-log) (box '()))

(define (push! log e) (set-box! log (cons e (unbox log))))

(define ((recording log) extra _x y _i)
  (push! log (list 'micro (detach extra) y))
  (values extra y))

(define (trajectory-spy log cb)
  (lambda-callback #:state-key "trajectory"
                   #:on-train-epoch-start (lambda (_r) (push! log '(epoch)))
                   #:on-train-batch-end
                   (lambda (r . _)
                     (when (run-stepped? r)
                       (push! log (list 'step
                                        (layer-bytes (head-of cb))
                                        (~> (callback-state cb r)
                                            (hash-ref "optimizer_state")
                                            comparable)))))))

(define (replay events #:lr lr #:seed seed #:accumulate a #:device [dev #f])
  (define fresh (parameterize ([current-generator (make-generator seed)])
                  (Linear z-dim classes)))
  (define head (if dev (to fresh dev) fresh))
  (define opt (adam (parameters head) #:lr lr))
  (for/fold ([pending? #f] [skip? #f] [steps 0] #:result steps)
            ([e (in-list (reverse events))])
    (match e
      [(list 'epoch)
       (zero-grads! opt)
       (values #f #f steps)]
      [(list 'skip) (values pending? #t steps)]
      [(list 'micro z y)
       (~> (to-dtype z 'float32) head (cross-entropy y) (/ a) backward!)
       (values #t skip? steps)]
      [(list 'step bytes _adam)
       (when (and pending? (not skip?))
         (step! opt))
       (zero-grads! opt)
       (check-equal? (layer-bytes head) bytes (format "the head after window ~a" steps))
       (values #f #f (add1 steps))])))
