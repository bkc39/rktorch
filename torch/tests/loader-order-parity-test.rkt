#lang racket/base

(module+ test
  (require (only-in racket/list split-at)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader dataloader-length tensor-dataset)
           (only-in "../main.rkt" arange make-generator manual-seed! randn randperm tensor->list)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at)
           (only-in "private/within.rkt" bounded-test))

  (define-trainer Recording (net seen)
    (define-init (s) (set! net (Linear 1 1)) (set! seen s))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y i)
      (set-box! seen (cons (tensor->list i) (unbox seen)))
      (mse-loss (net x) y)))

  (define epochs 3)

  (struct config (rows workers drop-last?) #:transparent)

  (struct world (config trainer loader generator seen))

  (define (make-world c seed)
    (match-define (config rows workers drop-last?) c)
    (manual-seed! 0)
    (define g (make-generator seed))
    (define recorded (box '()))
    (world c
           (Recording recorded)
           (dataloader (tensor-dataset (randn rows 1) (randn rows 1) (arange rows #:dtype 'int64))
                       #:batch-size 2 #:shuffle? #t #:drop-last? drop-last? #:generator g
                       #:workers workers)
           g
           recorded))

  (define (key c)
    (match-define (config rows workers drop-last?) c)
    (string->symbol (format "n~aw~a~a" rows workers (if drop-last? "d" ""))))

  (define (expected j side c limit)
    (~> j
        (hash-ref side)
        (hash-ref (key c))
        (hash-ref (if limit (string->symbol (format "limit~a" limit)) 'all))))

  (define (by-epoch order per-epoch)
    (if (null? order)
        '()
        (let-values ([(epoch more) (split-at order per-epoch)])
          (cons epoch (by-epoch more per-epoch)))))

  (define (outcome w order-by-epoch)
    (hasheq 'epochs order-by-epoch
            'then (tensor->list (randperm (config-rows (world-config w))
                                          #:generator (world-generator w)))))

  (define (per-epoch w limit)
    (define n (dataloader-length (world-loader w)))
    (if limit (min limit n) n))

  (define (seen w)
    (~> w world-seen unbox reverse))

  (define (looped c limit)
    (define w (make-world c 11))
    (outcome w (for/list ([_e (in-range epochs)])
                 (for/list ([_k (in-range (or limit +inf.0))] [(_x _y i) (world-loader w)])
                   (tensor->list i)))))

  (define (fit-world! w limit #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
    (call-with-quiet-stderr
     (lambda ()
       (fit (world-trainer w) (world-loader w) #:max-epochs epochs #:logger #f
            #:limit-train-batches (or limit 1.0) #:callbacks callbacks
            #:ckpt-path ckpt-path))))

  (define (fitted c limit)
    (define w (make-world c 11))
    (void (fit-world! w limit))
    (outcome w (by-epoch (seen w) (per-epoch w limit))))

  (define (resumed c epoch batch)
    (with-temporary-directory (dir #:template "walk-~a")
      (define stopped (make-world c 11))
      (check-exn #rx"planned"
                 (lambda ()
                   (fit-world! stopped #f
                               #:callbacks (list (on-exception-checkpoint #:dirpath dir)
                                                 (failing-at epoch batch)))))
      (define w (make-world c 5))
      (void (fit-world! w #f #:ckpt-path (build-path dir "on_exception.ckpt")))
      (outcome w (by-epoch (append (seen stopped) (seen w)) (per-epoch w #f)))))

  (define configs
    (for*/list ([rows (in-list '(16 15))] [workers (in-list '(0 2))] [drop-last? (in-list '(#f #t))])
      (config rows workers drop-last?)))

  (define (label c what)
    (match-define (config rows workers drop-last?) c)
    (format "#665: ~a, ~a rows, #:workers ~a~a" what rows workers
            (if drop-last? ", #:drop-last? #t" "")))

  (define (loop-rows j)
    (for ([c (in-list configs)])
      (bounded-test (label c "a for over the loader, as over a DataLoader")
        (check-equal? (looped c #f) (expected j 'loop c #f)))
      (bounded-test (label c "a for that stops after 3 and after 5 batches")
        (for ([limit (in-list '(3 5))])
          (check-equal? (looped c limit) (expected j 'loop c limit) (format "~a batches" limit))))))

  (define (fit-rows j)
    (for ([c (in-list configs)])
      (bounded-test (label c "fit, as Lightning's")
        (check-equal? (fitted c #f) (expected j 'fit c #f)))
      (bounded-test (label c "fit with #:limit-train-batches 3 and 5")
        (for ([limit (in-list '(3 5))])
          (check-equal? (fitted c limit) (expected j 'fit c limit) (format "limit ~a" limit))))
      (bounded-test (label c "fit resumed after a failure at an epoch's last batch and inside one")
        (define last-batch (sub1 (dataloader-length (world-loader (make-world c 11)))))
        (for ([at (in-list (list (list 0 last-batch) '(1 3)))])
          (match-define (list epoch batch) at)
          (check-equal? (resumed c epoch batch) (expected j 'fit c #f)
                        (format "failure at batch ~a of epoch ~a" batch epoch))))))

  (cond
    [(python-torch-available?)
     (define j (python-check "sampler_walk_twin.py"))
     (loop-rows j)
     (cond
       [(hash-has-key? j 'fit) (fit-rows j)]
       [else (displayln "[loader-order-parity-test] skipped the fit rows: needs python3 `lightning`")])]
    [else
     (displayln "[loader-order-parity-test] skipped: needs python3 `torch`")]))
