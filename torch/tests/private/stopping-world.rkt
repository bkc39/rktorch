#lang racket/base

(require (only-in racket/file file->value)
         (only-in racket/match match)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "../../main.rkt" tensor)
         (only-in "../../nn.rkt" Linear mse-loss parameters sgd)
         "../../train.rkt"
         (only-in "../../train/private/clock.rkt" current-clock)
         (only-in "../../train/private/types.rkt" callback-state-key)
         (only-in "trainer-kit.rkt" apply-keywords callback-state toy-loader))

(provide call-with-manual-clock
         finish-of
         fit-hooks
         fixture
         run-stopping
         run-timed
         Scripted)

(define-runtime-path fixture-path "../lightning-stopping.rktd")

(define fixture (file->value fixture-path))

(define (keyword-values options)
  (for/list ([(name v) (in-hash options)])
    (cons (string->keyword (symbol->string name)) v)))

(define-trainer Scripted (net scores dtype)
  (define-init (s #:dtype [d 'float32])
    (set! net (Linear 2 1))
    (set! scores s)
    (set! dtype d))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (_x _y)
    (match scores
      [(cons score more)
       (set! scores more)
       (when score
         (log! 'score (if (eq? dtype 'float64) (tensor score #:dtype 'float64) score)))]
      ['() (void)])))

(define (run-stopping row #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (define stop (apply-keywords early-stopping (keyword-values (hash-ref row 'options)) 'score))
  (define r
    (apply-keywords fit
                    (append (keyword-values (hash-ref row 'fit))
                            (list (cons '#:val (toy-loader 2))
                                  '(#:num-sanity-val-steps . 0)
                                  '(#:logger . #f)
                                  (cons '#:callbacks (cons stop callbacks))
                                  (cons '#:ckpt-path ckpt-path)))
                    (Scripted (hash-ref row 'scores) #:dtype (hash-ref row 'dtype))
                    (toy-loader 4)))
  (values stop r))

(define (finish-of cb r)
  (hasheq 'epoch (run-epoch r)
          'step (run-global-step r)
          'state-key (callback-state-key cb)
          'state (callback-state cb r)))

(define (call-with-manual-clock proc)
  (define now 1000000.0)
  (define (advance! seconds) (set! now (+ now (* 1000.0 seconds))))
  (parameterize ([current-clock (lambda () now)])
    (proc advance!)))

(define-trainer Timed (net advance! validation)
  (define-init (a v)
    (set! net (Linear 2 1))
    (set! advance! a)
    (set! validation v))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-hook (on-train-batch-start . _batch) (advance! 1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (_x _y) (advance! validation)))

(define (run-timed row advance! #:timer [given #f] #:callbacks [callbacks '()]
                   #:ckpt-path [ckpt-path #f])
  (define cb
    (or given
        (timer #:duration (hash-ref row 'duration) #:interval (hash-ref row 'interval)
               #:verbose? #f)))
  (define validation (hash-ref row 'validation))
  (define r
    (fit (Timed advance! validation) (toy-loader (* 2 (hash-ref row 'batches)))
         #:val (and (positive? validation) (toy-loader 2))
         #:max-epochs (hash-ref row 'max-epochs)
         #:accumulate-grad-batches (hash-ref row 'accumulate)
         #:num-sanity-val-steps (hash-ref row 'sanity)
         #:logger #f #:callbacks (cons cb callbacks) #:ckpt-path ckpt-path))
  (values cb r))

(define (fit-hooks run-fit)
  (define seen '())
  (define ((note! name) _r . _) (set! seen (cons name seen)))
  (run-fit (lambda-callback #:state-key "fit hooks"
                            #:on-fit-start (note! 'on-fit-start)
                            #:on-train-start (note! 'on-train-start)
                            #:on-train-epoch-start (note! 'on-train-epoch-start)
                            #:on-train-batch-start (note! 'on-train-batch-start)
                            #:on-train-end (note! 'on-train-end)
                            #:on-fit-end (note! 'on-fit-end)))
  (reverse seen))
