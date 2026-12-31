#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in torch * + / arange copy! ones reshape shape with-no-grad zeros)
         (only-in torch/nn Buffer Linear mse-loss parameters sgd)
         torch/train)

(provide counting eighths trainers)

(define-runtime-path saved-1 "../pre-117-saved-1.ckpt")
(define-runtime-path saved-2 "../pre-117-saved-2.ckpt")
(define-runtime-path positional-1 "../pre-117-positional-1.ckpt")
(define-runtime-path positional-2 "../pre-117-positional-2.ckpt")

(define (eighths width out)
  (define net (Linear width out))
  (with-no-grad
    (for ([p (in-list (parameters net))])
      (define dims (shape p))
      (copy! p (/ (+ 1 (apply reshape (arange (apply * dims)) dims)) 8))))
  net)

(define-trainer (Saved width [out 1] #:gain [gain 1.0] #:kind kind #:object [object car] . notes)
  (define-field net (eighths width out))
  (define-field gain)
  (define-field epochs-seen (Buffer (zeros 1)))
  (define-hparams gain)
  (define-forward (x) (* gain (net x)))
  (define-optimizers (sgd (parameters net) #:lr 0.125 #:momentum 0.5))
  (define-training-step (x y) (mse-loss (* gain (net x)) y))
  (define-hook (on-train-epoch-start)
    (set! gain (* 0.5 gain))
    (with-no-grad (copy! epochs-seen (+ epochs-seen (ones 1))))))

(define-trainer (Positional net rate)
  (define-field net)
  (define-field rate)
  (define-hparams rate)
  (define-forward (x) (net x))
  (define-optimizers (sgd (parameters net) #:lr rate))
  (define-training-step (x y) (mse-loss (net x) y)))

(define-callback (counting every)
  (define-field* [seen 0] [fired 0])
  (define-state-key (format "counting/~a" every))
  (define-hook (on-train-batch-end _loss _extra . _batch)
    (set! seen (add1 seen))
    (when (zero? (modulo seen every))
      (set! fired (add1 fired))))
  (define-hook (state-dict) (hash "seen" seen "fired" fired))
  (define-hook (load-state! state)
    (set! seen (hash-ref state "seen"))
    (set! fired (hash-ref state "fired"))))

(define trainers
  (list (list "Saved" Saved (lambda () (Saved 3 1 'a "b" #:gain 2.0 #:kind 'other))
              (list saved-1 saved-2))
        (list "Positional" Positional (lambda () (Positional (eighths 3 1) 0.5))
              (list positional-1 positional-2))))
