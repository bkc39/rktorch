#lang racket/base

(module older racket/base
  (require (only-in torch * + copy! ones with-no-grad zeros)
           (only-in torch/nn Buffer Linear mse-loss parameters sgd)
           (only-in torch/train
                    define-callback define-forward define-hook define-hparams define-init
                    define-optimizers define-state-key define-trainer define-training-step))

  (provide counting makers)

  (define-trainer Saved (net gain epochs-seen)
    (define-init (width [out 1] #:gain [gain 1.0] #:kind kind #:object [object car] . notes)
      (set! net (Linear width out))
      (set! epochs-seen (Buffer (zeros 1))))
    (define-hparams gain)
    (define-forward (x) (* gain (net x)))
    (define-optimizers (sgd (parameters net) #:lr 0.125 #:momentum 0.5))
    (define-training-step (x y) (mse-loss (* gain (net x)) y))
    (define-hook (on-train-epoch-start)
      (set! gain (* 0.5 gain))
      (with-no-grad (copy! epochs-seen (+ epochs-seen (ones 1))))))

  (define-trainer Positional (net rate)
    (define-hparams rate)
    (define-forward (x) (net x))
    (define-optimizers (sgd (parameters net) #:lr rate))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define-callback counting (every seen fired)
    (define-init (n) (set! every n) (set! seen 0) (set! fired 0))
    (define-state-key (format "counting/~a" every))
    (define-hook (on-train-batch-end _loss _extra . _batch)
      (set! seen (add1 seen))
      (when (zero? (modulo seen every))
        (set! fired (add1 fired))))
    (define-hook (state-dict) (hash "seen" seen "fired" fired))
    (define-hook (load-state! state)
      (set! seen (hash-ref state "seen"))
      (set! fired (hash-ref state "fired"))))

  (define makers
    (list (list "Saved" Saved (lambda () (Saved 3 1 'a "b" #:gain 2.0 #:kind 'other)))
          (list "Positional" Positional (lambda () (Positional (Linear 3 1) 0.5))))))

(module newer racket/base
  (require (only-in torch * + copy! ones with-no-grad zeros)
           (only-in torch/nn Buffer Linear mse-loss parameters sgd)
           torch/train)

  (provide counting makers)

  (define-trainer (Saved width [out 1] #:gain [gain 1.0] #:kind kind #:object [object car] . notes)
    (define-field net (Linear width out))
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

  (define makers
    (list (list "Saved" Saved (lambda () (Saved 3 1 'a "b" #:gain 2.0 #:kind 'other)))
          (list "Positional" Positional (lambda () (Positional (Linear 3 1) 0.5))))))
