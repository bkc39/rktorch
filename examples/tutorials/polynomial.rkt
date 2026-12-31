#lang racket/base

(require (only-in racket/dict in-dict)
         (only-in racket/list last)
         (only-in racket/match match-define)
         (only-in racket/math pi)
         torch torch/nn)

(define (sine-curve)
  (define x (linspace (- pi) pi 2000))
  (values x (sin x)))

(define (fit-plain-racket steps #:lr [lr 1e-6])
  (define xs (for/list ([i (in-range 2000)]) (- (* 2 pi (/ i 1999)) pi)))
  (for/fold ([weights (for/list ([_ (in-range 4)]) (item (randn)))]
             [losses '()]
             #:result (values (reverse losses) weights))
            ([_ (in-range steps)])
    (define errors
      (for/list ([x (in-list xs)])
        (define y-pred
          (for/sum ([w (in-list weights)] [power (in-naturals)]) (* w (expt x power))))
        (- y-pred (sin x))))
    (define loss (for/sum ([error (in-list errors)]) (* error error)))
    (define grads
      (for/list ([power (in-range 4)])
        (for/sum ([x (in-list xs)] [error (in-list errors)])
          (* 2 error (expt x power)))))
    (values (for/list ([w (in-list weights)] [grad (in-list grads)]) (- w (* lr grad)))
            (cons loss losses))))

(define (polynomial x a b c d)
  (+ a (* b x) (* c (pow x 2)) (* d (pow x 3))))

(define (fit-tensors steps #:lr [lr 1e-6])
  (define-values (x y) (sine-curve))
  (match-define (list a b c d) (for/list ([_ (in-range 4)]) (randn)))
  (define losses
    (for/list ([_ (in-range steps)])
      (define y-pred (polynomial x a b c d))
      (define loss (~> (- y-pred y) (pow 2) sum item))
      (define grad-y-pred (* 2 (- y-pred y)))
      (sub! a (sum grad-y-pred) #:alpha lr)
      (sub! b (sum (* grad-y-pred x)) #:alpha lr)
      (sub! c (sum (* grad-y-pred (pow x 2))) #:alpha lr)
      (sub! d (sum (* grad-y-pred (pow x 3))) #:alpha lr)
      loss))
  (values losses (map item (list a b c d))))

(define (descend! weights lr)
  (with-no-grad
    (for ([w (in-list weights)])
      (sub! w (grad w) #:alpha lr)
      (zero-grad! w))))

(define (fit-autograd steps #:lr [lr 1e-5])
  (define x (linspace -1 1 2000))
  (define y (exp x))
  (define weights (for/list ([_ (in-range 4)]) (randn #:requires-grad? #t)))
  (match-define (list a b c d) weights)
  (define losses
    (for/list ([_ (in-range steps)])
      (define loss (~> (polynomial x a b c d) (- y) (pow 2) sum))
      (backward! loss)
      (descend! weights lr)
      (item loss)))
  (values losses (map item weights)))

(define (powers x)
  (pow (unsqueeze x -1) (tensor '(1 2 3))))

(define (linear-model)
  (Sequential (Linear 3 1) (Flatten #:start-dim 0 #:end-dim 1)))

(define (linear-coefficients model)
  (match-define (list weight bias) (parameters model))
  (cons (item bias) (tensor->list weight)))

(define (fit-nn steps #:lr [lr 1e-6])
  (define-values (x y) (sine-curve))
  (define xx (powers x))
  (define model (linear-model))
  (define losses
    (for/list ([_ (in-range steps)])
      (define loss (mse-loss (model xx) y #:reduction 'sum))
      (backward! loss)
      (descend! (parameters model) lr)
      (item loss)))
  (values losses (linear-coefficients model)))

(define (train model optimizer x y steps)
  (for/list ([_ (in-range steps)])
    (define loss (mse-loss (model x) y #:reduction 'sum))
    (zero-grads! optimizer)
    (backward! loss)
    (step! optimizer)
    (item loss)))

(define (fit-optim steps #:lr [lr 1e-3])
  (define-values (x y) (sine-curve))
  (define model (linear-model))
  (define optimizer (rmsprop (parameters model) #:lr lr))
  (values (train model optimizer (powers x) y steps)
          (linear-coefficients model)))

(define-layer (Polynomial3)
  (define-field* [a (Parameter (randn))]
                 [b (Parameter (randn))]
                 [c (Parameter (randn))]
                 [d (Parameter (randn))])
  (define-forward (x) (polynomial x a b c d)))

(define (fit-module steps #:lr [lr 1e-6])
  (define-values (x y) (sine-curve))
  (define model (Polynomial3))
  (values (train model (sgd (parameters model) #:lr lr) x y steps)
          (map item (parameters model))))

(define-layer (DynamicNet)
  (define-field* [a (Parameter (randn))]
                 [b (Parameter (randn))]
                 [c (Parameter (randn))]
                 [d (Parameter (randn))]
                 [e (Parameter (randn))])
  (define-forward (x)
    (for/fold ([y (polynomial x a b c d)])
              ([power (in-range 4 (random 4 7))])
      (~> (pow x power) (* e) (+ y)))))

(define (fit-dynamic-net steps #:lr [lr 1e-8])
  (define-values (x y) (sine-curve))
  (define model (DynamicNet))
  (define optimizer (sgd (parameters model) #:lr lr #:momentum 0.9))
  (values (train model optimizer x y steps)
          (map item (parameters model))))

(define programs
  (list (cons fit-plain-racket 2000)
        (cons fit-tensors 2000)
        (cons fit-autograd 5000)
        (cons fit-nn 2000)
        (cons fit-optim 2000)
        (cons fit-module 2000)
        (cons fit-dynamic-net 30000)))

(module+ main
  (require (only-in "../test/private/env.rkt" env-count))
  (define steps (env-count "STEPS" #f))
  (for ([(fit full-run) (in-dict programs)])
    (random-seed 0)
    (manual-seed! 0)
    (define-values (losses coefficients)
      (with-default-device (if (eq? fit fit-autograd) (accelerator-if-available) (cpu-device))
        (fit (or steps full-run))))
    (printf "~a: loss ~a after ~a steps, coefficients ~a\n"
            (object-name fit) (last losses) (length losses) coefficients)))

(module+ test
  (require (only-in racket/list first)
           rackunit
           (only-in "private/twin.rkt" check-twin))

  (define steps 200)

  (define (fit-from-seed fit steps)
    (random-seed 0)
    (manual-seed! 0)
    (fit steps))

  (define results
    (for/hasheq ([(fit _full-run) (in-dict programs)])
      (define-values (losses _coefficients) (fit-from-seed fit steps))
      (values (object-name fit) losses)))

  (define (check-loss name loss expected)
    (check-within loss expected (* 1e-4 expected) (symbol->string name)))

  (define last-losses
    (for/hasheq ([(name losses) (in-hash results)]) (values name (last losses))))

  (define (check-last-loss name expected)
    (check-loss name (hash-ref last-losses name) expected))

  (test-case "every program's loss falls"
    (for ([(name losses) (in-hash results)])
      (check-equal? (length losses) steps)
      (check < (last losses) (first losses) (symbol->string name))))

  (test-case "the losses after 200 steps from seed 0 are PyTorch's"
    (check-last-loss 'fit-plain-racket 2245.8674)
    (check-last-loss 'fit-tensors 2245.8674)
    (check-last-loss 'fit-autograd 362.81259)
    (check-last-loss 'fit-nn 394.58850)
    (check-last-loss 'fit-optim 10978.696)
    (check-last-loss 'fit-module 2245.8672)
    (check-last-loss 'fit-dynamic-net 4794.3228))

  (test-case "the coefficients after a step give the next step's loss"
    (for ([(fit _full-run) (in-dict programs)]
          #:unless (eq? fit fit-dynamic-net))
      (define-values (_losses coefficients) (fit-from-seed fit (- steps 1)))
      (define-values (x y)
        (if (eq? fit fit-autograd)
            (let ([x (linspace -1 1 2000)]) (values x (exp x)))
            (sine-curve)))
      (define loss (~> (apply polynomial x coefficients) (- y) (pow 2) sum item))
      (check-last-loss (object-name fit) loss)))

  (check-twin "polynomial" (hash-remove last-losses 'fit-dynamic-net) check-loss))
