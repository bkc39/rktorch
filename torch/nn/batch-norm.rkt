#lang racket/base

(require (only-in racket/contract/base ->*)
         (only-in racket/match == match)
         (only-in "../foreign.rkt"
                  batch-norm device ones ones-like tensor zeros)
         (only-in "../foreign/contracts.rkt" feature-batch/c image-batch/c)
         (only-in "../foreign/ops.rkt" move-generation)
         (prefix-in g: (only-in "../generated.rkt" add-tensor!))
         (only-in "buffer.rkt" Buffer)
         (only-in "layer.rkt" define-layer training? with-mode)
         (only-in "parameter.rkt" Parameter)
         (only-in "private/body-forms.rkt" define-field* define-forward))

(module+ private
  (provide counter-one))

(struct placed (generation one))

(define ones-beside (make-weak-hasheq))

(define (counter-one counter)
  (define cached (hash-ref ones-beside counter #f))
  (and cached (placed-one cached)))

(define (beside one counter)
  (if (and one (equal? (device one) (device counter)))
      one
      (ones-like counter)))

(define (one-beside counter)
  (define now (move-generation))
  (match (hash-ref ones-beside counter #f)
    [(placed (== now eqv?) one) one]
    [_
     (define one (beside (counter-one counter) counter))
     (hash-set! ones-beside counter (placed now one))
     one]))

(define (normalize x mode momentum eps weight bias
                   running-mean running-var num-batches-tracked)
  (define training (training? mode))
  (when training
    (g:add-tensor! num-batches-tracked (one-beside num-batches-tracked) 1))
  (batch-norm x
              #:running-mean running-mean
              #:running-var running-var
              #:weight weight
              #:bias bias
              #:training? training
              #:momentum momentum
              #:eps eps))

(define-layer (BatchNorm2d num-features ;; noqa
                           #:eps [eps 1e-5]
                           #:momentum [momentum 0.1])
  #:contract (->* [exact-positive-integer?]
                  [#:eps real? #:momentum real?]
                  batch-norm2d?)
  (define-field* [weight (Parameter (ones num-features))]
                 [bias (Parameter (zeros num-features))]
                 [running-mean (Buffer (zeros num-features))]
                 [running-var (Buffer (ones num-features))]
                 [num-batches-tracked (Buffer (tensor 0))])
  (define-forward ([x : image-batch/c])
    (with-mode
      (normalize x mode momentum eps weight bias
                 running-mean running-var num-batches-tracked))))

(define-layer (BatchNorm1d num-features ;; noqa
                           #:eps [eps 1e-5]
                           #:momentum [momentum 0.1])
  #:contract (->* [exact-positive-integer?]
                  [#:eps real? #:momentum real?]
                  batch-norm1d?)
  (define-field* [weight (Parameter (ones num-features))]
                 [bias (Parameter (zeros num-features))]
                 [running-mean (Buffer (zeros num-features))]
                 [running-var (Buffer (ones num-features))]
                 [num-batches-tracked (Buffer (tensor 0))])
  (define-forward ([x : feature-batch/c])
    (with-mode
      (normalize x mode momentum eps weight bias
                 running-mean running-var num-batches-tracked))))
