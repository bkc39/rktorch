#lang racket/base

(require (only-in ffi/unsafe cpointer-has-tag?)
         (only-in racket/place place-channel-put)
         (only-in "../../foreign.rkt" finalizer-failures zeros)
         (only-in "../../foreign/raw/cas.rkt" cas-claim!)
         (only-in "../../foreign/raw/collector.rkt" collect-and-wait!)
         (only-in "../../foreign/raw/race-points.rkt" race-hook)
         (only-in "../../foreign/raw/regions.rkt" with-cleanup))

(provide main
         release-raising-once)

(define (release-raising-once)
  (define kept (box #f))
  (define raised? (box #f))
  (define failures (finalizer-failures))
  (define (raise-once name h)
    (case name
      [(finalizer-releasing) (cas-claim! kept #f h)]
      [(handle-released)
       (when (and (eq? h (unbox kept)) (cas-claim! raised? #f #t))
         (raise 'released-badly))]
      [else (void)]))
  (set-box! race-hook raise-once)
  (with-cleanup
    (void (zeros 3 5))
    (collect-and-wait!)
    #:finally (set-box! race-hook #f))
  (define h (unbox kept))
  (list (and h (cpointer-has-tag? h 'Tensor-freed))
        (- (finalizer-failures) failures)))

(define (main ch)
  (place-channel-put ch (release-raising-once)))
