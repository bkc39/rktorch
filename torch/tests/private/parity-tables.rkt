#lang racket/base

(require (only-in racket/match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "parity-manifest.rkt" read-manifest))

(provide bound-ops
         recorded
         (struct-out known))

(define-runtime-path manifest-path "../generated-parity.rktd")
(define-runtime-path recipes-path "../generated-parity-recipes.rktd")
(define-runtime-path overrides-path "../generated-parity-overrides.rktd")
(define-runtime-path untested-path "../generated-parity-untested.rktd")

(struct known (recipes overrides untested) #:transparent)

(define (read-datum path)
  (with-input-from-file path read))

(define (bound-ops)
  (read-manifest manifest-path))

(define (recorded)
  (known (make-immutable-hasheq (read-datum recipes-path))
         (read-datum overrides-path)
         (for/hasheq ([line (in-list (read-datum untested-path))])
           (match-define (list name reason) line)
           (values name reason))))
