#lang racket/base

(require (only-in torch/private/cuda-setup install-cuda-libraries!))

(provide pre-installer)

(define (pre-installer _collections-top-path collection-path user-specific?)
  (install-cuda-libraries! (build-path collection-path "preload.rktd") user-specific?))
