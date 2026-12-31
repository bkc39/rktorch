#lang racket/base

(module+ main
  (require (only-in "private/cuda-setup.rkt" fetch-cuda-libraries!))
  (unless (fetch-cuda-libraries!)
    (exit 1)))
