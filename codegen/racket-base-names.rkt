#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in torch/private/exports export-names))

(define-runtime-path names-path "racket-base-names.txt")

(module+ main
  (with-output-to-file names-path #:exists 'truncate
    (lambda ()
      (for ([name (in-list (export-names 'racket/base))])
        (displayln name)))))
