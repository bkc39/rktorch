#lang racket/base

(require (prefix-in ppm: (only-in torch/vision/ppm image-grid write-ppm)))

(provide grid-maker
         image-grid
         write-ppm)

(define grid-maker (make-parameter ppm:image-grid))

(define (image-grid images #:columns columns)
  ((grid-maker) images #:columns columns))

(define (write-ppm path image #:range range)
  (ppm:write-ppm path image #:range range))
