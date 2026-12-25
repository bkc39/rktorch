#lang racket/base

(require (only-in racket/class send)
         (only-in racket/draw make-bitmap)
         (only-in racket/match match-define)
         (only-in torch cpu-device in-flattened-tensor shape to)
         (only-in torch/vision/transforms convert-image-dtype))

(provide write-png)

(define (write-png path image)
  (match-define (list 3 h w) (shape image))
  (define plane (* h w))
  (define argb (make-bytes (* 4 plane) 255))
  (for ([(v k) (in-indexed
                (in-flattened-tensor
                 (convert-image-dtype (to image (cpu-device)) 'uint8)))])
    (define-values (channel i) (quotient/remainder k plane))
    (bytes-set! argb (+ (* 4 i) 1 channel) v))
  (define bitmap (make-bitmap w h #f))
  (send bitmap set-argb-pixels 0 0 w h argb)
  (send bitmap save-file path 'png))
