#lang racket/base

(require (only-in racket/class send)
         (only-in racket/contract/base -> contract-out flat-named-contract)
         (only-in racket/draw make-bitmap)
         (only-in racket/match match match-define)
         (only-in torch ~> clamp cpu-device in-flattened-tensor shape tensor? to)
         (only-in torch/vision/transforms convert-image-dtype))

(define (rgb-image? v)
  (and (tensor? v)
       (match (shape v)
         [(list 3 _ _) #t]
         [_ #f])))

(define rgb-image/c (flat-named-contract 'rgb-image rgb-image?))

(provide (contract-out
          [write-png (-> path-string? rgb-image/c void?)]))

(define (write-png path image)
  (match-define (list _ h w) (shape image))
  (define plane (* h w))
  (define argb (make-bytes (* 4 plane) 255))
  (for ([(v k) (in-indexed
                (~> image
                    (to (cpu-device))
                    (convert-image-dtype 'float32)
                    (clamp #:min 0.0 #:max 1.0)
                    (convert-image-dtype 'uint8)
                    in-flattened-tensor))])
    (define-values (channel i) (quotient/remainder k plane))
    (bytes-set! argb (+ (* 4 i) 1 channel) v))
  (define bitmap (make-bitmap w h #f))
  (send bitmap set-argb-pixels 0 0 w h argb)
  (void (send bitmap save-file path 'png)))
