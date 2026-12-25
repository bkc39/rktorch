#lang racket/base

(module+ test
  (require (only-in rackunit check-equal? check-exn test-case)
           (only-in torch rand tensor tensor->list zeros)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/vision/image read-image)
           (only-in torch/vision/transforms convert-image-dtype)
           (only-in "../../../scripts/write-png.rkt" write-png))

  (define (round-trip image)
    (with-temporary-directory (dir #:template "write-png-~a")
      (define path (build-path dir "image.png"))
      (write-png path image)
      (tensor->list (read-image path #:mode 'rgb))))

  (test-case "a PNG holds the image's own pixels"
    (check-equal? (round-trip (tensor '(((0.0 1.0)) ((0.2 0.4)) ((0.6 0.8)))))
                  '(0 255 51 102 153 204))
    (define image (rand 3 5 7))
    (check-equal? (round-trip image)
                  (tensor->list (convert-image-dtype image 'uint8))))

  (test-case "only an RGB image is written"
    (check-exn #rx"match-define" (lambda () (round-trip (zeros 1 4 4))))))
