#lang racket/base

;; Regenerates torch/scribblings/results/style-transfer.rktd and
;; style-transfer.png, the result the style-transfer example's chapter
;; shows: the honey bee photograph painted in the style of The Starry Night.
;;
;;   nix develop .#cuda --command racket scripts/style-transfer-results.rkt

(require (only-in racket/date current-date date->string date-display-format)
         (only-in racket/match match-define)
         (only-in racket/pretty pretty-write)
         (only-in racket/runtime-path #%datum define-runtime-path)
         torch
         torch/scribblings/examples/16-style-transfer
         (only-in "write-png.rkt" write-png))

(define-runtime-path content-path
  "../torch/vision/fixtures/hymenoptera/bees/honey-bee.jpg")
(define-runtime-path style-path
  "../torch/vision/fixtures/style/starry-night.jpg")
(define-runtime-path results "../torch/scribblings/results")

(define size 384)
(define steps 1000)
(define lr 0.02)
(define every 50)

(define device (pick-device))
(manual-seed! 0)
(define net (frozen-vgg device))
(define content (load-image content-path size device))
(define style (load-image style-path size device))
(define start (current-inexact-milliseconds))
(define-values (image losses kept)
  (style-transfer net content style #:steps steps #:lr lr))
(match-define (list updates _ _) kept)
(define seconds
  (~> (current-inexact-milliseconds) (- start) (/ 100.0) round (/ 10.0)))

(write-png (build-path results "style-transfer.png") (select image 0 0))
(call-with-output-file (build-path results "style-transfer.rktd")
  #:exists 'truncate
  (lambda (port)
    (pretty-write
     (hasheq 'content "hymenoptera/bees/honey-bee.jpg"
             'style "style/starry-night.jpg"
             'size size
             'steps steps
             'lr lr
             'seconds seconds
             'device (symbol->string (device-type device))
             'torch (torch-version)
             'date (parameterize ([date-display-format 'iso-8601])
                     (date->string (current-date)))
             'kept kept
             'losses (for/list ([record (in-list losses)]
                                #:when (or (= 1 (car record))
                                           (~> (car record) (modulo every) zero?)))
                       record))
     port)))
(printf "~a steps in ~as on ~a, the image after ~a kept\n"
        steps seconds device updates)
