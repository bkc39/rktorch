#lang racket/base

;; Runner + tests for the literate
;; torch/scribblings/examples/16-style-transfer.rkt.

(require (only-in racket/runtime-path #%datum define-runtime-path))

(define-runtime-path content-path
  "../../torch/vision/fixtures/hymenoptera/bees/honey-bee.jpg")
(define-runtime-path style-path
  "../../torch/vision/fixtures/style/starry-night.jpg")

(module+ main
  (require (only-in racket/format ~r)
           (only-in racket/match match-define)
           (only-in torch select)
           torch/scribblings/examples/16-style-transfer
           (only-in torch/vision/ppm write-ppm)
           (only-in "private/env.rkt" env-number))
  ;; The headline run: torchvision's VGG-16 features (a 56 MiB range of
  ;; the checkpoint, fetched once), 1000 Adam steps at 384 pixels, the
  ;; result written beside the working directory.
  (define device (pick-device))
  (define size (env-number "IMAGE_SIZE" 384))
  (printf "device: ~a\n" device)
  (define net (frozen-vgg device))
  (define-values (image losses kept)
    (style-transfer net (load-image content-path size device)
                    (load-image style-path size device)
                    #:steps (env-number "STEPS" 1000)))
  (define (show heading record)
    (match-define (list count style-loss content-loss) record)
    (printf "~a ~a: style ~a, content ~a\n" heading count
            (~r style-loss #:notation 'exponential #:precision 3)
            (~r content-loss #:precision 2))
    (flush-output))
  (for ([record (in-list losses)]
        #:when (zero? (modulo (car record) 100)))
    (show "step" record))
  (show "kept the image after update" kept)
  (write-ppm "style-transfer.ppm" (select image 0 0))
  (displayln "wrote style-transfer.ppm"))

(module+ test
  (require (only-in racket/list last)
           (only-in racket/match define/match)
           (only-in racket/math nan?)
           rackunit
           torch
           torch/nn
           torch/scribblings/examples/16-style-transfer
           (only-in torch/tests/private/op-calls host-read-crossings-of))
  ;; Offline and deterministic: random weights, both images at 32 pixels,
  ;; five steps on the CPU.
  (manual-seed! 0)
  (define device (cpu-device))
  (define net (frozen-vgg device #:pretrained? #f))
  (check-true (for/and ([p (in-parameters net)])
                (not (requires-grad? p)))
              "the network is frozen")
  (define content (load-image content-path 32 device))
  (define style (load-image style-path 32 device))
  (check-equal? (shape content) '(1 3 32 40))
  (define found (activations net content (cons content-layer style-layers)))
  (check-equal? (sort (hash-keys found) <) '(0 2 5 7 10))
  (check-equal? (shape (hash-ref found 10)) '(1 256 8 10))
  (check-equal? (shape (gram-matrix (hash-ref found 10))) '(256 256))
  (define-values (image losses kept)
    (style-transfer net content style #:steps 5 #:lr 0.05))
  (check-equal? (map car losses) '(1 2 3 4 5))
  (check-equal? (shape image) (shape content))
  (check-false (requires-grad? image) "the result is detached")
  (check-true (<= 0.0 (item (min image)) (item (max image)) 1.0)
              "the pixels stay in [0, 1]")
  (check-true (< (cadr (last losses)) (cadr (car losses)))
              "the style loss falls")
  (check-equal? (caddr (car losses)) 0.0
                "the image starts as the photograph")

  (define style-found (activations net style style-layers))
  (define content-target
    (hash-ref (activations net content (list content-layer)) content-layer))

  (define (losses-at picture)
    (define reached (activations net picture (cons content-layer style-layers)))
    (list (for/fold ([total 0.0]) ([i (in-list style-layers)])
            (+ total (mse-loss (gram-matrix (hash-ref reached i))
                               (gram-matrix (hash-ref style-found i)))))
          (mse-loss (hash-ref reached content-layer) content-target)))

  (define/match (weighted _losses)
    [((list style-loss content-loss)) (+ (* style-loss 1e6) (* content-loss 1.0))])

  (define (hand-loop steps lr)
    (define picture (zeros-like content))
    (copy! picture content)
    (requires-grad! picture #t)
    (define opt (adam (list picture) #:lr lr))
    (define records
      (for/list ([step (in-range 1 (add1 steps))])
        (zero-grads! opt)
        (define both (losses-at picture))
        (backward! (weighted both))
        (step! opt)
        (with-no-grad (copy! picture (clamp picture #:min 0.0 #:max 1.0)))
        (cons step (map item both))))
    (values (detach picture) records))

  (define (same-pixels? a b)
    (equal? (tensor->list a) (tensor->list b)))

  (define steps 12)
  (define overshooting 1.0)
  (define-values (hand-image hand-losses) (hand-loop steps overshooting))
  (define-values (best-image best-losses best)
    (style-transfer net content style #:steps steps #:lr overshooting))

  (test-case "keeping an image leaves the training alone"
    (check-equal? best-losses hand-losses))

  (test-case "a run that ends in an overshoot returns its best image"
    (define best-loss (weighted (map item (losses-at best-image))))
    (check-true (> (weighted (map item (losses-at hand-image))) (* 1.01 best-loss))
                "the last image is worse than the best")
    (check-= best-loss (weighted (cdr best)) (* 1e-5 best-loss))
    (for ([record (in-list best-losses)])
      (check-true (<= best-loss (* (+ 1.0 1e-5) (weighted (cdr record))))
                  (format "~a against ~a" best-loss record))))

  (test-case "the image after the last update is a candidate"
    (check-equal? (car kept) 5)
    (check-equal? (cdr kept) (map item (losses-at image))))

  (test-case "the score is the weighted loss, not the style loss"
    (define-values (picture records found)
      (style-transfer net content style #:steps 3
                      #:style-weight 1.0 #:content-weight 1e6))
    (check-true (< (cadr (last records)) (cadr (car records)))
                "the style loss falls")
    (check-equal? found (cons 0 (cdar records)))
    (check-true (same-pixels? picture content)))

  (test-case "a run that diverges returns the last image it could score"
    (define-values (picture records found)
      (style-transfer net content style #:steps 3 #:style-weight 1e45))
    (check-equal? (map (lambda (record) (andmap nan? (cdr record))) records)
                  '(#f #t #t))
    (check-equal? found (cons 0 (cdar records)))
    (check-true (same-pixels? picture content)))

  (test-case "a step reads no more back than the plain loop's"
    (define (reads-per-step run)
      (define (reads steps)
        (host-read-crossings-of (lambda () (run steps))))
      (- (reads 3) (reads 2)))
    (check-equal? (reads-per-step
                   (lambda (steps) (style-transfer net content style #:steps steps)))
                  (reads-per-step (lambda (steps) (hand-loop steps 0.02))))))

(module+ test
  ;; Parity against torch/tests/python/style_transfer.py, in the default
  ;; shell with the weights cached: the twin's pixels, VGG's activations at
  ;; the style layers, then five steps of the transfer.
  (require (only-in racket/path path-only)
           (only-in torch/tests/private/python-env
                    call-with-python-env python-check python-module-available?
                    unpack)
           (only-in torch/vision/weights
                    pretrained-weights pretrained-weights-cached?))

  (define (worst a b) (item (max (abs (sub a b)))))

  (define (check-parity)
    (define weights-dir
      (path-only (pretrained-weights 'vgg16-features-imagenet1k-v1)))
    (define j
      (call-with-python-env
       #:env (list (cons "RKTORCH_PARITY_WEIGHTS" (path->string weights-dir)))
       (lambda () (python-check "style_transfer.py"))))
    (define their-content (unpack (hash-ref j 'content) 'float32))
    (define their-style (unpack (hash-ref j 'style) 'float32))
    (define pretrained (frozen-vgg 'cpu))
    (define found (activations pretrained their-content style-layers))
    (for ([i (in-list style-layers)])
      (define theirs
        (unpack (hash-ref (hash-ref j 'activations)
                          (string->symbol (number->string i)))
                'float32))
      (check-equal? (shape (hash-ref found i)) (shape theirs))
      (check-true (<= (worst (hash-ref found i) theirs) 1e-4)
                  (format "activations at ~a, max |difference| ~a"
                          i (worst (hash-ref found i) theirs))))
    (define-values (our-image our-losses kept)
      (style-transfer pretrained their-content their-style
                      #:steps 5 #:lr 0.02))
    (check-equal? (car kept) 5 "the image compared is the last one")
    (define their-losses (hash-ref j 'losses))
    (check-equal? (map car our-losses) (map car their-losses))
    (for* ([(mine theirs) (in-parallel (in-list our-losses)
                                       (in-list their-losses))]
           [(a b) (in-parallel (in-list (cdr mine)) (in-list (cdr theirs)))])
      (check-true (<= (abs (- a b)) (* 1e-5 (max 1.0 (abs b))))
                  (format "step ~a: ~a against torch's ~a" (car mine) a b)))
    (define their-image (unpack (hash-ref j 'image) 'float32))
    (check-true (<= (worst our-image their-image) 1e-5)
                (format "the image after five steps, max |difference| ~a"
                        (worst our-image their-image))))

  (cond
    [(not (python-module-available? "torchvision"))
     (displayln "[16-style-transfer] parity skipped: python3 `torchvision` not available")]
    [(not (pretrained-weights-cached? 'vgg16-features-imagenet1k-v1))
     (displayln "[16-style-transfer] parity skipped: VGG-16 weights not cached")]
    [else (check-parity)]))
