#lang racket/base

;; Regenerates torch/scribblings/results/resnet.rktd, the numbers the ResNet
;; chapter shows: torch/scribblings/examples/09-resnet.rkt on full CIFAR-10,
;; every epoch. EPOCHS overrides the chapter's count.
;;
;;   nix develop .#cuda --command racket scripts/resnet-results.rkt

(require (only-in racket/date current-date date->string date-display-format)
         (only-in racket/list last third)
         (only-in racket/match match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in torch ~> device-type torch-version)
         (only-in torch/train lambda-callback run-epoch run-metric)
         (only-in "run-record.rkt" command hardware read-of rounded))

(provide epoch-recorder resnet-record)

(define (epoch-recorder)
  (define rows '())
  (define started #f)
  (define (start! _r)
    (set! started (current-inexact-milliseconds)))
  (define (record! r)
    (define seconds (/ (- (current-inexact-milliseconds) started) 1000.0))
    (define row
      (list (add1 (run-epoch r)) (run-metric r 'train/loss) (run-metric r 'val/acc) seconds))
    (set! rows (cons row rows)))
  (values (lambda-callback #:on-train-epoch-start start! #:on-train-epoch-end record!)
          (lambda () (reverse rows))))

(define (resnet-record rows device seconds #:commit commit #:precision precision)
  (hasheq 'model "ResNet-18 for 32x32 images, base width 64"
          'data "CIFAR-10: 50000 train, 10000 test"
          'device (symbol->string (device-type device))
          'hardware (hardware device)
          'precision (symbol->string precision)
          'torch (torch-version)
          'racket-version (version)
          'commit commit
          'command (command "resnet-results.rkt" device (length rows))
          'date (parameterize ([date-display-format 'iso-8601])
                  (date->string (current-date)))
          'seconds (rounded seconds 1)
          'accuracy (~> (last rows) third (rounded 4))
          'epochs
          (map (match-lambda
                 [(list epoch loss acc seconds)
                  (list epoch (rounded loss 4) (rounded acc 4)
                        (rounded seconds 1))])
               rows)))

(module+ main
  (require (only-in racket/pretty pretty-write)
           (only-in torch/scribblings/examples/09-resnet pick-device train-cifar10)
           (only-in torch/train run-precision)
           (only-in torch/vision/cifar10 cifar10-dataset)
           (only-in "../examples/test/private/env.rkt" env-number))
  (define-runtime-path out "../torch/scribblings/results/resnet.rktd")
  (define device (pick-device))
  (define commit (read-of "git" "describe" "--always" "--dirty" "--abbrev=12"))
  (void (cifar10-dataset 'test))
  (define-values (recorder rows) (epoch-recorder))
  (define start (current-inexact-milliseconds))
  (define run
    (train-cifar10 #:epochs (env-number "EPOCHS" 30) #:device device
                   #:callbacks (list recorder)))
  (define seconds (/ (- (current-inexact-milliseconds) start) 1000.0))
  (define record
    (resnet-record (rows) device seconds #:commit commit #:precision (run-precision run)))
  (call-with-output-file out #:exists 'truncate
    (lambda (port) (pretty-write record port)))
  (printf "test acc ~a in ~a s\nwrote ~a\n"
          (hash-ref record 'accuracy) (hash-ref record 'seconds) out))
