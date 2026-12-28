#lang racket/base

(require (only-in racket/contract/base -> any/c hash/c list/c listof)
         (only-in racket/date current-date date->string date-display-format)
         (only-in racket/match match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in torch device-type device? torch-version)
         (only-in "../torch/private/contract.rkt" define/contract-out)
         (only-in "run-record.rkt" command hardware read-of rounded))

(define row/c (list/c exact-positive-integer? real? real? real?))

(define/contract-out (diffusion-record rows device seconds #:commit commit)
  (-> (listof row/c) device? real? #:commit string? (hash/c symbol? any/c))
  (hasheq 'model "class-conditional DDPM UNet for 32x32 images, base width 128"
          'data "CIFAR-10: 50000 train, 1024 of 10000 test"
          'device (symbol->string (device-type device))
          'hardware (hardware device)
          'torch (torch-version)
          'racket-version (version)
          'commit commit
          'command (command "diffusion-results.rkt" device (length rows))
          'date (parameterize ([date-display-format 'iso-8601])
                  (date->string (current-date)))
          'seconds (rounded seconds 1)
          'epochs
          (map (match-lambda
                 [(list epoch train-loss val-loss seconds)
                  (list epoch (rounded train-loss 5) (rounded val-loss 5)
                        (rounded seconds 1))])
               rows)))

(module+ main
  (require (only-in racket/pretty pretty-write)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/scribblings/examples/08-diffusion pick-device train-cifar10)
           (only-in torch/vision/cifar10 cifar10-dataset)
           (only-in "../examples/test/private/env.rkt" env-number)
           (only-in "read-ppm.rkt" read-ppm)
           (only-in "run-record.rkt" epoch-recorder)
           (only-in "write-png.rkt" write-png))
  (define-runtime-path results "../torch/scribblings/results")
  (define device (pick-device))
  (define commit (read-of "git" "describe" "--always" "--dirty" "--abbrev=12"))
  (define epochs (env-number "EPOCHS" 10))
  (void (cifar10-dataset 'test))
  (define-values (recorder rows) (epoch-recorder 'train/loss 'val/loss))
  (with-temporary-directory (grids)
    (define start (current-inexact-milliseconds))
    (void (train-cifar10 #:epochs epochs #:out grids #:device device
                         #:callbacks (list recorder)))
    (define seconds (/ (- (current-inexact-milliseconds) start) 1000.0))
    (write-png (build-path results "diffusion-samples.png")
               (read-ppm (build-path grids (format "ddpm-epoch-~a.ppm" epochs))))
    (call-with-output-file (build-path results "diffusion.rktd") #:exists 'truncate
      (lambda (port)
        (pretty-write (diffusion-record (rows) device seconds #:commit commit) port)))
    (printf "~a s on ~a\n" (rounded seconds 1) (hardware device))))
