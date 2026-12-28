#lang racket/base

;; Regenerates torch/scribblings/results/dcgan.rktd and the sample grids
;; dcgan-epoch-N.png beside it, which the DCGAN chapter shows:
;; torch/scribblings/examples/10-dcgan.rkt on full MNIST. EPOCHS overrides
;; the chapter's count.
;;
;;   nix develop .#cuda --command racket scripts/dcgan-results.rkt

(require (only-in racket/contract/base -> any any/c hash/c list/c listof)
         (only-in racket/date current-date date->string date-display-format)
         (only-in racket/file file->bytes)
         (only-in racket/list first)
         (only-in racket/match match match-define)
         (only-in racket/port with-output-to-string)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-split string-trim)
         (only-in racket/system system*)
         (only-in threading ~>)
         (only-in torch bytes->tensor device-type device? permute tensor? torch-version)
         (only-in torch/train callback? lambda-callback run-metric update-monitor)
         (only-in "../torch/private/contract.rkt" define/contract-out)
         (only-in "write-png.rkt" write-png))

(define-runtime-path root "..")

(define (read-of program . args)
  (string-trim
   (with-output-to-string
     (lambda ()
       (parameterize ([current-directory root])
         (apply system* (find-executable-path program) args))))))

(define (rounded x digits)
  (define scale (expt 10.0 digits))
  (~> (* scale x) round (/ scale)))

(define (hardware device)
  (match (device-type device)
    ['cuda (read-of "nvidia-smi" "--query-gpu=name" "--format=csv,noheader")]
    [type (symbol->string type)]))

(define (command device epochs)
  (format "EPOCHS=~a nix develop ~a--command racket scripts/dcgan-results.rkt"
          epochs
          (if (eq? (device-type device) 'cuda) ".#cuda " "")))

(define row/c (list/c real? real? real? real?))

(define (network-of parameter-name)
  (~> parameter-name (string-split ".") first))

(define norm-keys '(grad-norm/Adam-1/disc grad-norm/Adam/gen))

(define/contract-out (rows-with-norms train)
  (-> (-> (listof callback?) any) (listof row/c))
  (define norms '())
  (define (collect! r)
    (set! norms (cons (for/list ([key (in-list norm-keys)]) (run-metric r key)) norms)))
  (define-values (losses _gan)
    (train (list (update-monitor #:block-of network-of #:every-n-steps 1)
                 (lambda-callback #:on-train-epoch-end collect!))))
  (map append losses (reverse norms)))

(define/contract-out (delete-grids! directory)
  (-> path-string? void?)
  (for ([file (in-list (directory-list directory))]
        #:when (regexp-match? #rx"^dcgan-epoch-[0-9]+[.]png$" file))
    (delete-file (build-path directory file))))

(define/contract-out (dcgan-record rows device seconds #:commit commit)
  (-> (listof row/c) device? real? #:commit string? (hash/c symbol? any/c))
  (hasheq 'model "generator and discriminator for 28x28 digits, from 100 latents"
          'data "MNIST: 60000 train"
          'device (symbol->string (device-type device))
          'hardware (hardware device)
          'torch (torch-version)
          'commit commit
          'command (command device (length rows))
          'date (parameterize ([date-display-format 'iso-8601])
                  (date->string (current-date)))
          'seconds (rounded seconds 1)
          'epochs (for/list ([row (in-list rows)] [epoch (in-naturals 1)])
                    (cons epoch (for/list ([x (in-list row)]) (rounded x 4))))))

(define/contract-out (read-ppm path)
  (-> path-string? tensor?)
  (match-define (regexp #rx#"^P6\n([0-9]+) ([0-9]+)\n255\n(.*)$" (list _ width height pixels))
    (file->bytes path))
  (define (size digits)
    (~> digits bytes->string/latin-1 string->number))
  (~> (bytes->tensor pixels 'uint8 (list (size height) (size width) 3))
      (permute 2 0 1)))

(module+ main
  (require (only-in racket/pretty pretty-write)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/scribblings/examples/10-dcgan pick-device train-dcgan)
           (only-in "../examples/test/private/env.rkt" env-number))
  (define-runtime-path results "../torch/scribblings/results")
  (define device (pick-device))
  (define commit (read-of "git" "describe" "--always" "--dirty" "--abbrev=12"))
  (with-temporary-directory (grids)
    (define start (current-inexact-milliseconds))
    (define rows
      (rows-with-norms
       (lambda (callbacks)
         (train-dcgan #:epochs (env-number "EPOCHS" 5) #:out grids #:device device
                      #:callbacks callbacks))))
    (define seconds (/ (- (current-inexact-milliseconds) start) 1000.0))
    (delete-grids! results)
    (for ([grid (in-list (directory-list grids))])
      (write-png (build-path results (path-replace-extension grid #".png"))
                 (read-ppm (build-path grids grid))))
    (call-with-output-file (build-path results "dcgan.rktd") #:exists 'truncate
      (lambda (port)
        (pretty-write (dcgan-record rows device seconds #:commit commit) port)))
    (for ([row (in-list rows)] [epoch (in-naturals 1)])
      (printf "epoch ~a: ~a\n" epoch row))
    (printf "~a s on ~a\n" (rounded seconds 1) (hardware device))))
