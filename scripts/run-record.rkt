#lang racket/base

(require (only-in racket/match match)
         (only-in racket/port with-output-to-string)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-trim)
         (only-in racket/system system*)
         (only-in threading ~>)
         (only-in torch device-type)
         (only-in torch/train lambda-callback run-epoch run-metric))

(provide command epoch-recorder hardware read-of rounded)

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
    ['cuda
     #:when (find-executable-path "nvidia-smi")
     (read-of "nvidia-smi" "--query-gpu=name" "--format=csv,noheader")]
    [type (symbol->string type)]))

(define (epoch-recorder . keys)
  (define rows '())
  (define started #f)
  (define (start! _r)
    (set! started (current-inexact-milliseconds)))
  (define (record! r)
    (define seconds (/ (- (current-inexact-milliseconds) started) 1000.0))
    (define row
      `(,(add1 (run-epoch r)) ,@(for/list ([key (in-list keys)]) (run-metric r key)) ,seconds))
    (set! rows (cons row rows)))
  (values (lambda-callback #:on-train-epoch-start start! #:on-train-epoch-end record!)
          (lambda () (reverse rows))))

(define (command script device epochs)
  (format "EPOCHS=~a nix develop ~a--command racket scripts/~a"
          epochs
          (if (eq? (device-type device) 'cuda) ".#cuda " "")
          script))
