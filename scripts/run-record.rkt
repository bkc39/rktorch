#lang racket/base

(require (only-in racket/match match)
         (only-in racket/port with-output-to-string)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-trim)
         (only-in racket/system system*)
         (only-in threading ~>)
         (only-in torch device-type))

(provide command hardware read-of rounded)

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

(define (command script device epochs)
  (format "EPOCHS=~a nix develop ~a--command racket scripts/~a"
          epochs
          (if (eq? (device-type device) 'cuda) ".#cuda " "")
          script))
