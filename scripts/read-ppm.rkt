#lang racket/base

(require (only-in racket/contract/base ->)
         (only-in racket/file file->bytes)
         (only-in racket/match match-define)
         (only-in torch ~> bytes->tensor permute tensor?)
         (only-in "../torch/private/contract.rkt" define/contract-out))

(define/contract-out (read-ppm path)
  (-> path-string? tensor?)
  (match-define (regexp #rx#"^P6\n([0-9]+) ([0-9]+)\n255\n(.*)$" (list _ width height pixels))
    (file->bytes path))
  (define (size digits)
    (~> digits bytes->string/latin-1 string->number))
  (~> (bytes->tensor pixels 'uint8 (list (size height) (size width) 3))
      (permute 2 0 1)))
