#lang racket/base
(require torch)
(define acc (accelerator-if-available))
(define rounds (string->number (vector-ref (current-command-line-arguments) 0)))
(for ([_ (in-range (* rounds 100))])
  (void (to (tensor (list 1)) acc) (tensor (list 0))))
(eprintf "ROUNDS DONE on ~a\n" acc)
