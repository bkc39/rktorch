#lang racket/base

(require (only-in ffi/unsafe _byte _pointer _string/utf-8 cast malloc memcpy ptr-set!)
         (only-in ffi/unsafe/global register-process-global)
         (only-in racket/contract/base -> any any/c) ;; noqa
         (only-in threading ~>)
         (only-in "../../private/contract.rkt" define/checked-out))

;; Each place instantiates the library, and shares with the others only this
;; table, whose values the collector must not move or free.
(define (datum->raw datum)
  (define bytes (string->bytes/utf-8 (format "~s" datum)))
  (define size (bytes-length bytes))
  (define raw (malloc 'raw (add1 size)))
  (memcpy raw bytes size)
  (ptr-set! raw _byte size 0)
  raw)

(define (raw->datum raw)
  (~> raw (cast _pointer _string/utf-8) open-input-string read))

(define/checked-out (once-per-process key make)
  (-> bytes? (-> any/c) any/c)
  (raw->datum
   (or (register-process-global key #f)
       (let ([mine (datum->raw (make))])
         (or (register-process-global key mine) mine)))))

(define/checked-out (run-once-per-process key thunk)
  (-> bytes? (-> any) any)
  (unless (register-process-global key (datum->raw #t))
    (thunk)))
