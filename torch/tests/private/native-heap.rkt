#lang racket/base

(require (only-in ffi/unsafe
                  _fun _int _size get-ffi-obj make-cstruct-type ptr-ref)
         (only-in racket/list make-list))

(provide small-block-bytes)

(define fields 10)
(define uordblks 7)
(define _mallinfo2 (make-cstruct-type (make-list fields _size)))

(define mallinfo2
  (get-ffi-obj "mallinfo2" #f (_fun -> _mallinfo2) (lambda () #f)))

(define mmap-threshold -3)

(define pin-mmap-threshold!
  (get-ffi-obj "mallopt" #f (_fun (_int = mmap-threshold) (_int = 131072) -> _int)
               (lambda () void)))

(define (small-block-bytes)
  (cond
    [mallinfo2
     (pin-mmap-threshold!)
     (ptr-ref (mallinfo2) _size uordblks)]
    [else #f]))

(module+ test
  (require (only-in ffi/unsafe free malloc)
           rackunit)

  (when (small-block-bytes)
    (define before (small-block-bytes))
    (define blocks (for/list ([_ (in-range 1000)]) (malloc 1000 'raw)))
    (define held (- (small-block-bytes) before))
    (for-each free blocks)
    (check-true (<= 1000000 held 1200000) (format "~a bytes" held))
    (check-true (< (abs (- (small-block-bytes) before)) 65536))))
