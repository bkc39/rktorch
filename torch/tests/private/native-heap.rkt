#lang racket/base

(require (only-in ffi/unsafe _fun _int _size define-cstruct get-ffi-obj))

(provide small-block-bytes)

(define-cstruct _mallinfo2
  ([arena _size]
   [ordblks _size]
   [smblks _size]
   [hblks _size]
   [hblkhd _size]
   [usmblks _size]
   [fsmblks _size]
   [uordblks _size]
   [fordblks _size]
   [keepcost _size]))

(define heap-statistics
  (get-ffi-obj "mallinfo2" #f (_fun -> _mallinfo2) (lambda () #f)))

(define mmap-threshold -3)

(define pin-mmap-threshold!
  (get-ffi-obj "mallopt" #f (_fun (_int = mmap-threshold) (_int = 131072) -> _int)
               (lambda () void)))

(define (small-block-bytes)
  (cond
    [heap-statistics
     (pin-mmap-threshold!)
     (mallinfo2-uordblks (heap-statistics))]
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
