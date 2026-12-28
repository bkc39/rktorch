#lang racket/base

(require (only-in ffi/unsafe _fun _pointer _void get-ffi-obj ptr-ref)
         (only-in "native-library.rkt" native-library)
         (only-in "race-points.rkt" race-point)
         (only-in "syntax.rkt" _Tensor/null))

(provide take-handles!)

(define free-array!
  (get-ffi-obj "tr_tensor_array_free" native-library (_fun _pointer -> _void)))

(define (take-handles! array count)
  (define handles
    (for/list ([i (in-range count)])
      (ptr-ref array _Tensor/null i)))
  (free-array! array)
  (race-point handles-taken handles)
  handles)
