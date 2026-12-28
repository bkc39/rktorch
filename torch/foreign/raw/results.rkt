#lang racket/base

(require (only-in ffi/unsafe _fun _pointer _void cblock->list get-ffi-obj)
         (only-in "native-library.rkt" native-library)
         (only-in "race-points.rkt" race-point)
         (only-in "syntax.rkt" _Tensor/null))

(provide take-handles!)

(define free-array!
  (get-ffi-obj "tr_tensor_array_free" native-library (_fun _pointer -> _void)))

(define (take-handles! array count)
  (define handles (cblock->list array _Tensor/null count))
  (free-array! array)
  (race-point handles-taken handles)
  handles)
