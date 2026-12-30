#lang racket/base

(require (only-in ffi/unsafe _bytes _double _fun _int64 _uint64)
         (only-in ffi/vector _f32vector _f64vector _s64vector)
         (only-in "memory.rkt" _tr-device-type tensor-allocator)
         (only-in "scalar.rkt" scalar-integer scalar-kind scalar-real)
         (only-in "syntax.rkt" _Tensor/null define-torch)
         (only-in "tensor.rkt" _tr-dtype))

(provide tr-arange-on/raw
         tr-empty-on/raw
         tr-eye-on/raw
         tr-linspace-on/raw
         tr-zeros/raw
         tr-zeros-on/raw
         tr-ones/raw
         tr-ones-on/raw
         tr-full/raw
         tr-full-on/raw
         tr-full-i64-on/raw
         tr-arange/raw
         tr-eye/raw
         tr-from-data/raw
         tr-from-data-f64-on-device/raw
         tr-from-data-f64/raw
         tr-from-data-i64-on-device/raw
         tr-from-data-i64/raw
         tr-from-data-on-device/raw
         tr-from-data-u8-on-device/raw
         tr-from-data-u8/raw
         tr-from-bytes/raw
         tr-from-bytes-on-device/raw)

(define-torch tr-from-bytes/raw
  (_fun (data : _bytes)
        (nbytes : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_from_bytes
  #:wrap tensor-allocator)

(define-torch tr-from-bytes-on-device/raw
  (_fun (data : _bytes)
        (nbytes : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (dtype : _tr-dtype)
        (device-type : _tr-device-type)
        (device-index : _int64)
        -> _Tensor/null)
  #:c-id tr_from_bytes_on_device
  #:wrap tensor-allocator)

(define-torch tr-zeros/raw
  (_fun (dims : (_s64vector i)) (ndim : _int64) -> _Tensor/null)
  #:c-id tr_zeros
  #:wrap tensor-allocator)

(define-torch tr-ones/raw
  (_fun (dims : (_s64vector i)) (ndim : _int64) -> _Tensor/null)
  #:c-id tr_ones
  #:wrap tensor-allocator)

(define-torch tr-full/raw
  (_fun (dims : (_s64vector i)) (ndim : _int64) (value : _double) -> _Tensor/null)
  #:c-id tr_full
  #:wrap tensor-allocator)

(define-torch tr-zeros-on/raw
  (_fun (dims : (_s64vector i))
        (ndim : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_zeros_on
  #:wrap tensor-allocator)

(define-torch tr-ones-on/raw
  (_fun (dims : (_s64vector i))
        (ndim : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_ones_on
  #:wrap tensor-allocator)

(define-torch tr-empty-on/raw
  (_fun (dims : (_s64vector i))
        (ndim : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_empty_on
  #:wrap tensor-allocator)

(define-torch tr-full-on/raw
  (_fun (dims : (_s64vector i))
        (ndim : _int64)
        (value : _double)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_full_on
  #:wrap tensor-allocator)

(define-torch tr-full-i64-on/raw
  (_fun (dims : (_s64vector i))
        (ndim : _int64)
        (value : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_full_i64_on
  #:wrap tensor-allocator)

(define-torch tr-arange-on/raw
  (_fun (start : _double)
        (end : _double)
        (step : _double)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_arange_on
  #:wrap tensor-allocator)

(define-torch linspace-on/raw
  (_fun (start : _double)
        (start-integer : _int64)
        (start-kind : _int64)
        (end : _double)
        (end-integer : _int64)
        (end-kind : _int64)
        (steps : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_linspace_on
  #:wrap tensor-allocator)

(define (tr-linspace-on/raw who start end steps type index dtype)
  (linspace-on/raw (scalar-real start) (scalar-integer start) (scalar-kind who start)
                   (scalar-real end) (scalar-integer end) (scalar-kind who end)
                   steps type index dtype))

(define-torch tr-eye-on/raw
  (_fun (n : _int64)
        (m : _int64)
        (type : _tr-device-type)
        (index : _int64)
        (dtype : _tr-dtype)
        -> _Tensor/null)
  #:c-id tr_eye_on
  #:wrap tensor-allocator)

(define-torch tr-arange/raw
  (_fun (start : _double) (end : _double) (step : _double) -> _Tensor/null)
  #:c-id tr_arange
  #:wrap tensor-allocator)

(define-torch tr-eye/raw
  (_fun (n : _int64) (m : _int64) -> _Tensor/null)
  #:c-id tr_eye
  #:wrap tensor-allocator)

(define-torch tr-from-data/raw
  (_fun (data : (_f32vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data
  #:wrap tensor-allocator)

(define-torch tr-from-data-on-device/raw
  (_fun (data : (_f32vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (device-type : _tr-device-type)
        (device-index : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_on_device
  #:wrap tensor-allocator)

(define-torch tr-from-data-i64/raw
  (_fun (data : (_s64vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_i64
  #:wrap tensor-allocator)

(define-torch tr-from-data-i64-on-device/raw
  (_fun (data : (_s64vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (device-type : _tr-device-type)
        (device-index : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_i64_on_device
  #:wrap tensor-allocator)

(define-torch tr-from-data-f64/raw
  (_fun (data : (_f64vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_f64
  #:wrap tensor-allocator)

(define-torch tr-from-data-f64-on-device/raw
  (_fun (data : (_f64vector i))
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (device-type : _tr-device-type)
        (device-index : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_f64_on_device
  #:wrap tensor-allocator)

(define-torch tr-from-data-u8/raw
  (_fun (data : _bytes)
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_u8
  #:wrap tensor-allocator)

(define-torch tr-from-data-u8-on-device/raw
  (_fun (data : _bytes)
        (numel : _uint64)
        (dims : (_s64vector i))
        (ndim : _int64)
        (device-type : _tr-device-type)
        (device-index : _int64)
        -> _Tensor/null)
  #:c-id tr_from_data_u8_on_device
  #:wrap tensor-allocator)
