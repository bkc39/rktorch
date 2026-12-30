#lang racket/base

(require (only-in ffi/vector
                  f32vector->list
                  f32vector-length
                  f32vector?
                  f64vector->list
                  f64vector-length
                  f64vector?
                  list->f32vector
                  list->f64vector
                  list->s64vector
                  s64vector->list
                  s64vector-length
                  s64vector?)
         (only-in racket/contract/base ->* flat-contract-predicate or/c)
         (only-in racket/list append-map)
         (only-in "../private/contract.rkt" define/checked-out define/contract-out)
         (only-in "autograd-ops.rkt" requires-grad!)
         (only-in "contracts.rkt" fillable/c)
         (only-in "device-type.rkt" device/c)
         (only-in "error.rkt" check-handle)
         (only-in "fill-rule.rkt"
                  boolean->number integer-range-text integer-store stored-number)
         (only-in "ops.rkt"
                  default-device device->type+index dims-rest/c dtype/c to-device to-dtype)
         (only-in "raw/creation.rkt"
                  tr-from-bytes-on-device/raw
                  tr-from-bytes/raw
                  tr-from-data-f64-on-device/raw
                  tr-from-data-f64/raw
                  tr-from-data-i64-on-device/raw
                  tr-from-data-i64/raw
                  tr-from-data-on-device/raw
                  tr-from-data-u8-on-device/raw
                  tr-from-data-u8/raw
                  tr-from-data/raw)
         (only-in "raw/tensor.rkt" dtype-bytes)
         (only-in "structs.rkt" tensor? wrap-tensor))

(provide fillable? infer-dtype wrap)

(define (wrap who h)
  (wrap-tensor (check-handle who h)))

(define fillable? (flat-contract-predicate fillable/c))

(define (infer-dtype numbers)
  (cond
    [(null? numbers) 'float32]
    [(andmap boolean? numbers) 'bool]
    [(andmap (lambda (x) (or (boolean? x) (exact-integer? x))) numbers) 'int64]
    [else 'float32]))

(define (nested-dims data)
  (cond
    [(list? data)
     (if (null? data) '(0) (cons (length data) (nested-dims (car data))))]
    [(vector? data)
     (if (zero? (vector-length data))
         '(0)
         (cons (vector-length data) (nested-dims (vector-ref data 0))))]
    [(f32vector? data) (list (f32vector-length data))]
    [(f64vector? data) (list (f64vector-length data))]
    [(s64vector? data) (list (s64vector-length data))]
    [(bytes? data) (list (bytes-length data))]
    [else '()]))

(define (sequence-children data)
  (cond
    [(list? data) data]
    [(vector? data) (vector->list data)]
    [(f32vector? data) (f32vector->list data)]
    [(f64vector? data) (f64vector->list data)]
    [(s64vector? data) (s64vector->list data)]
    [(bytes? data) (bytes->list data)]
    [else #f]))

(define (sequence-flatten data)
  (define kids (sequence-children data))
  (if kids (append-map sequence-flatten kids) (list data)))

(define (check-regular data dims d)
  (define kids (sequence-children data))
  (cond
    [(null? dims)
     (when kids
       (error 'tensor
              "ragged nested sequence: unexpected sequence at dim ~a: ~e"
              d data))]
    [(not kids)
     (error 'tensor
            (string-append "ragged nested sequence: expected sequence of"
                           " length ~a at dim ~a, got ~e")
            (car dims) d data)]
    [(not (= (length kids) (car dims)))
     (error 'tensor
            (string-append "ragged nested sequence: expected sequence of"
                           " length ~a at dim ~a, got length ~a")
            (car dims) d (length kids))]
    [else
     (for ([kid (in-list kids)])
       (check-regular kid (cdr dims) (add1 d)))]))

(define (flat-number x)
  (unless (fillable? x)
    (error 'tensor "expected a real or a boolean, got ~e" x))
  (boolean->number x))

(define (integers-within dtype xs)
  (define stored (integer-store dtype))
  (define (stored-or-refused x)
    (or (stored x)
        (error 'tensor "cannot convert ~a to ~a (~a): ~e"
               (if (rational? x) "value" "non-finite value")
               dtype (integer-range-text dtype) x)))
  (if (and (eq? dtype 'int64) (andmap fixnum? xs))
      xs
      (map stored-or-refused xs)))

(define (small-integers->bytes flat dtype)
  (define size (hash-ref dtype-bytes dtype))
  (define out (make-bytes (* size (length flat))))
  (for ([x (in-list (integers-within dtype flat))]
        [start (in-range 0 (bytes-length out) size)])
    (integer->integer-bytes x size #t (system-big-endian?) out start))
  out)

(define (payload-of numbers dtype)
  (case dtype
    [(int64) (list->s64vector (integers-within dtype numbers))]
    [(uint8) (list->bytes (integers-within dtype numbers))]
    [(int8 int16 int32) (small-integers->bytes numbers dtype)]
    [(bool) (list->bytes (map (lambda (x) (stored-number x dtype)) numbers))]
    [(float64) (list->f64vector (map exact->inexact numbers))]
    [else (list->f32vector (map exact->inexact numbers))]))

(define/checked-out (tensor data
                            #:requires-grad? [requires-grad? #f]
                            #:device [device #f]
                            #:dtype [dtype #f])
  (->* [(or/c real? boolean? list? vector? f32vector? f64vector? s64vector? bytes?)]
       [#:requires-grad? boolean?
        #:device (or/c #f device/c)
        #:dtype (or/c #f dtype/c)]
       tensor?)
  (define dims (nested-dims data))
  (define-values (chosen payload numel)
    (cond
      [(and (bytes? data) (not (eq? dtype 'int8)))
       (values 'uint8 data (bytes-length data))]
      [(and (f32vector? data) (memq dtype '(#f float32)))
       (values 'float32 data (f32vector-length data))]
      [(and (f64vector? data) (memq dtype '(#f float64)))
       (values 'float64 data (f64vector-length data))]
      [(and (s64vector? data) (memq dtype '(#f int64)))
       (values 'int64 data (s64vector-length data))]
      [else
       (check-regular data dims 0)
       (define flat (sequence-flatten data))
       (define built (or dtype (infer-dtype flat)))
       (define numbers (if (andmap real? flat) flat (map flat-number flat)))
       (values built (payload-of numbers built) (length numbers))]))
  (define dim-vec (list->s64vector dims))
  (define ndim (length dims))
  (define narrow?
    (or (and (bytes? data) dtype (not (eq? dtype chosen)))
        (and (memq dtype '(float16 bfloat16)) #t)))
  ;; only the half pair is built wide and cast down, so only it is staged on
  ;; the CPU, where no accelerator holds the wide copy and the narrow one at
  ;; once; bytes are built at their own size and only widen, so they are
  ;; built where they are wanted and widened there
  (define stage? (and narrow? (not (bytes? data))))
  ;; the destination is fixed before the build, as every other constructor
  ;; fixes it, so a default that changes meanwhile does not move the result
  (define lands-on (and stage? (or device (default-device))))
  (define build-on (if stage? 'cpu device))
  (define-values (type index)
    (if build-on (device->type+index build-on) (values #f #f)))
  (define out
    (wrap 'tensor
          (case chosen
            [(int64)
             (if build-on
                 (tr-from-data-i64-on-device/raw payload numel dim-vec ndim
                                                 type index)
                 (tr-from-data-i64/raw payload numel dim-vec ndim))]
            [(float64)
             (if build-on
                 (tr-from-data-f64-on-device/raw payload numel dim-vec ndim
                                                 type index)
                 (tr-from-data-f64/raw payload numel dim-vec ndim))]
            [(uint8)
             (if build-on
                 (tr-from-data-u8-on-device/raw payload numel dim-vec ndim
                                                type index)
                 (tr-from-data-u8/raw payload numel dim-vec ndim))]
            [(int8 int16 int32 bool) (from-bytes payload chosen dims build-on)]
            [else
             (if build-on
                 (tr-from-data-on-device/raw payload numel dim-vec ndim
                                             type index)
                 (tr-from-data/raw payload numel dim-vec ndim))])))
  ;; the half pair has no host vector type, so it is built as float32 and
  ;; narrowed natively, like a byte string asked for another dtype
  (define typed
    (cond
      [stage? (to-device (to-dtype out dtype) lands-on)]
      [narrow? (to-dtype out dtype)]
      [else out]))
  (if requires-grad? (requires-grad! typed) typed))

(define (from-bytes bs dtype shape device)
  (define dims (list->s64vector shape))
  (cond
    [device
     (define-values (type index) (device->type+index device))
     (tr-from-bytes-on-device/raw bs (bytes-length bs) dims (length shape)
                                  dtype type index)]
    [else (tr-from-bytes/raw bs (bytes-length bs) dims (length shape) dtype)]))

(define/contract-out (bytes->tensor bs dtype shape #:device [device #f]) ;; noqa
  (->* [bytes? dtype/c dims-rest/c] [#:device (or/c #f device/c)] tensor?)
  (wrap 'bytes->tensor (from-bytes bs dtype shape device)))
