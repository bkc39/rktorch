#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre id))
         (only-in ffi/vector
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
         (only-in racket/contract/base
                  ->
                  ->*
                  ->i
                  any/c
                  flat-contract?
                  flat-named-contract
                  integer-in
                  list/c
                  or/c)
         (only-in racket/list append-map)
         (only-in racket/match match)
         (only-in racket/math infinite? nan?)
         (only-in racket/string string-join)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../private/contract.rkt"
                  define/checked-out
                  define/contract-out
                  supplied-or)
         (only-in "autograd-ops.rkt" requires-grad!)
         (only-in "contracts.rkt" scalar/c)
         (only-in "device-type.rkt" device/c)
         (only-in "error.rkt" check-handle check-ok)
         (only-in "generator.rkt" generator-on? generator?)
         (only-in "ops.rkt"
                  any-float-dtype/c
                  default-device
                  device->type+index
                  dims-rest/c
                  dtype-symbols
                  dtype/c
                  float-dtype-max
                  placement
                  tensor-device
                  tensor-dtype
                  tensor-shape
                  to-device
                  to-dtype)
         (only-in "raw/creation.rkt"
                  tr-arange-on/raw
                  tr-empty-on/raw
                  tr-eye-on/raw
                  tr-from-bytes-on-device/raw
                  tr-from-bytes/raw
                  tr-from-data-f64-on-device/raw
                  tr-from-data-f64/raw
                  tr-from-data-i64-on-device/raw
                  tr-from-data-i64/raw
                  tr-from-data-on-device/raw
                  tr-from-data-u8-on-device/raw
                  tr-from-data-u8/raw
                  tr-from-data/raw
                  tr-full-i64-on/raw
                  tr-full-on/raw
                  tr-linspace-on/raw
                  tr-ones-on/raw
                  tr-zeros-on/raw)
         (only-in "raw/random.rkt"
                  tr-generator-draw-seed/raw
                  tr-rand-gen-on/raw
                  tr-randn-gen-on/raw
                  tr-randperm/raw)
         (only-in "raw/scalar.rkt" scalar-integer scalar-kind scalar-real)
         (only-in "raw/tensor.rkt" dtype-bytes integer-dtype?)
         (only-in "structs.rkt" tensor? wrap-tensor))

(define (wrap who h)
  (wrap-tensor (check-handle who h)))

(define shape-rest/c (or/c (list/c dims-rest/c) dims-rest/c))

(define (shape-of dims)
  (if (and (pair? dims) (list? (car dims))) (car dims) dims))

(define (finish out requires-grad?)
  (if requires-grad? (requires-grad! out) out))

(define (shaped who raw dims device dtype requires-grad? . extra)
  (define shape (shape-of dims))
  (define-values (type index dt) (placement device dtype))
  (finish (wrap who
                (apply raw (list->s64vector shape) (length shape)
                       (append extra (list type index dt))))
          requires-grad?))

(define-syntax-parse-rule (define-shaped define/out:id name:id raw:id)
  (define/out (name #:device [device #f] #:dtype [dtype #f]
                    #:requires-grad? [requires-grad? #f]
                    . dims)
    (->* [] [#:device device/c #:dtype dtype/c #:requires-grad? boolean?]
         #:rest shape-rest/c tensor?)
    (shaped 'name raw dims device dtype requires-grad?)))

(define-shaped define/checked-out zeros tr-zeros-on/raw)
(define-shaped define/contract-out ones tr-ones-on/raw)
(define-shaped define/contract-out empty-tensor tr-empty-on/raw)

(define (integer-range dtype)
  (define patterns (expt 2 (* 8 (hash-ref dtype-bytes dtype))))
  (define lowest (if (eq? dtype 'uint8) 0 (- (/ patterns 2))))
  (values lowest (+ lowest patterns -1)))

(define (fill-verdict value dtype)
  (define limit (hash-ref float-dtype-max dtype #f))
  (match dtype
    [_ #:when limit
       (or (<= (- limit) value limit)
           (nan? value)
           (infinite? value)
           (format "a ~a fill value must be NaN, infinite or within ±~a"
                   dtype limit))]
    [(? integer-dtype?)
     (define-values (lowest highest) (integer-range dtype))
     (or (and (integer? value) (<= lowest value highest))
         (case dtype
           [(int64) "an int64 fill value must be an integer from -2^63 to 2^63 - 1"]
           [else (format "~a ~a fill value must be an integer from ~a to ~a"
                         (if (eq? dtype 'uint8) "a" "an") dtype lowest highest)]))]
    ['bool
     (or (and (integer? value) (<= 0 value 1))
         "a bool fill value must be 0 or 1")]
    [_ (error 'fill-verdict "no fill range for dtype ~e" dtype)]))

(define/contract-out (fill-value/c [dtype 'float32]) ;; noqa
  (->* [] [dtype/c] flat-contract?)
  (flat-named-contract
   (string->symbol (format "~a-fill-value" dtype))
   (lambda (v) (and (real? v) (eq? #t (fill-verdict v dtype))))))

(define/contract-out (full value #:device [device #f] #:dtype [dtype #f]
                           #:requires-grad? [requires-grad? #f]
                           . dims)
  (->i ([value real?])
       (#:device [device device/c]
        #:dtype [dtype dtype/c]
        #:requires-grad? [requires-grad? boolean?])
       #:rest [dims shape-rest/c]
       #:pre/desc (value dtype)
       (fill-verdict value (supplied-or dtype 'float32))
       [result tensor?])
  (match dtype
    ['int64 (shaped 'full tr-full-i64-on/raw dims device dtype requires-grad?
                    (inexact->exact value))]
    [_ (shaped 'full tr-full-on/raw dims device dtype requires-grad?
               (exact->inexact value))]))

(define/contract-out size/c flat-contract? ;; noqa
  (flat-named-contract 'size (integer-in 0 (sub1 (expt 2 63)))))

(define (drawn who raw dims device dtype requires-grad? generator)
  (define shape (shape-of dims))
  (define-values (type index dt) (placement device dtype))
  (finish (wrap who (raw (list->s64vector shape) (length shape) type index dt
                         generator))
          requires-grad?))

(define-syntax-parse-rule (define-draw name:id raw:id)
  (define/contract-out (name #:device [device #f] #:dtype [dtype #f] ;; noqa
                             #:requires-grad? [requires-grad? #f]
                             #:generator [generator #f]
                             . dims)
    (->i ()
         (#:device [device device/c]
          #:dtype [dtype any-float-dtype/c]
          #:requires-grad? [requires-grad? boolean?]
          #:generator [generator (or/c generator? #f)])
         #:rest [dims shape-rest/c]
         #:pre/name (device generator)
         "the generator lives on the target device"
         (generator-on? (supplied-or generator) (supplied-or device))
         [result tensor?])
    (drawn 'name raw dims device dtype requires-grad? generator)))

(define-draw randn tr-randn-gen-on/raw)
(define-draw rand tr-rand-gen-on/raw)

(define/contract-out (randperm n #:generator [generator #f]) ;; noqa
  (->i ([n size/c])
       (#:generator [generator (or/c generator? #f)])
       #:pre/name (generator) "the generator lives on the CPU"
       (generator-on? (supplied-or generator) 'cpu)
       [result tensor?])
  (wrap 'randperm (tr-randperm/raw n generator)))

(define/contract-out (draw-seed #:generator [generator #f]) ;; noqa
  (->* [] [#:generator (or/c generator? #f)] exact-nonnegative-integer?)
  (define-values (rc seed) (tr-generator-draw-seed/raw generator))
  (check-ok rc 'draw-seed)
  seed)

(define (like t device dtype)
  (values (or device (tensor-device t)) (or dtype (tensor-dtype t))))

(define-syntax-parse-rule (define-like name:id build:id)
  (define/contract-out (name t #:device [device #f] #:dtype [dtype #f] ;; noqa
                             #:requires-grad? [requires-grad? #f])
    (->* [tensor?] [#:device device/c #:dtype dtype/c #:requires-grad? boolean?]
         tensor?)
    (define-values (dev dt) (like t device dtype))
    (build (tensor-shape t) #:device dev #:dtype dt
           #:requires-grad? requires-grad?)))

(define-like zeros-like zeros)
(define-like ones-like ones)
(define-like empty-like empty-tensor)

(define/contract-out (full-like t value #:device [device #f] #:dtype [dtype #f] ;; noqa
                                #:requires-grad? [requires-grad? #f])
  (->i ([t tensor?] [value real?])
       (#:device [device device/c]
        #:dtype [dtype dtype/c]
        #:requires-grad? [requires-grad? boolean?])
       #:pre/desc (t value dtype)
       (fill-verdict value (supplied-or dtype (tensor-dtype t)))
       [result tensor?])
  (define-values (dev dt) (like t device dtype))
  (full value (tensor-shape t) #:device dev #:dtype dt
        #:requires-grad? requires-grad?))

(define-syntax-parse-rule (define-draw-like name:id draw:id)
  (define/contract-out (name t #:device [device #f] #:dtype [dtype #f] ;; noqa
                             #:requires-grad? [requires-grad? #f]
                             #:generator [generator #f])
    (->i ([t tensor?])
         (#:device [device device/c]
          #:dtype [dtype any-float-dtype/c]
          #:requires-grad? [requires-grad? boolean?]
          #:generator [generator (or/c generator? #f)])
         #:pre/name (t device generator)
         "the generator lives on the target device"
         (generator-on? (supplied-or generator)
                        (or (supplied-or device) (tensor-device t)))
         [result tensor?])
    (define-values (dev dt) (like t device dtype))
    (draw (tensor-shape t) #:device dev #:dtype dt #:generator generator
          #:requires-grad? requires-grad?)))

(define-draw-like randn-like randn)
(define-draw-like rand-like rand)

(define/contract-out (arange a [b #f] [c #f]
                             #:device [device #f] #:dtype [dtype #f]
                             #:requires-grad? [requires-grad? #f])
  (->* [real?]
       [real? real?
        #:device device/c #:dtype dtype/c #:requires-grad? boolean?]
       tensor?)
  (define-values (start end step)
    (cond
      [(not b) (values 0 a 1)]
      [(not c) (values a b 1)]
      [else (values a b c)]))
  (define-values (type index dt) (placement device dtype))
  (finish (wrap 'arange
                (tr-arange-on/raw (exact->inexact start)
                                  (exact->inexact end)
                                  (exact->inexact step)
                                  type index dt))
          requires-grad?))

(define non-bool-dtype/c
  (flat-named-contract 'non-bool-dtype (apply or/c (remq 'bool dtype-symbols))))

(define/contract-out (linspace start end steps ;; noqa
                               #:device [device #f] #:dtype [dtype #f]
                               #:requires-grad? [requires-grad? #f])
  (->* [scalar/c scalar/c exact-nonnegative-integer?]
       [#:device device/c #:dtype non-bool-dtype/c #:requires-grad? boolean?]
       tensor?)
  (define-values (type index dt) (placement device dtype))
  (define (kind endpoint) (scalar-kind 'linspace endpoint))
  (finish (wrap 'linspace
                (tr-linspace-on/raw (scalar-real start) (scalar-integer start) (kind start)
                                    (scalar-real end) (scalar-integer end) (kind end)
                                    steps type index dt))
          requires-grad?))

(define/contract-out (eye n [m n]
                          #:device [device #f] #:dtype [dtype #f]
                          #:requires-grad? [requires-grad? #f])
  (->* [exact-nonnegative-integer?]
       [exact-nonnegative-integer?
        #:device device/c #:dtype dtype/c #:requires-grad? boolean?]
       tensor?)
  (define-values (type index dt) (placement device dtype))
  (finish (wrap 'eye (tr-eye-on/raw n m type index dt)) requires-grad?))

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

(define (exact-int64 x)
  (cond
    [(exact-integer? x) x]
    [(rational? x) (inexact->exact (truncate x))]
    [else
     (error 'tensor "cannot convert non-finite value to int64: ~e" x)]))

(define (integers-within dtype xs)
  (define-values (lowest highest) (integer-range dtype))
  (for/list ([x (in-list xs)])
    (cond
      [(not (rational? x)) (error 'tensor "cannot convert non-finite value to ~a: ~e" dtype x)]
      [(and (<= lowest x) (< x (add1 highest))) (inexact->exact (truncate x))]
      [else (error 'tensor "cannot convert value to ~a (~a to ~a): ~e" dtype lowest highest x)])))

(define (small-integers->bytes flat dtype)
  (define size (hash-ref dtype-bytes dtype))
  (define out (make-bytes (* size (length flat))))
  (for ([x (in-list (integers-within dtype flat))]
        [start (in-range 0 (bytes-length out) size)])
    (integer->integer-bytes x size #t (system-big-endian?) out start))
  out)

(define (infer-dtype flat)
  (cond
    [(null? flat) 'float32]
    [(andmap exact-integer? flat) 'int64]
    [else 'float32]))

(define tensor-dtypes
  '(float32 float64 int64 int32 int16 int8 uint8 float16 bfloat16))

(define/checked-out (tensor data
                            #:requires-grad? [requires-grad? #f]
                            #:device [device #f]
                            #:dtype [dtype #f])
  (->* [(or/c real? list? vector? f32vector? f64vector? s64vector? bytes?)]
       [#:requires-grad? boolean?
        #:device (or/c #f device/c)
        #:dtype (apply or/c #f tensor-dtypes)]
       tensor?)
  (unless (or (not dtype) (memq dtype tensor-dtypes))
    (error 'tensor "unsupported #:dtype (~a): ~e"
           (string-join (map symbol->string tensor-dtypes) ", " #:before-last " or ")
           dtype))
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
       (case (or dtype (infer-dtype flat))
         [(int64)
          (values 'int64
                  (list->s64vector (map exact-int64 flat))
                  (length flat))]
         [(uint8)
          (values 'uint8 (list->bytes (integers-within 'uint8 flat)) (length flat))]
         [(int8 int16 int32)
          (values dtype (small-integers->bytes flat dtype) (length flat))]
         [(float64)
          (values 'float64
                  (list->f64vector (map exact->inexact flat))
                  (length flat))]
         [else
          (values 'float32
                  (list->f32vector (map exact->inexact flat))
                  (length flat))])]))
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
            [(int8 int16 int32) (from-bytes payload dtype dims build-on)]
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
