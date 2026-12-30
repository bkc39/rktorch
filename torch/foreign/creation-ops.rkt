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
                  -> ->* ->i any/c flat-contract-predicate flat-contract? flat-named-contract
                  or/c unsupplied-arg?)
         (only-in racket/list append-map)
         (only-in racket/match match match-define)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../generated.rkt" random-from!)
         (only-in "../private/contract.rkt"
                  define/checked-out
                  define/contract-out
                  supplied-or)
         (only-in "autograd-ops.rkt" requires-grad!)
         (only-in "contracts.rkt" fillable/c gradient-verdict index/c range-verdict scalar/c)
         (only-in "device-type.rkt" device/c)
         (only-in "error.rkt" check-handle check-ok)
         (only-in "fill-rule.rkt"
                  boolean->number fill-verdict integer-range-text integer-store
                  stored-number)
         (only-in "generator.rkt" generator-on? generator?)
         (only-in "ops.rkt"
                  any-float-dtype/c
                  default-device
                  device->type+index
                  dims-rest/c
                  dtype-symbols
                  dtype/c
                  placement
                  size/c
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
         (only-in "raw/tensor.rkt" dtype-bytes)
         (only-in "shape-contracts.rkt" listed randint-verdict shape-rest/c sizes/c)
         (only-in "structs.rkt" tensor? wrap-tensor)
         (only-in "tensor-ops.rkt" add mul))

(define (wrap who h)
  (wrap-tensor (check-handle who h)))

(define (finish out requires-grad?)
  (if requires-grad? (requires-grad! out) out))

(define (shaped who raw dims device dtype requires-grad? . extra)
  (define shape (listed dims))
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

(define (infer-dtype numbers)
  (cond
    [(null? numbers) 'float32]
    [(andmap boolean? numbers) 'bool]
    [(andmap (lambda (x) (or (boolean? x) (exact-integer? x))) numbers) 'int64]
    [else 'float32]))

(define (chosen-dtype dtype numbers)
  (or (supplied-or dtype) (infer-dtype numbers)))

(define-shaped define/checked-out zeros tr-zeros-on/raw)
(define-shaped define/contract-out ones tr-ones-on/raw)
(define-shaped define/contract-out empty-tensor tr-empty-on/raw)

(define fillable? (flat-contract-predicate fillable/c))

(define/contract-out (fill-value/c [dtype 'float32]) ;; noqa
  (->* [] [dtype/c] flat-contract?)
  (flat-named-contract
   (string->symbol (format "~a-fill-value" dtype))
   (lambda (v) (and (fillable? v) (eq? #t (fill-verdict v dtype))))))

(define/contract-out (full value #:device [device #f] #:dtype [dtype #f]
                           #:requires-grad? [requires-grad? #f]
                           . dims)
  (->i ([value fillable/c])
       (#:device [device device/c]
        #:dtype [dtype dtype/c]
        #:requires-grad? [requires-grad? boolean?])
       #:rest [dims shape-rest/c]
       #:pre/desc (value dtype)
       (fill-verdict value (chosen-dtype dtype (list value)))
       #:pre/desc (value dtype requires-grad?)
       (gradient-verdict (chosen-dtype dtype (list value)) (supplied-or requires-grad?))
       [result tensor?])
  (define chosen (chosen-dtype dtype (list value)))
  (define stored (stored-number value chosen))
  (match chosen
    ['int64 (shaped 'full tr-full-i64-on/raw dims device chosen requires-grad? stored)]
    [_ (shaped 'full tr-full-on/raw dims device chosen requires-grad?
               (exact->inexact stored))]))

(define (drawn who raw dims device dtype requires-grad? generator)
  (define shape (listed dims))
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

(define/contract-out (randint a b [c #f] ;; noqa
                              #:device [device #f] #:dtype [dtype #f]
                              #:requires-grad? [requires-grad? #f]
                              #:generator [generator #f])
  (->i ([a index/c] [b (c) (if (unsupplied-arg? c) sizes/c index/c)])
       ([c sizes/c]
        #:device [device device/c]
        #:dtype [dtype dtype/c]
        #:requires-grad? [requires-grad? boolean?]
        #:generator [generator (or/c generator? #f)])
       #:pre/desc (a b c dtype)
       (let-values ([(low high) (if (unsupplied-arg? c) (values 0 a) (values a b))])
         (randint-verdict low high (supplied-or dtype 'int64)))
       #:pre/desc (dtype requires-grad?)
       (gradient-verdict (supplied-or dtype 'int64) (supplied-or requires-grad?))
       #:pre/name (device generator)
       "the generator lives on the target device"
       (generator-on? (supplied-or generator) (supplied-or device))
       [result tensor?])
  (define-values (low high size) (if c (values a b c) (values 0 a b)))
  (define out (shaped 'randint tr-empty-on/raw size device (or dtype 'int64) #f))
  (random-from! out low high generator)
  (finish out requires-grad?))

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

(define (like-gradient-verdict t dtype requires-grad?)
  (or (not requires-grad?)
      (gradient-verdict (or dtype (tensor-dtype t)) requires-grad?)))

(define-syntax-parse-rule (define-like name:id build:id)
  (define/contract-out (name t #:device [device #f] #:dtype [dtype #f] ;; noqa
                             #:requires-grad? [requires-grad? #f])
    (->i ([t tensor?])
         (#:device [device device/c]
          #:dtype [dtype dtype/c]
          #:requires-grad? [requires-grad? boolean?])
         #:pre/desc (t dtype requires-grad?)
         (like-gradient-verdict t (supplied-or dtype) (supplied-or requires-grad?))
         [result tensor?])
    (define-values (dev dt) (like t device dtype))
    (build (tensor-shape t) #:device dev #:dtype dt
           #:requires-grad? requires-grad?)))

(define-like zeros-like zeros)
(define-like ones-like ones)
(define-like empty-like empty-tensor)

(define/contract-out (full-like t value #:device [device #f] #:dtype [dtype #f] ;; noqa
                                #:requires-grad? [requires-grad? #f])
  (->i ([t tensor?] [value fillable/c])
       (#:device [device device/c]
        #:dtype [dtype dtype/c]
        #:requires-grad? [requires-grad? boolean?])
       #:pre/desc (t value dtype)
       (fill-verdict value (supplied-or dtype (tensor-dtype t)))
       #:pre/desc (t dtype requires-grad?)
       (like-gradient-verdict t (supplied-or dtype) (supplied-or requires-grad?))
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

(define non-bool-dtype/c
  (flat-named-contract 'non-bool-dtype (apply or/c (remq 'bool dtype-symbols))))

(define (start+end+step a b c)
  (cond
    [(not b) (list 0 a 1)]
    [(not c) (list a b 1)]
    [else (list a b c)]))

(define (past-doubles? start end step)
  (define widest (max (abs start) (abs end) (abs step) (abs (- end start))))
  (> widest (expt 2 53)))

(define (counted start end step device dtype)
  (define-values (type index dt) (placement device dtype))
  (wrap 'arange
        (tr-arange-on/raw (exact->inexact start) (exact->inexact end) (exact->inexact step)
                          type index dt)))

(define (counted-exactly device start end step)
  (define n (~> (- end start) (/ step) ceiling))
  (~> (counted 0 n 1 device 'int64)
      (mul (truncate step))
      (add (truncate start))))

(define/contract-out (arange a [b #f] [c #f]
                             #:device [device #f] #:dtype [dtype #f]
                             #:requires-grad? [requires-grad? #f])
  (->i ([a scalar/c])
       ([b scalar/c]
        [c scalar/c]
        #:device [device device/c]
        #:dtype [dtype non-bool-dtype/c]
        #:requires-grad? [requires-grad? boolean?])
       #:pre/desc (a b c dtype requires-grad?)
       (let ([numbers (start+end+step a (supplied-or b) (supplied-or c))])
         (apply range-verdict (chosen-dtype dtype numbers) (supplied-or requires-grad?) numbers))
       [result tensor?])
  (define numbers (start+end+step a b c))
  (match-define (list start end step) numbers)
  (define chosen (chosen-dtype dtype numbers))
  (define exactly (and (eq? chosen 'int64) (map inexact->exact numbers)))
  (finish
   (if (and exactly (apply past-doubles? exactly))
       (apply counted-exactly device exactly)
       (counted start end step device chosen))
   requires-grad?))

(define/contract-out (linspace start end steps ;; noqa
                               #:device [device #f] #:dtype [dtype #f]
                               #:requires-grad? [requires-grad? #f])
  (->* [scalar/c scalar/c size/c]
       [#:device device/c #:dtype non-bool-dtype/c #:requires-grad? boolean?]
       tensor?)
  (define-values (type index dt) (placement device dtype))
  (finish (wrap 'linspace
                (tr-linspace-on/raw 'linspace start end steps type index dt))
          requires-grad?))

(define/contract-out (eye n [m n]
                          #:device [device #f] #:dtype [dtype #f]
                          #:requires-grad? [requires-grad? #f])
  (->* [size/c]
       [size/c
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
