#lang racket/base

(require ;; whole-module: the pattern's syntax classes live at phase 1 and
         ;; only-in would strip them
         syntax/parse/define
         (only-in ffi/vector
                  f32vector->list
                  f32vector?
                  f64vector->list
                  f64vector?
                  list->s64vector
                  make-f32vector
                  make-f64vector
                  make-s64vector
                  s64vector->list
                  s64vector-ref
                  s64vector?)
         (only-in racket/contract/base
                  -> ->* ->i and/c any any/c cons/c contract-out contract? flat-contract?
                  flat-named-contract integer-in list/c listof none/c or/c parameter/c)
         (only-in racket/match match)
         (only-in "../private/contract.rkt"
                  define/checked-out define/contract-out)
         (only-in "device-type.rkt"
                  [device make-device]
                  cpu-device cuda-device device-index device-type device/c
                  device? mps-device)
         (only-in "error.rkt" check-handle check-ok)
         (only-in "raw/cas.rkt" cas-add!)
         (only-in "raw/device.rkt"
                  tr-cuda-bf16-supported/raw
                  tr-cuda-device-count/raw
                  tr-cuda-empty-cache/raw
                  tr-cuda-is-available/raw
                  tr-cuda-mem-get-info/raw
                  tr-cuda-memory-stats/raw
                  tr-cuda-reset-peak-stats/raw
                  tr-cuda-set-allocator-settings/raw
                  tr-get-default-device/raw
                  tr-mps-empty-cache/raw
                  tr-mps-is-available/raw
                  tr-mps-memory-info/raw
                  tr-set-default-device/raw
                  tr-tensor-device/raw
                  tr-tensor-to!/raw
                  tr-tensor-to/raw)
         (only-in "raw/global.rkt" tr-manual-seed/raw tr-version/raw)
         (only-in "raw/memory.rkt"
                  collect-and-drain!
                  [finalizer-diagnostics raw:finalizer-diagnostics]
                  [finalizer-failures raw:finalizer-failures]
                  forget-gradient-adoptions!
                  [native-memory-unaccounted raw:native-memory-unaccounted]
                  [native-memory-use raw:native-memory-use]
                  oom-retry/status
                  reaccount!)
         (only-in "raw/pressure.rkt"
                  call-with-ledger
                  [native-collect-at-troughs raw:native-collect-at-troughs]
                  [native-collect-budget raw:native-collect-budget]
                  [native-collect-margin raw:native-collect-margin]
                  [native-memory-fraction raw:native-memory-fraction]
                  [native-memory-limit raw:native-memory-limit]
                  lower-shadows!
                  refresh-shadows!)
         (only-in "raw/race-points.rkt" race-point)
         (only-in "raw/scalar.rkt" int64? largest-int64)
         (only-in "raw/tensor.rkt"
                  dtype-code->symbol
                  integer-dtype?
                  tr-tensor-copy-bytes/raw
                  tr-tensor-copy-data-f64/raw
                  tr-tensor-copy-data-i64/raw
                  tr-tensor-copy-data-u8/raw
                  tr-tensor-copy-data/raw
                  tr-tensor-dtype/raw
                  tr-tensor-item/raw
                  tr-tensor-numel/raw)
         (only-in "structs.rkt"
                  handle->repr
                  handle->string
                  tensor-handle
                  tensor-impl-shape
                  tensor?
                  wrap-tensor))

(provide default-cuda-index
         device->type+index
         dims-rest/c
         dtype-symbols
         float-dtype-max
         float-dtype/c
         index/c
         placement
         type+index->device
         with-default-device)

(module+ unsafe
  (provide (contract-out
            [to! (->i ([t tensor?] [target (or/c device/c dtype/c)])
                      ([dtype (target) (dtype-after/c target)])
                      [result tensor?])])))

(define/checked-out size/c flat-contract?
  (flat-named-contract 'size (integer-in 0 largest-int64)))

(define index/c (flat-named-contract 'int64 int64?))

(define dims-rest/c (listof size/c))

(define dtype-symbols
  '(float32 float64 int64 int32 int16 int8 uint8 bool float16 bfloat16))

(define float-dtype-max
  (hasheq 'float16 65504.0
          'bfloat16 3.3895313892515355e38
          'float32 3.4028234663852886e38
          'float64 1.7976931348623157e308))

(define/checked-out dtype/c contract? (apply or/c dtype-symbols))

(define float-dtype/c (or/c 'float32 'float64))

(define zero-index/c (and/c exact-integer? zero?))

;; randn and rand construct at the dtype they are given, half included;
;; the spectral helpers in torch/audio take float-dtype/c and do not
(define/checked-out any-float-dtype/c contract? ;; noqa
  (or/c 'float32 'float64 'float16 'bfloat16))

;; the device and dtype go into native construction — never a default-device
;; scope or a construct-then-move hop through another device; the one
;; exception is `tensor`'s half path in from-data.rkt, which stages on
;; the CPU because no host vector type carries a half
(define (placement device dtype)
  (define-values (type index)
    (if device (device->type+index device) (values 'keep 0)))
  (values type index (or dtype 'keep)))

;; Python's argument order: a dtype target stands alone, a device target may
;; carry a dtype — the shape gets contract blame, not a runtime error
(define (dtype-after/c target)
  (if (memq target dtype-symbols) none/c dtype/c))

(define/contract-out (torch-version) (-> string?) ;; noqa
  (tr-version/raw))

(define/contract-out (manual-seed! seed) (-> exact-nonnegative-integer? void?)
  (check-ok (tr-manual-seed/raw seed) 'manual-seed!)
  (void))

(define element/c (or/c real? boolean?))

(define/checked-out (item t) (-> tensor? element/c)
  (define dt (known-dtype t))
  (cond
    [(and (integer-dtype? dt) (= 1 (tensor-numel t)))
     (define out (make-s64vector 1))
     (define-values (rc _n) (tr-tensor-copy-data-i64/raw t 1 out))
     (check-ok rc 'item)
     (s64vector-ref out 0)]
    [else
     (define-values (rc v) (tr-tensor-item/raw t))
     (check-ok rc 'item)
     (if (eq? dt 'bool) (not (zero? v)) v)]))

(define/checked-out (to-dtype t dtype) (-> tensor? dtype/c tensor?) ;; noqa
  (to t dtype))

(define/checked-out (tensor-dtype t) (-> tensor? dtype/c)
  (define-values (rc code) (tr-tensor-dtype/raw t))
  (check-ok rc 'tensor-dtype)
  (or (dtype-code->symbol code)
      (error 'tensor-dtype "unsupported dtype code: ~a" code)))

(define (known-dtype t)
  (define-values (rc code) (tr-tensor-dtype/raw t))
  (and (zero? rc) (dtype-code->symbol code)))

(define (device->type+index dev)
  (cond
    [(device? dev) (values (device-type dev) (device-index dev))]
    [(eq? dev 'cpu) (values 'cpu 0)]
    [(eq? dev 'cuda) (values 'cuda 0)]
    [(eq? dev 'mps) (values 'mps 0)]
    [(pair? dev) (values 'cuda (cadr dev))]
    [else (error 'device "unsupported device: ~e" dev)]))

(define (type+index->device type index)
  (case type
    [(cpu) (cpu-device)]
    [(mps) (mps-device)]
    [else (cuda-device index)]))

(define/checked-out (cuda-available?) (-> boolean?)
  (= 1 (tr-cuda-is-available/raw)))

(define (default-cuda-index)
  (define dev (default-device))
  (if (eq? (device-type dev) 'cuda) (device-index dev) 0))

(define/checked-out (cuda-bfloat16-supported? [index (default-cuda-index)])
  (->* () (exact-nonnegative-integer?) boolean?)
  (= 1 (tr-cuda-bf16-supported/raw index)))

(define/contract-out (cuda-if-available) (-> device?) ;; noqa
  (if (cuda-available?) (cuda-device) (cpu-device)))

(define/checked-out (mps-available?) (-> boolean?) ;; noqa
  (= 1 (tr-mps-is-available/raw)))

(define/contract-out (cuda-device-count) (-> exact-nonnegative-integer?) ;; noqa
  (tr-cuda-device-count/raw))

(define/contract-out (cuda-memory-stats [dev (cuda-device)])
  (->* [] [device/c]
       (listof (cons/c (or/c 'allocated 'reserved 'peak-allocated)
                       exact-nonnegative-integer?)))
  (define-values (type index) (device->type+index dev))
  (unless (eq? type 'cuda)
    (error 'cuda-memory-stats "expected a CUDA device, given: ~e" dev))
  (define-values (rc allocated reserved peak)
    (tr-cuda-memory-stats/raw index))
  (check-ok rc 'cuda-memory-stats)
  (list (cons 'allocated allocated)
        (cons 'reserved reserved)
        (cons 'peak-allocated peak)))

(define/contract-out (cuda-memory-info [dev (cuda-device)])
  (->* [] [device/c]
       (listof (cons/c (or/c 'free 'total) exact-nonnegative-integer?)))
  (define-values (type index) (device->type+index dev))
  (unless (eq? type 'cuda)
    (error 'cuda-memory-info "expected a CUDA device, given: ~e" dev))
  (define-values (rc free total) (tr-cuda-mem-get-info/raw index))
  (check-ok rc 'cuda-memory-info)
  (list (cons 'free free)
        (cons 'total total)))

(define/contract-out (cuda-reset-peak-stats! [dev (cuda-device)])
  (->* [] [device/c] void?)
  (define-values (type index) (device->type+index dev))
  (unless (eq? type 'cuda)
    (error 'cuda-reset-peak-stats! "expected a CUDA device, given: ~e" dev))
  (check-ok (tr-cuda-reset-peak-stats/raw index) 'cuda-reset-peak-stats!)
  (void))

(define/contract-out (cuda-allocator-settings! settings) (-> string? void?)
  (check-ok (tr-cuda-set-allocator-settings/raw settings)
            'cuda-allocator-settings!)
  (void))

(define/contract-out (cuda-empty-cache!) (-> void?)
  (check-ok (tr-cuda-empty-cache/raw) 'cuda-empty-cache!)
  (void))

(define/contract-out (mps-memory-info)
  (-> (listof (cons/c (or/c 'allocated 'driver-allocated 'recommended-max)
                      exact-nonnegative-integer?)))
  (define-values (rc allocated driver recommended) (tr-mps-memory-info/raw))
  (check-ok rc 'mps-memory-info)
  (list (cons 'allocated allocated)
        (cons 'driver-allocated driver)
        (cons 'recommended-max recommended)))

(define/contract-out (mps-empty-cache!) (-> void?)
  (check-ok (tr-mps-empty-cache/raw) 'mps-empty-cache!)
  (lower-shadows!))

;; a handle-attributed estimate: views charge their full extents (shared
;; storage double-counts) and ATen-internal allocations are absent
(define/contract-out native-memory-use
  (-> (listof (cons/c device? exact-nonnegative-integer?)))
  raw:native-memory-use)

(define/contract-out native-memory-unaccounted ;; noqa
  (-> (listof (cons/c device? exact-nonnegative-integer?)))
  raw:native-memory-unaccounted)

;; the high-water mark for every device; #f defers to the device's capacity
(define/contract-out native-memory-limit ;; noqa
  (parameter/c (or/c #f exact-positive-integer?))
  raw:native-memory-limit)

(define/contract-out native-memory-fraction ;; noqa
  (parameter/c (or/c #f (and/c real? positive? (lambda (x) (<= x 1)))))
  raw:native-memory-fraction)

(define/contract-out native-collect-margin ;; noqa
  (parameter/c (or/c #f exact-positive-integer?))
  raw:native-collect-margin)

(define/contract-out native-collect-budget ;; noqa
  (parameter/c (and/c real? positive?))
  raw:native-collect-budget)

(define/contract-out native-collect-at-troughs ;; noqa
  (parameter/c boolean?)
  raw:native-collect-at-troughs)

(define/contract-out finalizer-failures ;; noqa
  (-> exact-nonnegative-integer?)
  raw:finalizer-failures)

(define/contract-out finalizer-diagnostics ;; noqa
  (-> (list/c (cons/c 'runs exact-nonnegative-integer?)
              (cons/c 'failures exact-nonnegative-integer?)
              (cons/c 'messages (listof string?))
              (cons/c 'ledger-entries exact-nonnegative-integer?)
              (cons/c 'pressure-collections exact-nonnegative-integer?)
              (cons/c 'pressure-reclaimed exact-nonnegative-integer?)
              (cons/c 'trough-collections exact-nonnegative-integer?)
              (cons/c 'trough-minors exact-nonnegative-integer?)
              (cons/c 'trough-floor exact-nonnegative-integer?)))
  raw:finalizer-diagnostics)

(define/contract-out (reclaim-native-memory!) (-> void?) ;; noqa
  (let loop ([prev (ledger-total)] [rounds 4])
    (define drained? (collect-and-drain!))
    (define now (ledger-total))
    ;; a busy executor can make zero ledger progress in one round without
    ;; being done, so no-progress only terminates after a drained round
    (when (and (> rounds 1)
               (or (< now prev) (not drained?)))
      (loop now (sub1 rounds))))
  (cuda-empty-cache!)
  (mps-empty-cache!)
  ;; what was graph-held is gone now, so its charge must not wait for a trough
  (refresh-shadows!))

(define (ledger-total)
  (for/sum ([entry (in-list (native-memory-use))])
    (cdr entry)))

(define/contract-out (set-default-device! dev) (-> device/c void?)
  (define-values (type index) (device->type+index dev))
  (check-ok (tr-set-default-device/raw type index) 'set-default-device!)
  (void))

(define/checked-out (default-device) (-> device?)
  (define-values (rc type index) (tr-get-default-device/raw))
  (check-ok rc 'default-device)
  (type+index->device type index))

(define/contract-out (call-with-default-device dev thunk)
  (-> device/c (-> any) any)
  (define saved (default-device))
  (dynamic-wind (lambda () (set-default-device! dev))
                thunk
                (lambda () (set-default-device! saved))))

(define-syntax-parse-rule (with-default-device dev:expr body:expr ...+)
  (call-with-default-device dev (lambda () body ...)))

(define/checked-out (to-device t dev) (-> tensor? device/c tensor?) ;; noqa
  (to t dev))

;; 'keep is the C side's "leave this axis" sentinel; the argument-order
;; check backs the uncontracted in-package entry
(define (parse-target who target dtype)
  (cond
    [(memq target dtype-symbols)
     (when dtype
       (raise-arguments-error who "a dtype target takes no second argument"
                              "target" target "dtype" dtype))
     (values 'keep 0 target)]
    [else
     (define-values (type index) (device->type+index target))
     (values type index (or dtype 'keep))]))

(define (already-there? t type index dtype)
  (and (or (eq? type 'keep)
           (equal? (type+index->device type index) (tensor-device t)))
       (or (eq? dtype 'keep) (eq? dtype (tensor-dtype t)))))

(define-values (prop:to* to-able?* to-ref)
  (make-struct-type-property
   'to
   (lambda (v _info)
     (unless (and (procedure? v) (procedure-arity-includes? v 3))
       (raise-argument-error 'prop:to "(procedure-arity-includes/c 3)" v))
     v)))

(define/contract-out prop:to struct-type-property? prop:to*) ;; noqa

(define/contract-out (to x target [dtype #f]) ;; noqa
  (->i ([x (or/c tensor? to-able?)] [target (or/c device/c dtype/c)])
       ([dtype (target) (dtype-after/c target)])
       [result (or/c tensor? to-able?)])
  (define-values (type index dt) (parse-target 'to target dtype))
  (cond
    [(tensor? x)
     ;; x.to(...) is x when nothing changes; a fresh wrapper over the aliased
     ;; storage would charge the ledger twice
     (if (already-there? x type index dt)
         x
         (wrap-tensor (check-handle 'to (tr-tensor-to/raw x type index dt))))]
    [else
     ((to-ref x) x
                 (and (not (eq? type 'keep)) (type+index->device type index))
                 (and (not (eq? dt 'keep)) dt))]))

(define/contract-out (to-able? v) (-> any/c boolean?) ;; noqa
  (to-able?* v))

(define tensor-to!/retrying ((oom-retry/status) tr-tensor-to!/raw))

(define moves (box 0))

(define/contract-out (move-generation) (-> exact-nonnegative-integer?) ;; noqa
  (unbox moves))

(define (note-move!)
  (void (cas-add! moves 1)))

;; a no-op when nothing would change, as `to`, so a repeated layer move
;; touches neither the native side nor the ledger; otherwise the status is
;; judged first, while the native error is fresh, and the handle is
;; re-accounted whichever way that goes: the ledger entry describes the
;; handle as it now is
(define (to! t target [dtype #f])
  (define-values (type index dt) (parse-target 'to! target dtype))
  (unless (already-there? t type index dt)
    (parameterize-break #f
      (define rc (tensor-to!/retrying t type index dt))
      (race-point move-returned t)
      (dynamic-wind void
                    (lambda () (check-ok rc 'to!))
                    (lambda ()
                      (note-move!)
                      (when (zero? rc)
                        (call-with-ledger
                         (lambda () (forget-gradient-adoptions! (list t)))))
                      (reaccount! (tensor-handle t))))))
  t)

(define/checked-out (tensor-device t) (-> tensor? device?)
  (define-values (rc type index) (tr-tensor-device/raw t))
  (check-ok rc 'tensor-device)
  (type+index->device type index))

(define/contract-out (tensor-numel t) (-> tensor? exact-nonnegative-integer?)
  (define-values (rc n) (tr-tensor-numel/raw t))
  (check-ok rc 'tensor-numel)
  n)

(define/checked-out (tensor-shape t)
  (-> tensor? (listof exact-nonnegative-integer?))
  (tensor-impl-shape t))

(define/contract-out shape ;; noqa
  (-> tensor? (listof exact-nonnegative-integer?))
  tensor-shape)
(define/contract-out dtype (-> tensor? dtype/c) tensor-dtype) ;; noqa
(define/contract-out numel (-> tensor? exact-nonnegative-integer?) tensor-numel) ;; noqa

(define/contract-out (device target [index 0])
  (->i ([target (or/c tensor? 'cpu 'cuda 'mps)])
       ([index (target)
               (match target
                 ['cuda exact-nonnegative-integer?]
                 [(or 'cpu 'mps) zero-index/c]
                 [_ none/c])])
       [result device?])
  (match target
    [(? tensor?) (tensor-device target)]
    [kind (make-device kind index)]))

(define/contract-out (tensor->vector t)
  (-> tensor? (or/c f32vector? f64vector? s64vector? bytes?))
  (define n (tensor-numel t))
  (define dt (known-dtype t))
  (cond
    [(eq? dt 'uint8)
     (define out (make-bytes n))
     (define-values (rc _n) (tr-tensor-copy-data-u8/raw t n out))
     (check-ok rc 'tensor->vector)
     out]
    [(eq? dt 'float64)
     (define out (make-f64vector n))
     (define-values (rc _n) (tr-tensor-copy-data-f64/raw t n out))
     (check-ok rc 'tensor->vector)
     out]
    [(integer-dtype? dt)
     (define out (make-s64vector n))
     (define-values (rc _n) (tr-tensor-copy-data-i64/raw t n out))
     (check-ok rc 'tensor->vector)
     out]
    [else
     (define out (make-f32vector n))
     (define-values (rc _n) (tr-tensor-copy-data/raw t n out))
     (check-ok rc 'tensor->vector)
     out]))

(define/contract-out (tensor->bytes t) (-> tensor? bytes?) ;; noqa
  (define-values (probe nbytes) (tr-tensor-copy-bytes/raw t 0 #f))
  (unless (= probe 2)
    (check-ok probe 'tensor->bytes))
  (define out (make-bytes nbytes))
  (define-values (rc _n) (tr-tensor-copy-bytes/raw t nbytes out))
  (check-ok rc 'tensor->bytes)
  out)

(define/checked-out (tensor->list t) (-> tensor? (listof element/c)) ;; noqa
  (cond
    [(eq? (known-dtype t) 'bool)
     (for/list ([b (in-bytes (tensor->bytes t))]) (not (zero? b)))]
    [else
     (match (tensor->vector t)
       [(? bytes? v) (bytes->list v)]
       [(? s64vector? v) (s64vector->list v)]
       [(? f64vector? v) (f64vector->list v)]
       [v (f32vector->list v)])]))

(define/contract-out (tensor->string t) (-> tensor? string?) ;; noqa
  (handle->string (tensor-handle t)))

(define/contract-out (tensor->repr t) (-> tensor? string?) ;; noqa
  (handle->repr (tensor-handle t) (tensor-shape t)))
