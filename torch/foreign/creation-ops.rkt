#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre id))
         (only-in ffi/vector list->s64vector)
         (only-in racket/contract/base
                  ->* ->i flat-contract? flat-named-contract or/c unsupplied-arg?)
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
         (only-in "error.rkt" check-ok)
         (only-in "fill-rule.rkt" fill-verdict stored-number)
         (only-in "from-data.rkt" fillable? infer-dtype wrap)
         (only-in "generator.rkt" generator-on? generator?)
         (only-in "ops.rkt"
                  any-float-dtype/c
                  dtype-symbols
                  dtype/c
                  placement
                  size/c
                  tensor-device
                  tensor-dtype
                  tensor-shape)
         (only-in "raw/creation.rkt"
                  tr-arange-on/raw
                  tr-empty-on/raw
                  tr-eye-on/raw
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
         (only-in "shape-contracts.rkt" listed randint-verdict shape-rest/c sizes/c)
         (only-in "structs.rkt" tensor?)
         (only-in "tensor-ops.rkt" add mul))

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

(define (chosen-dtype dtype numbers)
  (or (supplied-or dtype) (infer-dtype numbers)))

(define-shaped define/checked-out zeros tr-zeros-on/raw)
(define-shaped define/contract-out ones tr-ones-on/raw)
(define-shaped define/contract-out empty-tensor tr-empty-on/raw)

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
