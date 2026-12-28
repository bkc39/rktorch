#lang racket/base

(require (only-in racket/list append* flatten list-set range)
         (only-in racket/match match match* match-define)
         (only-in "../../foreign/addresses.rkt" tensor-storage-ptr)
         (prefix-in g: (only-in "../../generated.rkt" resolve-conj resolve-neg))
         (only-in "../../main.rkt"
                  manual-seed! numel tensor->bytes tensor->list tensor-dtype tensor-shape tensor?)
         (only-in "parity-manifest.rkt" entry-returns)
         (only-in "parity-oracle.rkt" run)
         (only-in "parity-values.rkt" spec->value)
         (only-in "python-process.rkt" tol))

(provide disagreements
         nameable-dtypes
         stuck-at)

(define nameable-dtypes
  '(float32 float64 int64 int32 int16 int8 uint8 bool float16 bfloat16))

(define (chunks bytes size read)
  (for/list ([start (in-range 0 (bytes-length bytes) size)])
    (read bytes start (+ start size))))

(define ((integer signed?) bytes start end)
  (integer-bytes->integer bytes signed? #f start end))

(define (real bytes start end)
  (floating-point-bytes->real bytes #f start end))

(define (complex bytes start end)
  (define middle (quotient (+ start end) 2))
  (list (real bytes start middle) (real bytes middle end)))

(define (bytes-of t)
  (tensor->bytes (g:resolve-neg (g:resolve-conj t))))

(define (elements t dtype)
  (define (decoded size read) (chunks (bytes-of t) size read))
  (case dtype
    [(bool uint8) (decoded 1 (integer #f))]
    [(int8) (decoded 1 (integer #t))]
    [(int16) (decoded 2 (integer #t))]
    [(int32) (decoded 4 (integer #t))]
    [(int64) (decoded 8 (integer #t))]
    [(uint64) (decoded 8 (integer #f))]
    [(float32) (decoded 4 real)]
    [(float64) (decoded 8 real)]
    [(complex64) (decoded 8 complex)]
    [(complex128) (decoded 16 complex)]
    [(float16 bfloat16) (tensor->list t)]
    [else (error 'generated-parity "no reader for the elements of a ~a tensor" dtype)]))

(define (same-element? actual expected)
  (match* (actual expected)
    [((list actuals ...) (list expecteds ...)) (andmap same-element? actuals expecteds)]
    [(_ (? string? non-finite)) (eqv? actual (string->number non-finite))]
    [((? exact-integer?) _) (= actual expected)]
    [(_ _) (<= (abs (- actual expected)) tol)]))

(define (dtype-of t)
  (with-handlers ([exn:fail? (lambda (_) 'unnamed)])
    (tensor-dtype t)))

(define (expected-name dtype)
  (if (memq dtype nameable-dtypes) dtype 'unnamed))

(define (result-disagreements t expected)
  (match-define (hash-table ('dtype dtype-name) ('shape shape) ('values values)) expected)
  (define dtype (string->symbol dtype-name))
  (cond
    [(not (equal? (tensor-shape t) shape)) (list (format "shape ~a, not ~a" (tensor-shape t) shape))]
    [(not (eq? (dtype-of t) (expected-name dtype)))
     (list (format "dtype ~a, not ~a" (dtype-of t) dtype))]
    [else
     (define actuals (elements t dtype))
     (if (= (length actuals) (length values))
         (for/list ([actual (in-list actuals)]
                    [value (in-list values)]
                    [i (in-naturals)]
                    #:unless (same-element? actual value))
           (format "element ~a is ~a, not ~a" i actual value))
         (list (format "~a elements, not ~a" (length actuals) (length values))))]))

(define (returned-tensors e answered)
  (match* ((entry-returns e) answered)
    [(0 (list _)) '()]
    [('list (list ts)) ts]
    [(n (list ts ...)) #:when (= n (length ts)) ts]
    [(n ts) (error 'generated-parity "answers ~a values, not ~a" (length ts) n)]))

(define shown 3)

(define (abridged reasons)
  (define more (- (length reasons) shown))
  (if (positive? more)
      (append (for/list ([reason (in-list reasons)] [_ (in-range shown)]) reason)
              (list (format "and ~a more" more)))
      reasons))

(define (contents t)
  (define dtype (dtype-of t))
  (list (tensor-shape t)
        dtype
        (if (eq? 'unnamed dtype) (bytes->list (bytes-of t)) (elements t dtype))))

(define (same-value? a b)
  (or (eqv? a b) (= a b)))

(define (left-alone? before after)
  (match* (before after)
    [((list shape dtype old) (list shape dtype new)) (andmap same-value? old new)]
    [(_ _) #f]))

(define (write-disagreements t before expected)
  (define untouched? (left-alone? before (contents t)))
  (cond
    [(and expected untouched?) '("left alone, and PyTorch writes it")]
    [expected (result-disagreements t expected)]
    [untouched? '()]
    [else '("written, and PyTorch leaves it alone")]))

(define (storages-shared t tensors)
  (define storage (tensor-storage-ptr t))
  (for/list ([other (in-list tensors)]
             [i (in-naturals)]
             #:when (and (positive? (numel t)) (= storage (tensor-storage-ptr other))))
    i))

(define (storage-disagreements t tensors expected)
  (define shared (storages-shared t tensors))
  (if (equal? shared expected)
      '()
      (list (format "in the storage of tensor arguments ~a, not ~a" shared expected))))

(define ((labelled label) i reasons)
  (map (lambda (reason) (format "~a ~a: ~a" label i reason)) (abridged reasons)))

(define (seeded-values specs)
  (define drawn
    (for/list ([spec (in-list specs)] [position (in-naturals)])
      (manual-seed! position)
      (spec->value spec)))
  (manual-seed! (length specs))
  drawn)

(define (stuck-at op position spec)
  (define stuck (spec->value spec))
  (lambda arguments (apply op (list-set arguments position stuck))))

(define (disagreements e op expected)
  (match-define (run specs results writes shares _) expected)
  (with-handlers ([exn:fail? (lambda (raised) (list (exn-message raised)))])
    (define arguments (seeded-values specs))
    (define tensors (filter tensor? (flatten arguments)))
    (define before (map contents tensors))
    (define actual
      (returned-tensors e (call-with-values (lambda () (apply op arguments)) list)))
    (if (= (length actual) (length results))
        (append*
         (append
          (for/list ([t (in-list actual)]
                     [described (in-list results)]
                     [shared (in-list shares)]
                     [i (in-naturals)])
            (define label (labelled "result"))
            (append (label i (result-disagreements t described))
                    (label i (storage-disagreements t tensors shared))))
          (map (labelled "tensor argument")
               (range (length tensors))
               (map write-disagreements tensors before (append* writes)))))
        (list (format "~a results, not ~a" (length actual) (length results))))))
