#lang racket/base

(require (only-in racket/list add-between append*)
         (only-in racket/match match match* match-define)
         (only-in "../../main.rkt"
                  manual-seed! tensor->bytes tensor->list tensor-dtype tensor-shape)
         (only-in "parity-manifest.rkt"
                  argument-kind entry-arguments entry-returns)
         (only-in "parity-oracle.rkt" answer-results answer-specs)
         (only-in "parity-values.rkt" spec->value)
         (only-in "python-process.rkt" tol))

(provide disagreements
         nameable-dtypes)

(define nameable-dtypes '(float32 float64 int64 bool uint8 float16 bfloat16))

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

(define (elements t dtype)
  (define (decoded size read) (chunks (tensor->bytes t) size read))
  (case dtype
    [(bool uint8) (decoded 1 (integer #f))]
    [(int8) (decoded 1 (integer #t))]
    [(int16) (decoded 2 (integer #t))]
    [(int32) (decoded 4 (integer #t))]
    [(int64) (decoded 8 (integer #t))]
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

(define (mutated-tensors e arguments)
  (append*
   (for/list ([arg (in-list (entry-arguments e))]
              [v (in-list arguments)]
              #:when (memq (argument-kind arg) '(mutable-tensor mutable-tensor-list)))
     (if (list? v) v (list v)))))

(define (results e op specs)
  (manual-seed! 0)
  (define arguments (map spec->value specs))
  (define answered (call-with-values (lambda () (apply op arguments)) list))
  (define mutated (mutated-tensors e arguments))
  (match* ((entry-returns e) answered)
    [(0 (list _)) mutated]
    [('list (list ts)) ts]
    [(n (list ts ...)) #:when (= n (length ts)) (append ts mutated)]
    [(n ts) (error 'generated-parity "answers ~a values, not ~a" (length ts) n)]))

(define shown 3)

(define (abridged reasons)
  (define more (- (length reasons) shown))
  (if (positive? more)
      (append (for/list ([reason (in-list reasons)] [_ (in-range shown)]) reason)
              (list (format "and ~a more" more)))
      reasons))

;; why op's results on an accepted argument list are not PyTorch's, '() when they are
(define (disagreements e op accepted)
  (define expected (answer-results accepted))
  (with-handlers ([exn:fail? (lambda (raised) (list (exn-message raised)))])
    (define actual (results e op (answer-specs accepted)))
    (if (= (length actual) (length expected))
        (append*
         (for/list ([t (in-list actual)] [j (in-list expected)] [i (in-naturals)])
           (define reasons (abridged (result-disagreements t j)))
           (map (lambda (reason) (format "result ~a: ~a" i reason)) reasons)))
        (list (format "~a results, not ~a" (length actual) (length expected))))))
