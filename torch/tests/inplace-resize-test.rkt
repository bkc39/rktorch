#lang racket/base

(module+ test
  (require (only-in racket/list remove-duplicates)
           (only-in racket/match match match-define match-lambda)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt" detach shape tensor? with-no-grad)
           (only-in "private/parity-derive.rkt" candidates)
           (only-in "private/parity-manifest.rkt"
                    argument-kind entry-arguments entry-aten entry-inplace? entry-name)
           (only-in "private/parity-tables.rkt" bound-ops read-tables tables-recipes)
           (only-in "private/parity-values.rkt" spec->value spec-shape))

  (define-runtime-path generated-rkt "../generated.rkt")

  (define (updates-a-list? e)
    (memq 'mutable-tensor-list (map argument-kind (entry-arguments e))))

  (define ops
    (for/list ([e (in-list (bound-ops))]
               #:when (entry-inplace? e)
               #:unless (updates-a-list? e))
      e))

  (define recipes (tables-recipes (read-tables)))

  (define (inputs-of e)
    (define recipe (hash-ref recipes (entry-name e) #f))
    (if recipe (cons recipe (candidates e)) (candidates e)))

  (define smaller
    (match-lambda
      ['() '(() (1))]
      [(cons n dims)
       (remove-duplicates (list '() (map (lambda (_) 1) (cons n dims)) dims (cons 1 dims)))]))

  (define (resized spec dims)
    (match spec
      [`(cycle ,dtype ,period ,_ ...) `(cycle ,dtype ,period ,@dims)]
      [`(,(and form (or 'randn 'rand 'ones)) ,_ ...) `(,form ,@dims)]
      [`(,dtype ,_) `(cycle ,dtype (1) ,@dims)]))

  (define index-of-any
    (match-lambda
      [`(cycle int64 (0 1) ,dims ...) `(cycle int64 (0) ,@dims)]
      [(? list? specs) (map index-of-any specs)]
      [spec spec]))

  (define (shrunk specs)
    (match-define (cons receiver others) specs)
    (for/list ([dims (in-list (smaller (spec-shape receiver)))])
      (cons (resized receiver dims) (map index-of-any others))))

  (define (run op specs)
    (define args (map spec->value specs))
    (define ran?
      (with-handlers ([exn:fail? (lambda (_) #f)])
        (with-no-grad (apply op args))
        #t))
    (values ran?
            (for/and ([arg (in-list args)] #:when (tensor? arg))
              (equal? (shape arg) (shape (detach arg))))))

  (define enough 3)

  (define (accepted op inputs)
    (for/fold ([taken (hash)]) ([specs (in-list inputs)]
                                #:break (= enough (hash-count taken)))
      (define shapes (map spec-shape specs))
      (define-values (ran? _)
        (if (hash-has-key? taken shapes) (values #f #t) (run op specs)))
      (if ran? (hash-set taken shapes specs) taken)))

  (define (stale-inputs op inputs)
    (for*/list ([input (in-list inputs)]
                [specs (in-list (shrunk input))]
                #:unless (let-values ([(_ran? current?) (run op specs)])
                           current?))
      specs))

  (test-case "an in-place op given larger arguments leaves no shape out of date"
    (define surveyed
      (for/hash ([e (in-list ops)])
        (define op (dynamic-require generated-rkt (entry-name e)))
        (define inputs (hash-values (accepted op (inputs-of e))))
        (values (entry-aten e) (if (null? inputs) 'never-ran (stale-inputs op inputs)))))
    (check-equal? (for/hash ([(name found) (in-hash surveyed)] #:unless (null? found))
                    (values name found))
                  (hash))))
