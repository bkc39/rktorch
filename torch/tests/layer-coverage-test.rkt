#lang racket/base

(module+ test
  (require (only-in racket/contract/base contract-name value-contract)
           (only-in racket/file file->list)
           (only-in racket/list remove-duplicates)
           (only-in racket/match match match-define)
           (only-in racket/path path-has-extension?)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-suffix?)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "private/layer-definitions.rkt" defined-names definitions-by-module)
           (only-in "private/layer-keys.rkt" build exported-procedures with-descendants)
           (only-in "private/record-layer-keys.rkt" cases constructors))

  (define-runtime-path exclusions-path "layer-exclusions.rktd")
  (define-runtime-path vision-dir "../vision")
  (define-runtime-path chapters-dir "../scribblings/examples")

  (define exclusions
    (for/hasheq ([entry (in-list (file->list exclusions-path))])
      (match-define (cons module fields) entry)
      (values module (make-immutable-hasheq fields))))

  (define (excluded module field)
    (~> exclusions (hash-ref module (hasheq)) (hash-ref field '())))

  (define (modules-in dir collection)
    (for/list ([file (in-list (directory-list dir))] #:when (path-has-extension? file #".rkt"))
      (~>> (path-replace-extension file #"") (format "~a/~a" collection) string->symbol)))

  (define library-modules (list* 'torch/nn 'torch/train (modules-in vision-dir "torch/vision")))
  (define chapter-modules (modules-in chapters-dir "torch/scribblings/examples"))

  (define (ends-as-predicate? name)
    (string-suffix? (symbol->string name) "?"))

  (define (promised-predicate v)
    (match (contract-name (value-contract v))
      [(or `(->i ,_ ... (,_ ,(? symbol? name)))
           `(,(or '-> '->*) ,_ ... ,(? symbol? name)))
       #:when (ends-as-predicate? name)
       name]
      [_ #f]))

  (define (constructor-name? name)
    (and (~> name symbol->string (string-ref 0) char-upper-case?)
         (not (ends-as-predicate? name))))

  (define (own-predicate name)
    (~>> name (format "~a?") string->symbol))

  (define (layer-exports module)
    (define exports (exported-procedures module))
    (for*/hasheq ([(name v) (in-hash exports)]
                  [predicate (in-value (promised-predicate v))]
                  #:when (if (value-contract v)
                             (or (eq? predicate 'layer?) (hash-has-key? exports predicate))
                             (or (constructor-name? name)
                                 (hash-has-key? exports (own-predicate name)))))
      (values name predicate)))

  (define (sorted names) (sort names symbol<?))

  (define (constructors-of module)
    (for/list ([constructor (in-list constructors)] #:when (eq? module (car constructor)))
      (cadr constructor)))

  (define (check-every-layer-has-a-case module exported)
    (define constructing-no-layer (excluded module 'constructing-no-layer))
    (test-case (format "L1: the layer constructors ~a exports are the ones with cases" module)
      (check-equal? (sorted (remq* constructing-no-layer exported))
                    (sorted (constructors-of module)))
      (check-equal? (remq* exported constructing-no-layer) '() "listed and not exported")))

  (for ([module (in-list library-modules)])
    (define exports (layer-exports module))
    (define predicates (excluded module 'predicates-of-no-layer))
    (check-every-layer-has-a-case
     module
     (for/list ([(name predicate) (in-hash exports)] #:unless (memq predicate predicates)) name))
    (test-case (format "L1: ~a promises every predicate listed as no layer's" module)
      (check-equal? (remq* (hash-values exports) predicates) '())))

  (for ([module (in-list chapter-modules)])
    (check-every-layer-has-a-case module (hash-keys (exported-procedures module))))

  (define definitions (definitions-by-module))

  (define scanned-modules
    (~> definitions hash-keys (append (hash-keys exclusions)) remove-duplicates))

  (for ([module (in-list scanned-modules)])
    (define names (hash-ref definitions module '()))
    (define reached (map car (excluded module 'reached-in-a-case)))
    (test-case (format "L1: every layer, trainer and callback ~a defines is in a case" module)
      (check-equal? (sorted (remq* (constructors-of module) names)) (sorted reached))))

  (define (layer-at layer path)
    (~> layer with-descendants (assoc path _) cdr))

  (for* ([module (in-list (sorted (hash-keys exclusions)))]
         [entry (in-list (excluded module 'reached-in-a-case))])
    (match-define (list name call path) entry)
    (test-case (format "L1: ~a's ~a is at ~s in ~s" module name path call)
      (check-not-false (member (list module call) cases))
      (check-equal? (~> (build module call) (layer-at path) struct->vector (vector-ref 0))
                    (~>> name (format "struct:~a") string->symbol))))

  (test-case "every module with exclusions is a covered one"
    (check-equal? (remq* (append library-modules chapter-modules) (hash-keys exclusions)) '()))

  (test-case "a definition is found under either header, wherever it is nested"
    (check-equal? (defined-names '(module m racket/base
                                    (require (only-in torch/nn define-layer))
                                    (define-layer Fields (a b) #:forward (x) x)
                                    (define-layer (Header a #:b [b 1]) (define-forward (x) x))
                                    (chunk <r> (define-trainer Empty ())
                                           (module+ inner (define-callback (called) (void))))))
                  '(Fields Header Empty called))))
