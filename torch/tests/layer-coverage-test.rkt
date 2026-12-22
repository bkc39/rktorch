#lang racket/base

(module+ test
  (require (only-in racket/contract/base contract-name value-contract)
           (only-in racket/file file->list)
           (only-in racket/list append-map filter-map partition remove-duplicates)
           (only-in racket/match == match match-define match-lambda)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-suffix?)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "private/layer-definitions.rkt"
                    defined-names definitions-by-module modules-in)
           (only-in "private/layer-keys.rkt"
                    build exported-procedures recorded-cases with-descendants)
           (only-in "private/pre-117-models.rkt" callback-states callbacks-path trainer-path)
           (only-in "private/record-layer-keys.rkt" cases constructors))

  (define-runtime-path coverage-path "layer-coverage.rktd")

  (define coverage
    (for/hasheq ([entry (in-list (file->list coverage-path))])
      (match-define (cons module fields) entry)
      (values module (make-immutable-hasheq fields))))

  (define (listed module field)
    (~> coverage (hash-ref module (hasheq)) (hash-ref field '())))

  (define library-modules (list* 'torch/nn 'torch/train (modules-in "vision")))
  (define chapter-modules (modules-in "scribblings/examples"))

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

  (define (layer-exports module)
    (define exports (exported-procedures module))
    (for*/hasheq ([(name v) (in-hash exports)]
                  [predicate (in-value (promised-predicate v))]
                  #:when (if (value-contract v)
                             (or (eq? predicate 'layer?) (hash-has-key? exports predicate))
                             (or (constructor-name? name)
                                 (hash-has-key? exports
                                                (~>> name (format "~a?") string->symbol)))))
      (values name predicate)))

  (define (sorted names) (sort names symbol<?))

  (define (constructors-of module)
    (filter-map (match-lambda
                  [(list (== module) name) name]
                  [_ #f])
                constructors))

  (define (check-every-layer-has-a-case module exported)
    (define constructing-no-layer (listed module 'constructing-no-layer))
    (test-case (format "L1: the layer constructors ~a exports are the ones with cases" module)
      (check-equal? (sorted (remq* constructing-no-layer exported))
                    (sorted (constructors-of module)))
      (check-equal? (remq* exported constructing-no-layer) '() "listed and not exported")))

  (for ([module (in-list library-modules)])
    (define exports (layer-exports module))
    (define predicates (listed module 'predicates-of-no-layer))
    (check-every-layer-has-a-case
     module
     (for/list ([(name predicate) (in-hash exports)] #:unless (memq predicate predicates)) name))
    (test-case (format "L1: ~a promises every predicate listed as no layer's" module)
      (check-equal? (remq* (hash-values exports) predicates) '())))

  (for ([module (in-list chapter-modules)])
    (check-every-layer-has-a-case module (hash-keys (exported-procedures module))))

  (define definitions (definitions-by-module))

  (define scanned-modules
    (remove-duplicates (append (hash-keys definitions) (hash-keys coverage))))

  (for ([module (in-list scanned-modules)])
    (define names (hash-ref definitions module '()))
    (define reached (map car (listed module 'reached-in-a-case)))
    (test-case (format "L1: every layer, trainer and callback ~a defines is in a case" module)
      (check-equal? (sorted (remq* (constructors-of module) names))
                    (sorted (append (listed module 'defining-no-layer) reached)))))

  (for* ([module (in-list (sorted (hash-keys coverage)))]
         [entry (in-list (listed module 'reached-in-a-case))])
    (match-define (list name call path) entry)
    (test-case (format "L1: ~a's ~a is at ~s in ~s" module name path call)
      (check-equal? (remove* cases (list (list module call))) '() "in a case")
      (match-define (cons _ (app struct->vector (vector tag _ ...)))
        (~> (build module call) with-descendants (assoc path _)))
      (check-equal? tag (~>> name (format "struct:~a") string->symbol))))

  (test-case "every module layer-coverage.rktd names is a covered one"
    (check-equal? (remq* (append library-modules chapter-modules) (hash-keys coverage)) '()))

  (test-case "a definition is found under either header, in a macro template too"
    (check-equal? (defined-names '(module m racket/base
                                    (require (only-in torch/nn define-layer))
                                    (define-layer Fields (a b) #:forward (x) x)
                                    (define-layer (Header a #:b [b 1]) (define-forward (x) x))
                                    (define-layer* Starred (c) #:forward (x) x)
                                    (define-syntax (m stx) #`(define-layer* template fields . body))
                                    (define-syntax-rule (n . body) (define-layer dotted () . body))
                                    (chunk <r> (define-trainer Empty ())
                                           (module+ inner (define-callback (called) (void))))))
                  '(Fields Header Starred template dotted Empty called)))

  (define constructors-and-keys
    (append-map (match-lambda
                  [(cons (list (not 'torch/train) _) _) '()]
                  [(list (list _ (cons constructor _)) _ ... (list 'callbacks (cons keys _) ...) _ ...)
                   (for/list ([key (in-list keys)])
                     (list constructor key))])
                (recorded-cases)))

  (test-case "L3: every callback that saves state has its state in a pre-#117 file"
    (check-pred pair? constructors-and-keys)
    (define keys-in-files
      (append-map (lambda (path) (~> path callback-states hash-keys))
                  (list trainer-path callbacks-path)))
    (define-values (held missing)
      (partition (match-lambda [(list _ key) (member key keys-in-files)]) constructors-and-keys))
    (check-equal? (remq* (map car held) (map car missing)) '())))
