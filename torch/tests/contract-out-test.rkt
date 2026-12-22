#lang racket/base

(module lib racket/base
  (require (only-in racket/contract/base -> ->i not/c)
           (only-in "../private/contract.rkt" define/contract-out))
  (provide call-across-no-boundary)

  (define/contract-out (safe-div a b)
    (-> number? (not/c zero?) number?)
    (/ a b))

  (define/contract-out (split-heads n-embd n-head)
    (->i ([n-embd exact-positive-integer?]
          [n-head exact-positive-integer?])
         #:pre (n-embd n-head) (zero? (remainder n-embd n-head))
         [result exact-positive-integer?]
         #:post (result) (positive? result))
    (quotient n-embd n-head))

  (define/contract-out answer exact-integer? 42)

  ;; nat? must stay below nat-add1 -- the forward reference is the thing
  ;; under test, and hoisting it would silently retire this case
  (define/contract-out (nat-add1 n) (-> nat? nat?) (add1 n))
  (define (nat? v) (and (exact-integer? v) (>= v 0)))

  (define (call-across-no-boundary) (split-heads 32 5))

  (module+ one-form
    (define/contract-out (halve n) (-> even? number?) (quotient n 2))))

(module+ test
  (require (only-in racket/list append*)
           rackunit
           (only-in syntax/location quote-module-path)
           (only-in syntax/macro-testing convert-compile-time-error)
           (submod ".." lib)
           (submod ".." lib one-form)
           (only-in "../private/contract.rkt" define/contract-out))

  (check-equal? (safe-div 6 3) 2)
  (check-equal? (split-heads 32 4) 8)
  (check-equal? answer 42)
  (check-equal? (nat-add1 1) 2)
  (check-equal? (halve 6) 3 "a submodule whose only form is the definition")
  (check-exn #rx"^halve: contract violation" (lambda () (halve 3)))

  (check-exn #rx"^safe-div: contract violation"
             (lambda () (safe-div 1 0)))

  (define ((message-matching pattern) e)
    (and (exn:fail? e)
         (regexp-match? pattern
                        (regexp-replace* #rx"[ \n]+" (exn-message e) " "))))
  (define blames-the-caller
    (message-matching
     #rx"blaming: [(][^)]*contract-out-test\\.rkt test[)]"))
  (define contract-comes-from-lib
    (message-matching
     #rx"contract from: [(][^)]*contract-out-test\\.rkt lib[)]"))
  (check-exn blames-the-caller (lambda () (safe-div 1 0)))
  (check-exn contract-comes-from-lib (lambda () (safe-div 1 0)))

  (check-exn #rx"#:pre condition violation"
             (lambda () (split-heads 32 5)))
  (check-exn #rx"n-head: 5"
             (lambda () (split-heads 32 5)))

  (check-equal? (call-across-no-boundary) 6)

  ;; contract-out exports its names as syntax bindings, so both lists count
  (let-values ([(vars stxs)
                (module->exports (quote-module-path ".." lib))])
    (check-equal? (sort (map (lambda (e) (symbol->string (car e)))
                             (append* (map cdr (append vars stxs))))
                        string<?)
                  '("answer" "call-across-no-boundary" "nat-add1" "safe-div"
                    "split-heads")))

  (check-exn #rx"only allowed at module level"
             (lambda ()
               (convert-compile-time-error
                (let ()
                  (define/contract-out (nope x) (-> number? number?) x)
                  (nope 1))))))

(module checked-lib racket/base
  (require (only-in racket/contract/base -> not/c)
           (only-in "../private/contract.rkt" define/checked-out))
  (provide sibling-call)

  (define/checked-out (safe-div a b)
    (-> number? (not/c zero?) number?)
    (/ a b))

  (define/checked-out twice (-> number? number?) (lambda (x) (* 2 x)))

  (define (sibling-call) (safe-div 1 0)))

(module+ test
  (require (prefix-in plain: (submod ".." checked-lib))
           (prefix-in checked: (submod ".." checked-lib checked))
           (prefix-in unchecked: (submod ".." lib unchecked))
           (prefix-in checked-unchecked: (submod ".." checked-lib unchecked)))

  (check-equal? (checked:safe-div 6 3) 2)
  (check-equal? (plain:safe-div 6 3) 2)

  (check-exn #rx"safe-div: contract violation"
             (lambda () (checked:safe-div 1 0)))
  (check-exn (message-matching
              #rx"blaming: [(][^)]*contract-out-test\\.rkt test[)]")
             (lambda () (checked:safe-div 1 0)))

  (check-exn #rx"^/: division by zero"
             (lambda () (plain:safe-div 1 0)))
  (check-exn #rx"^/: division by zero" plain:sibling-call)

  (check-equal? (checked:twice 21) 42)
  (check-equal? (plain:twice 21) 42)
  (check-exn #rx"^twice: contract violation"
             (lambda () (checked:twice "a")))
  (check-exn #rx"^[*]: contract violation"
             (lambda () (plain:twice "a")))

  (check-equal? (unchecked:safe-div 6 3) 2)
  (check-exn #rx"^/: division by zero" (lambda () (unchecked:safe-div 1 0)))
  (check-exn exn:fail:contract:divide-by-zero?
             (lambda () (unchecked:split-heads 32 0)))
  (check-equal? unchecked:answer 42)
  (check-exn #rx"^/: division by zero"
             (lambda () (checked-unchecked:safe-div 1 0)))
  (check-exn #rx"^[*]: contract violation"
             (lambda () (checked-unchecked:twice "a"))))

(module+ test
  (require (only-in racket/file file->string)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/sequence sequence->list))

  (define-runtime-path foreign-dir "../foreign")
  (define-runtime-path nn-dir "../nn")

  (for ([f (in-list (append (sequence->list (in-directory foreign-dir))
                            (sequence->list (in-directory nn-dir))))]
        #:when (regexp-match? #rx"[.]rkt$" (path->string f)))
    (check-false (regexp-match? #rx"submod[^)]*checked" (file->string f))
                 (format "~a requires a checked submodule" f))))

(module+ test
  (require (only-in racket/contract/base has-contract?)
           (only-in racket/match match match-define)
           (only-in racket/path find-relative-path path-only)
           (only-in racket/set list->set))

  (define torch-dir (simplify-path (build-path foreign-dir 'up)))

  (define (only-in-imports file spec)
    (match spec
      [`(only-in ,(? string? (and from (not (regexp #rx"^[.][.]/")))) ,names ...)
       (for/list ([name (in-list names)])
         (list (simplify-path (build-path (path-only file) from))
               (match name [`[,original ,_] original] [_ name])))]
      [_ '()]))

  (define (sibling-imports file)
    (match-define `(module ,_ ,_ (#%module-begin ,forms ...))
      (parameterize ([read-accept-reader #t] [read-accept-lang #t])
        (call-with-input-file file read)))
    (for*/list ([form (in-list forms)]
                [spec (in-list (match form [`(require ,specs ...) specs] [_ '()]))]
                [import (in-list (only-in-imports file spec))])
      import))

  (define (contracted? from name)
    (with-handlers ([exn:fail:syntax? (lambda (_) #f)])
      (has-contract? (dynamic-require from name))))

  (define known-crossings
    (for*/list ([entry (in-list '(("foreign/operators.rkt" ge gt le lt)
                                  ("nn/attention.rkt" Linear)
                                  ("nn/batch-norm.rkt" Buffer)
                                  ("nn/copy.rkt" Buffer)
                                  ("nn/ema.rkt" parameters)
                                  ("nn/transformer.rkt"
                                   Dropout LayerList LayerNorm Linear MultiheadAttention)))]
                [name (in-list (cdr entry))])
      (list (car entry) name)))

  (define crossings
    (for*/list ([dir (in-list (list foreign-dir nn-dir))]
                [f (in-directory (simplify-path dir))]
                #:when (regexp-match? #rx"[.]rkt$" (path->string f))
                [import (in-list (sibling-imports f))]
                #:do [(match-define (list from name) import)]
                #:when (contracted? from name))
      (list (path->string (find-relative-path torch-dir f)) name)))

  (check-equal? (list->set crossings) (list->set known-crossings)
                "sibling imports crossing a contract: use define/checked-out, or drop a fixed one"))

(module+ test
  (require (only-in racket/list append* filter-map)
           (only-in racket/match match-lambda))

  (define (defined-name form)
    (match form
      [`(define ,(? symbol? name) . ,_) name]
      [`(define (,(? symbol? name) . ,_) . ,_) name]
      [`(define ((,(? symbol? name) . ,_) . ,_) . ,_) name]
      [_ #f]))

  (define (contract-out-names form)
    (for*/list ([spec (in-list (match form [`(provide . ,specs) specs] [_ '()]))]
                [clause (in-list (match spec [`(contract-out . ,clauses) clauses] [_ '()]))]
                [name (in-value (match clause [`(,(? symbol? name) . ,_) name] [_ #f]))]
                #:when name)
      name))

  (define (split-contracts forms where outer)
    (define defined (append (filter-map defined-name forms) outer))
    (append
     (for*/list ([form (in-list forms)]
                 [name (in-list (contract-out-names form))]
                 #:when (memq name defined))
       (list where name))
     (append*
      (map (match-lambda
             [`(module+ ,name . ,sub)
              (split-contracts sub (format "~a ~a" where name) defined)]
             [`(,(or 'module 'module*) ,name ,_ . ,sub)
              (split-contracts sub (format "~a ~a" where name) '())]
             [_ '()])
           forms))))

  (define split
    (for*/list ([f (in-directory torch-dir)]
                #:when (regexp-match? #rx"[.]rkt$" (path->string f))
                #:do [(match-define `(module ,_ ,_ (#%module-begin ,forms ...))
                        (parameterize ([read-accept-reader #t] [read-accept-lang #t])
                          (call-with-input-file f read)))]
                [hit (in-list (split-contracts
                               forms (path->string (find-relative-path torch-dir f)) '()))])
      hit))

  (check-equal? split '(("foreign/ops.rkt unsafe" to!))
                "a contract-out in a separate provide: use define/contract-out at the definition"))

(module+ test
  (require (only-in racket/contract/base ->* any any/c contract)
           (only-in "../private/contract.rkt" defaulting/c))

  (define (f x) x)

  (test-case "defaulting/c supplies its keyword when the caller does not"
    (define g (contract (defaulting/c (->* (any/c) (#:features any/c) any) '#:features f)
                        (lambda (x #:features [features #f]) (list x features))
                        'pos 'neg))
    (check-equal? (g 1) (list 1 f))
    (check-equal? (g 1 #:features 2) '(1 2)))

  (test-case "defaulting/c raises when its contract does not take the keyword"
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? #rx"^defaulting/c: .*keyword: '#:features" (exn-message e))
                      (regexp-match? #rx"contract: '\\(-> any/c any\\)" (exn-message e))))
               (lambda () (contract (defaulting/c (->* (any/c) () any) '#:features f) f 'pos 'neg)))))
