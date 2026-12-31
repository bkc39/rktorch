#lang racket/base

(module layers racket/base
  (require (only-in racket/contract/base -> ->* ->i any/c listof)
           (only-in "../nn/layer.rkt" define-layer)
           (only-in "../nn/private/body-forms.rkt" define-field define-forward)
           (only-in "../private/contract.rkt" defaulting/c))

  (define-layer (MaxPool7d kernel-size)
    #:contract (-> exact-positive-integer? max-pool7d?)
    (define-forward (x) (list kernel-size x)))

  (define-layer (RMSNorm n)
    #:contract (-> exact-positive-integer? norm?)
    #:predicate norm?
    (define-forward (x) (list n x)))

  (define-layer (GPT2Block n-embd n-head)
    #:contract (->i ([n-embd exact-positive-integer?]
                     [n-head exact-positive-integer?])
                    #:pre/name (n-embd n-head) "n-head must divide n-embd"
                    (zero? (remainder n-embd n-head))
                    [_ gpt2-block?])
    (define-forward (x) (list n-embd n-head x)))

  (define-layer (Chained)
    #:contract (-> chained?)
    (define-forward ([x : exact-integer?] #:after [after #f] . rest)
      (list x after rest)))

  (define-layer (Selfie #:tag [tag 'none])
    #:contract (->* () (#:tag symbol?) selfie?)
    (define-forward ([other : Selfie?])
      (eq? tag other)))

  (define-layer (Defaulted width #:scale [scale 1])
    #:contract (defaulting/c (->* (exact-positive-integer?) (#:scale real?) defaulted?)
                             '#:scale 7)
    (define-field size (* width scale))
    (define-forward () (list size scale)))

  (define-layer (Plain v) (define-forward (x) (list v x)))
  (provide Plain Plain?)) ;; noqa

(module+ test
  (require rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (submod ".." layers)
           (only-in "../nn.rkt" define-forward define-layer layer?)
           (only-in "private/blame.rkt" blames-caller?))

  (define blames-this-test (blames-caller? "single-site-contract-test.rkt test"))

  (test-case "L4: a wrong argument names the constructor and blames the caller"
    (for ([(build name) (in-parallel (list (lambda () (MaxPool7d 0))
                                           (lambda () (RMSNorm 'wide))
                                           (lambda () (GPT2Block 8 3)))
                                     '("MaxPool7d" "RMSNorm" "GPT2Block"))])
      (check-exn (regexp (format "^~a: contract violation" name)) build)
      (check-exn blames-this-test build))
    (check-exn #rx"n-head must divide n-embd" (lambda () (GPT2Block 8 3))))

  (test-case "L4: the predicate is exported in lower case, or under #:predicate's name"
    (check-true (max-pool7d? (MaxPool7d 2)))
    (check-true (norm? (RMSNorm 2)))
    (check-true (gpt2-block? (GPT2Block 8 2)))
    (check-false (max-pool7d? (RMSNorm 2)))
    (check-true (Plain? (Plain 1)))
    (check-true (layer? (Plain 1)))
    (check-equal? (map object-name (list max-pool7d? norm? MaxPool7d (MaxPool7d 2)))
                  '(max-pool7d? norm? MaxPool7d MaxPool7d)))

  (test-case "L4: an input's contract names the layer and may use its predicate"
    (check-exn #rx"^Selfie: contract violation" (lambda () ((Selfie) 1)))
    (check-exn #rx"^Selfie: contract violation" (lambda () ((Selfie) (Plain 1))))
    (check-false ((Selfie) (Selfie #:tag 'other))))

  (test-case "L4: defaulting/c reads the constructor's keywords"
    (check-equal? ((Defaulted 2)) '(14 7))
    (check-equal? ((Defaulted 2 #:scale 3)) '(6 3))
    (check-exn blames-this-test (lambda () (Defaulted 2 #:scale 'big))))

  (define-syntax-parse-rule (check-signature args)
    (let ()
      (define-layer (Built . args) (define-forward () #f))
      (define plain (let () (define (Built . args) #f) Built))
      (define-values (required accepted) (procedure-keywords plain))
      (define-values (layer-required layer-accepted) (procedure-keywords Built))
      (check-equal? (list layer-required layer-accepted) (list required accepted))
      (check-equal? (procedure-arity Built) (procedure-arity plain))
      (check-equal? (object-name Built) 'Built)))

  (test-case "L4: a constructor's arity and keywords are define's"
    (check-signature ())
    (check-signature (a))
    (check-signature (a [b a] . more))
    (check-signature (#:k k a))
    (check-signature (a [b 1] #:k k #:opt [renamed (list a b k)]))
    (check-signature (#:rest rest . more))
    (check-signature more))

  (test-case "defaults see the arguments before them, and a rest argument is a variable"
    (define-layer (Built a [b (* 2 a)] #:c [renamed (+ a b)] . more)
      (define-forward () (list a b renamed more)))
    (check-equal? ((Built 1)) '(1 2 3 ()))
    (check-equal? ((Built 1 5 6 7 #:c 0)) '(1 5 0 (6 7)))))
