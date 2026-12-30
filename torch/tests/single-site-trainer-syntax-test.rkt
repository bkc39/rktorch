#lang racket/base

(module+ test
  (require (for-syntax racket/base
                       (only-in syntax/parse/pre id keyword))
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in "../nn.rkt" Linear define-layer define-on-move)
           "../train.rkt"
           (only-in "private/syntax-errors.rkt" check-refused check-refused-form))

  (test-case "L11: a header has a constructor's shape"
    (check-refused (define-trainer define-callback)
                   "DEFINER: expected a constructor header, (name argument ...)"
                   "name" (define-hook (on-fit-start) (void)))
    (check-refused (define-trainer define-callback) "DEFINER: duplicate argument name"
                   (Twice a #:b [a 1])))

  (test-case "a header without parentheses names the shape expected"
    (define expected "DEFINER: expected a constructor header, (name argument ...)")
    (check-refused (define-layer) expected Bare (net [bias #f]) (define-forward (x) (net x)))
    (check-refused (define-layer) expected
                   Bare (net) #:init (width) (set! net (Linear width 1)) #:forward (x) (net x))
    (check-refused (define-trainer define-callback) expected
                   Bare (net) (define-hook (on-fit-start) (void)))
    (check-refused (define-trainer define-callback) expected Bare)
    (check-refused (define-trainer) expected
                   Bare (net) (define-init (width) (set! net (Linear width 1)))))

  (test-case "L11: a field is declared once"
    (check-refused (define-trainer define-callback) "DEFINER: n is declared twice"
                   (Twice) (define-field n 1) (define-field n 2))
    (check-refused (define-trainer define-callback) "DEFINER: n is declared twice"
                   (Twice) (define-field* [n 1] [m 2]) (define-field n 2)))

  (test-case "L11: a field may not be defined over an argument, and names a variable otherwise"
    (define over
      (string-append "define-field: norm is already a constructor argument; set! it and write"
                     " (define-field norm), or rename the argument"))
    (check-refused (define-trainer define-callback) over (Over norm) (define-field norm 1))
    (check-refused (define-trainer define-callback) over
                   (Over #:norm [norm #f]) (define-field norm (or norm 1)))
    (check-refused
     (define-trainer define-callback)
     "define-field: norm is not a constructor argument or a definition in the body"
     (Missing) (define-field norm)))

  (test-case "L11: define-field* takes [id expr] clauses, and at least one"
    (check-refused (define-trainer define-callback) "define-field*: expected [id expr]"
                   (Grouped norm) (define-field* norm))
    (check-refused (define-trainer define-callback)
                   "define-field*: expected at least one [id expr]"
                   (Grouped) (define-field*)))

  (define (cannot-set form)
    (format "~a: cannot set! the constructor variable count; declare it with define-field" form))

  (test-case "L11: a later body may not set! a constructor variable"
    (check-refused (define-trainer define-callback) (cannot-set 'define-hook)
                   (Counting count) (define-hook (on-fit-start) (set! count 1)))
    (check-refused (define-trainer define-callback) (cannot-set 'define-hook)
                   (Counting)
                   (define count 0)
                   (define (bump!) (set! count (add1 count)))
                   (define-hook (on-fit-start) (bump!)))
    (define-syntax-parse-rule (check-trainer-form argument:id (name:id . rest))
      (check-refused (define-trainer) (cannot-set 'name) (Counting argument) (name . rest)))
    (check-trainer-form count (define-forward (x) (set! count 1) x))
    (check-trainer-form count (define-optimizers (set! count 1) count))
    (check-trainer-form count (define-callbacks (set! count 1) count))
    (check-trainer-form count (define-training-step (x) (set! count 1) x))
    (check-trainer-form count (define-validation-step (x) (set! count 1) x))
    (check-trainer-form count (define-test-step (x) (set! count 1) x))
    (check-trainer-form count (define-predict-step (x) (set! count 1) x)))

  (test-case "L11: each body form appears at most once"
    (define-syntax-parse-rule (check-once (definer:id option ...) (name:id . rest))
      (check-refused (definer) (format "DEFINER: ~a appears twice" 'name)
                     (Twice) option ... (define-field n 1) (name . rest) (name . rest)))
    (check-once (define-trainer) (define-forward (x) x))
    (check-once (define-trainer) (define-optimizers 1))
    (check-once (define-trainer) (define-callbacks 1))
    (check-once (define-trainer) (define-hparams n))
    (check-once (define-trainer) (define-training-step (x) x))
    (check-once (define-trainer) (define-validation-step (x) x))
    (check-once (define-trainer) (define-test-step (x) x))
    (check-once (define-trainer) (define-predict-step (x) x))
    (check-once (define-callback) (define-state-key "twice"))
    (check-once (define-callback #:kind checkpoint) (define-last-checkpoints '()))
    (check-once (define-callback #:kind checkpoint) (define-best-checkpoint #f)))

  (test-case "L11: each body form belongs to its definer"
    (define-syntax-parse-rule (check-misplaced definer:id owner:id (name:id . rest))
      (check-refused (definer) (format "DEFINER: ~a is a ~a form" 'name 'owner)
                     (Misplaced) (name . rest)))
    (check-misplaced define-callback define-trainer (define-optimizers 1))
    (check-misplaced define-callback define-trainer (define-callbacks 1))
    (check-misplaced define-callback define-trainer (define-hparams n))
    (check-misplaced define-callback define-trainer (define-training-step (x) x))
    (check-misplaced define-callback define-trainer (define-validation-step (x) x))
    (check-misplaced define-callback define-trainer (define-test-step (x) x))
    (check-misplaced define-callback define-trainer (define-predict-step (x) x))
    (check-misplaced define-trainer define-callback (define-state-key "k"))
    (check-misplaced define-trainer define-callback (define-reader (n) 1))
    (check-misplaced define-trainer define-callback (define-last-checkpoints '()))
    (check-misplaced define-trainer define-callback (define-best-checkpoint #f))
    (check-misplaced define-callback define-layer (define-on-move (void)))
    (check-misplaced define-trainer define-layer (define-on-move (void)))
    (check-refused (define-layer)
                   "define-hook: only allowed directly inside define-trainer or define-callback"
                   (Hooked) (define-hook (on-fit-start) (void)) (define-forward (x) x)))

  (test-case "define-init is an ordinary name"
    (check-refused (define-trainer define-callback) "define-init: unbound identifier"
                   (Unbound) (define-init 1))
    (define-callback (Started n)
      (define (define-init m) (add1 m))
      (define-field started (define-init n))
      (define-reader (started) started))
    (check-equal? (Started-started (Started 1)) 2))

  (test-case "L11: a field is declared only directly inside a definer"
    (define any-definer
      "only allowed directly inside define-layer, define-trainer or define-callback")
    (check-refused-form (string-append "define-field: " any-definer) (define-field a 1))
    (check-refused-form (string-append "define-field*: " any-definer) (define-field* [a 1]))
    (check-refused-form
     "define-forward: only allowed directly inside define-layer or define-trainer"
     (define-forward (x) x))
    (check-refused (define-trainer define-callback) (string-append "define-field: " any-definer)
                   (Nested) (begin (define-field a 1)))
    (check-refused (define-trainer define-callback) (string-append "define-field: " any-definer)
                   (Nested) (define-hook (on-fit-start) (define-field a 1) a)))

  (test-case "a hook header without parentheses"
    (define expected "define-hook: expected a hook header, (hook-id formal ...)")
    (check-refused (define-trainer define-callback) expected (Bare) (define-hook on-fit-start 1))
    (check-refused (define-trainer define-callback) expected (Bare) (define-hook on-fit-start)))

  (test-case "an option given twice"
    (define-syntax-parse-rule (check-twice (definer:id ...) option:keyword value other)
      (check-refused (definer ...) (format "DEFINER: ~a appears twice" 'option)
                     (Twice) option value option other))
    (check-twice (define-layer define-trainer define-callback) #:contract void? any/c)
    (check-twice (define-layer define-trainer define-callback) #:predicate a b)
    (check-twice (define-trainer) #:automatic-optimization? #t #f)
    (check-twice (define-callback) #:kind plain monitor))

  (test-case "options come straight after the header"
    (check-refused (define-trainer define-callback)
                   "DEFINER: #:contract comes straight after the header"
                   (Late) (define-hook (on-fit-start) (void)) #:contract void?)
    (check-refused (define-trainer) "DEFINER: #:kind is not an option of define-trainer"
                   (Late) (define-hook (on-fit-start) (void)) #:kind monitor)))
