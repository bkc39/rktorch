#lang racket/base

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre expr))
           (only-in racket/contract/region define/contract)
           rackunit
           (only-in syntax/macro-testing convert-compile-time-error)
           (only-in syntax/parse/define define-syntax-parse-rule)
           "../main.rkt"
           "../nn.rkt")

  (define ((message-matching pattern) e)
    (and (exn:fail:syntax? e)
         (regexp-match? pattern
                        (regexp-replace* #rx"[ \n]+" (exn-message e) " "))))

  (define-syntax-parse-rule (check-syntax-error pattern:expr form:expr ...)
    (check-exn (message-matching pattern)
               (lambda () (convert-compile-time-error (let () form ... (void))))))

  (test-case "L11: a field is declared once"
    (check-syntax-error
     #rx"define-layer: norm1 is declared twice at: norm1"
     (define-layer (Twice)
       (define-field norm1 1)
       (define-forward (x) x)
       (define-field norm1 2)))
    (check-syntax-error
     #rx"define-layer: norm1 is declared twice"
     (define-layer (Twice norm1)
       (define-field norm1)
       (define-field norm1)
       (define-forward (x) x)))
    (check-syntax-error
     #rx"define-layer: norm1 is declared twice"
     (define-layer (Twice)
       (define-field* [norm1 1] [norm1 2])
       (define-forward (x) x)))
    (check-syntax-error
     #rx"define-layer: norm1 is declared twice"
     (define-layer (Twice)
       (define-field* [norm1 1] [norm2 2])
       (define-forward (x) x)
       (define-field norm1 3))))

  (test-case "L11: a field name has no dot"
    (check-syntax-error
     #rx"define-field: a field name may not contain a dot; it is one state-dict segment at: a.b"
     (define-layer (Dotted) (define-field a.b 1) (define-forward (x) x)))
    (check-syntax-error
     #rx"a field name may not contain a dot; it is one state-dict segment"
     (define-layer (Dotted) (define-field* [a.b 1]) (define-forward (x) x))))

  (test-case "L11: a field may not be defined over an argument"
    (check-syntax-error
     #rx"define-field: norm is already a constructor argument; set! it and write [(]define-field norm[)], or rename the argument"
     (define-layer (Over norm) (define-field norm (Linear 1 norm)) (define-forward (x) x)))
    (check-syntax-error
     #rx"norm is already a constructor argument"
     (define-layer (Over #:norm [norm #f]) (define-field* [norm 1]) (define-forward (x) x)))
    (check-syntax-error
     #rx"norm is already a constructor argument"
     (define-layer (Over . norm) (define-field norm 1) (define-forward (x) x))))

  (test-case "L11: (define-field id) needs a variable"
    (define outer 1)
    (check-syntax-error
     #rx"define-field: norm is not a constructor argument or a definition in the body in: norm"
     (define-layer (Missing) (define-field norm) (define-forward (x) x)))
    (check-syntax-error
     #rx"define-field: outer is not a constructor argument or a definition in the body"
     (define-layer (Missing) (define-field outer) (define-forward (x) x)))
    (check-equal? outer 1))

  (test-case "L11: a later body may not set! a constructor variable"
    (check-syntax-error
     #rx"define-forward: cannot set! the constructor variable count; declare it with define-field at: count"
     (define-layer (Counting count)
       (define-forward (x) (set! count (add1 count)) x)))
    (check-syntax-error
     #rx"define-on-move: cannot set! the constructor variable count; declare it with define-field"
     (define-layer (Counting)
       (define count 0)
       (define-on-move (set! count (add1 count)))
       (define-forward (x) x)))
    (check-syntax-error
     #rx"define-forward: cannot set! the constructor variable count; declare it with define-field"
     (define-layer (Counting count)
       (define (bump!) (set! count (add1 count)))
       (define-forward (x) (bump!) x)))
    (check-syntax-error
     #rx"define-forward: cannot set! the constructor variable count; declare it with define-field"
     (define-layer (Counting count)
       (define-syntax-parse-rule (bump!) (set! count (add1 count)))
       (define-forward (x) (bump!) x)))
    (check-syntax-error
     (regexp (string-append "define-forward: cannot set! the constructor variable count;"
                            " declare it with define-field at: count in: [(]set! count [.][.][.][)]"))
     (define-layer (Counting)
       (define/contract count number? 0)
       (define-forward (x) (set! count (add1 count)) x)))
    (check-syntax-error
     #rx"define-forward: cannot set! the constructor variable count; declare it with define-field"
     (define-layer (Counting)
       (define/contract count number? 0)
       (define (bump!) (set! count (add1 count)))
       (define-forward (x) (bump!) x))))

  (test-case "a definition that defines syntax may not become a field"
    (define-syntax-parse-rule (check-not-a-field form name)
      (check-syntax-error
       #rx"define-field: [^ ]* is defined by a form that defines syntax, which a field cannot name; use define"
       (define-layer (Shared) form (define-field name) (define-forward (x) x))))
    (check-not-a-field (define/contract size number? 0) size)
    (check-not-a-field (struct point (x)) point)
    (check-not-a-field (struct point (x)) point-x)
    (check-not-a-field (define-syntax-parse-rule (size) 1) size))

  (test-case "a header names each argument once"
    (check-syntax-error
     #rx"define-layer: duplicate argument name at: a in: [(]define-layer [(]Twice a a[)]"
     (define-layer (Twice a a) (define-forward () a)))
    (check-syntax-error
     #rx"define-layer: duplicate argument name at: a"
     (define-layer (Twice a #:b [a 1]) (define-forward () a)))
    (check-syntax-error
     #rx"define-layer: duplicate argument name at: a"
     (define-layer (Twice a . a) (define-forward () a))))

  (test-case "a bad argument is reported in a constructor's words"
    (check-syntax-error
     #rx"define-layer: expected constructor formal .* while parsing constructor arguments: "
     (define-layer (Numbered 1) (define-forward () 1))))

  (test-case "a function that nothing uses is still checked"
    (check-syntax-error
     #rx"missing: unbound identifier"
     (define-layer (Unused) (define (never x) (missing x)) (define-forward (x) x)))
    (define-layer (Unused)
      (define count 0)
      (define (mode-now) (with-mode mode))
      (define (count!) (set! count (add1 count)) (mode-now))
      (define-forward (x) x))
    (check-equal? ((Unused) 1) 1))

  (test-case "L11: define-layer has one define-forward and at most one define-on-move"
    (check-syntax-error #rx"define-layer: missing define-forward"
                        (define-layer (Still) (define-field net 1)))
    (check-syntax-error #rx"define-layer: missing define-forward" (define-layer (Still)))
    (check-syntax-error
     #rx"define-layer: define-forward appears twice"
     (define-layer (Twice) (define-forward (x) x) (define-forward (y) y)))
    (check-syntax-error
     #rx"define-layer: define-on-move appears twice"
     (define-layer (Twice)
       (define-on-move (void))
       (define-forward (x) x)
       (define-on-move (void)))))

  (test-case "L11: a body form is allowed only directly inside a definer"
    (define any-definer "define-layer, define-trainer or define-callback")
    (define-syntax-parse-rule (check-outside name definers form)
      (check-syntax-error
       (regexp (format "~a: only allowed directly inside ~a( at| in|$)" (regexp-quote name) definers))
       form))
    (check-outside "define-field" any-definer (define-field a 1))
    (check-outside "define-field" any-definer (define-field a))
    (check-outside "define-field*" any-definer (define-field* [a 1]))
    (check-outside "define-forward" "define-layer or define-trainer" (define-forward (x) x))
    (check-outside "define-on-move" "define-layer" (define-on-move 1))
    (check-outside "define-field" any-definer
                   (define-layer (Nested)
                     (begin (define-field a 1))
                     (define-forward (x) x)))
    (check-outside "define-field" any-definer
                   (define-layer (Nested)
                     (let () (define-field a 1) a)
                     (define-forward (x) x)))
    (check-outside "define-field" any-definer
                   (define-layer (Nested)
                     (define-forward (x) (define-field a 1) x))))

  (define-syntax-parse-rule (field-of name) (define-field name 1))

  (test-case "L11: a macro may not expand to a body form"
    (check-syntax-error
     #rx"define-field: only allowed directly inside define-layer, define-trainer or define-callback( at| in|$)"
     (define-layer (Generated) (field-of a) (define-forward (x) x))))

  (test-case "L11: define-field* takes [id expr] clauses, and at least one"
    (check-syntax-error
     #rx"define-field[*]: expected [[]id expr[]] at: norm1"
     (define-layer (Grouped norm1) (define-field* norm1) (define-forward (x) x)))
    (check-syntax-error
     #rx"define-field[*]: expected [[]id expr[]] at: [(]norm1[)]"
     (define-layer (Grouped norm1) (define-field* [a 1] [norm1]) (define-forward (x) x)))
    (check-syntax-error
     #rx"define-field[*]: expected at least one [[]id expr[]]"
     (define-layer (Grouped) (define-field*) (define-forward (x) x))))

  (test-case "options come straight after the header"
    (check-syntax-error
     #rx"define-layer: #:contract comes straight after the header"
     (define-layer (Late) (define-forward (x) x) #:contract void?))
    (check-syntax-error
     #rx"define-layer: #:forward is not an option of define-layer"
     (define-layer (Keyed) #:forward (x) x))
    (check-syntax-error
     #rx"#:contract is only allowed at module level"
     (define-layer (Local) #:contract void? (define-forward (x) x)))
    (check-syntax-error
     #rx"#:predicate names the exported predicate and needs #:contract"
     (define-layer (Local) #:predicate local? (define-forward (x) x))))

  (test-case "a header has a constructor's shape"
    (check-syntax-error #rx"define-layer: expected a constructor header, [(]name argument [.][.][.][)]"
                        (define-layer "name" (define-forward (x) x)))
    (check-syntax-error #rx"define-layer: expected a constructor header"
                        (define-layer ((Curried a) b) (define-forward (x) x))))

  (test-case "with-mode outside a body names every form that binds it"
    (check-syntax-error
     #rx"with-mode: only allowed inside a define-forward or define-on-move body, or a trainer or callback hook( at| in|$)"
     (with-mode mode)))

  (test-case "a constructor that calls a function needing an instance is refused"
    (check-syntax-error
     #rx"with-mode: only allowed inside"
     (define-layer (Moded)
       (define (now) (with-mode mode))
       (define (later) (now))
       (define started (later))
       (define-forward () started))))

  (test-case "a function defined in the body may not be assigned"
    (check-syntax-error
     #rx"define-layer: cannot set! step, a function defined in the body"
     (define-layer (Assigned)
       (define (step x) x)
       (set! step add1)
       (define-forward (x) (step x)))))

  (test-case "a definition may not be repeated"
    (check-syntax-error
     #rx"duplicate"
     (define-layer (Repeated) (define a 1) (define a 2) (define-forward (x) a)))
    (check-syntax-error
     #rx"duplicate"
     (define-layer (Repeated) (define a 1) (define-field a 2) (define-forward (x) a)))))
