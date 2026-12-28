#lang racket/base

(module+ test
  (require (only-in racket/list append-map first last)
           (only-in racket/match match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt" copy! [dtype dtype-of] randn tensor tensor->list tensor-shape)
           (only-in "private/parity-battery.rkt"
                    answered-battery battery battery-bases battery-variants constant resemblance
                    trial trial-reply variant variant-unshown)
           (only-in "private/parity-derive.rkt"
                    alternates candidates exact-scalars-ladder inexact-scalars-ladder
                    large-scalars-ladder scalar-kind?)
           (only-in "private/parity-manifest.rkt"
                    argument entry entry-arguments entry-name find-entry)
           (only-in "private/parity-oracle.rkt"
                    answer answer-weak call-with-oracle likeness refusal refusal-reason run)
           (only-in "private/parity-report.rkt" findings summary)
           (only-in "private/parity-tables.rkt"
                    bound-ops lookalikes-of overrides-of table-of table-of-groups tables-with)
           (only-in "private/parity-values.rkt" holds-tensor? spec->value)
           (only-in "private/python-process.rkt" python))

  (define-runtime-path generated-rkt "../generated.rkt")
  (define-runtime-path made-up-ops "python/parity_made_up_ops.py")

  (define (bound-op name)
    (dynamic-require generated-rkt name))

  (define manifest (bound-ops))

  (define (result dtype shape . values)
    (hasheq 'dtype dtype 'shape shape 'values values))

  (define (accepted-with specs results
                         #:writes [writes (map (lambda (_) '(#f)) specs)]
                         #:shares [shares '()]
                         #:draws? [draws? #f])
    (answer (run specs results writes (map (lambda (_) shares) results) draws?) #f #f #f))

  (define (checked name reply #:op-of [op-of bound-op] #:tables [known (tables-with)])
    (findings (battery known (list (trial (find-entry manifest name) "" reply)) '() '() '() '() '())
              op-of))

  (test-case "every bound op derives argument lists of its own arity"
    (for ([e (in-list manifest)])
      (define arity (length (entry-arguments e)))
      (for ([specs (in-list (candidates e))])
        (check-equal? (length specs) arity (format "~a" (entry-name e))))))

  (test-case "an alternate changes the one argument it is for"
    (for* ([e (in-list manifest)]
           [base (in-value (first (candidates e)))]
           [position (in-range (length base))]
           [specs (in-list (alternates e base position))])
      (check-equal? (for/list ([a (in-list base)] [b (in-list specs)] [i (in-naturals)]
                               #:unless (equal? a b))
                      i)
                    (list position)
                    (format "~a ~a" (entry-name e) specs))))

  (test-case "an op that takes invertible matrices gets ones that don't commute"
    (define invertible
      (for/or ([specs (in-list (candidates (find-entry manifest 'mm)))])
        (match specs
          [(list `(cycle ,_ ,_ 3 3) `(cycle ,_ ,_ 3 3)) (map spec->value specs)]
          [_ #f])))
    (match-define (list a b) invertible)
    (define mm (bound-op 'mm))
    (check-true (for/or ([ab (in-list (tensor->list (mm a b)))]
                         [ba (in-list (tensor->list (mm b a)))])
                  (> (abs (- ab ba)) 0.1))))

  (test-case "a tensor fixed in place of an argument isn't tried: some kernels don't check its shape"
    (for ([spec (in-list '((randn) (rand 3) ((randn 3) (randn 2 2)) (#f (float32 1.0))))])
      (check-true (holds-tensor? spec) (format "~s" spec)))
    (for ([spec (in-list '(#f () 1 0.5 float32 (0 1)))])
      (check-false (holds-tensor? spec) (format "~s" spec))))

  (test-case "a result agrees by dtype, shape and value"
    (define (floor-of specs . expected)
      (checked 'floor-tensor (accepted-with (list specs) (list (apply result expected)))))
    (check-equal? (floor-of '(float32 (1.5 -0.5)) "float32" '(2) 1.0 -1.0) '())
    (check-equal? (floor-of '(float32 (+nan.0 +inf.0)) "float32" '(2) "+nan.0" "+inf.0") '())
    (check-equal? (floor-of '(float32 (+nan.0)) "float32" '(1) 0.0)
                  '("floor-tensor: result 0: element 0 is +nan.0, not 0.0"))
    (check-equal? (floor-of '(float32 (1.5)) "float32" '(1) "+nan.0")
                  '("floor-tensor: result 0: element 0 is 1.0, not +nan.0"))
    (check-equal? (floor-of '(float32 (1.5)) "float32" '(1 1) 1.0)
                  '("floor-tensor: result 0: shape (1), not (1 1)"))
    (check-equal? (floor-of '(float32 (1.5)) "float64" '(1) 1.0)
                  '("floor-tensor: result 0: dtype float32, not float64")))

  (test-case "bool and integer results are read in their own dtype"
    (define (agrees name specs #:writes [writes '((#f))] . expected)
      (check-equal? (checked name (accepted-with specs (list (apply result expected))
                                                 #:writes writes))
                    '()))
    (agrees 'gt-scalar '((float32 (1.0 3.0)) 2.0) "bool" '(2) 0 1)
    (agrees 'argsort '((float32 (3.0 1.0 2.0)) 0 #f) "int64" '(3) 1 2 0)
    (agrees 'sum-dim-intlist '((float32 (3.0 1.0)) #f #f int32) "int32" '() 4)
    (define (doubled dtype . values)
      (define spec (list dtype values))
      (apply agrees 'add-tensor (list spec spec 1) #:writes '((#f) (#f))
             (symbol->string dtype) (list (length values))
             (map (lambda (v) (* 2 v)) values))
      (check-equal? (dtype-of (spec->value spec)) dtype))
    (doubled 'int8 -64 0 63)
    (doubled 'int16 -16384 0 16383)
    (doubled 'int32 (- (expt 2 30)) 0 (sub1 (expt 2 30))))

  (test-case "a dtype with no reader is a finding"
    (check-equal? (checked 'resolve-conj
                           (accepted-with '((complex (float32 (4.0)) (float32 (0.0))))
                                          (list (result "complex32" '(1) '(4.0 0.0)))
                                          #:writes '((#f))))
                  (list (string-append "resolve-conj: generated-parity: "
                                       "no reader for the elements of a complex32 tensor"))))

  (test-case "a tensor argument is compared after the call"
    (define floors (accepted-with '((float32 (1.5))) (list (result "float32" '(1) 1.0))))
    (define ((written-after op) t)
      (define r (op t))
      (copy! t r)
      r)
    (check-equal? (checked 'floor-tensor floors
                           #:op-of (lambda (name) (written-after (bound-op name))))
                  '("floor-tensor: tensor argument 0: written, and PyTorch leaves it alone"))
    (define fills
      (accepted-with '((float32 (1.5 2.5)) (bool (0 1)) 0.0)
                     (list (result "float32" '(2) 1.5 0.0))
                     #:writes (list (list (result "float32" '(2) 1.5 0.0)) '(#f) '())
                     #:shares '(0)))
    (check-equal? (checked 'masked-fill-scalar! fills) '())
    (check-equal? (checked 'masked-fill-scalar! fills
                           #:op-of (lambda (_) (bound-op 'masked-fill-scalar)))
                  '("masked-fill-scalar!: result 0: in the storage of tensor arguments (), not (0)"
                    "masked-fill-scalar!: tensor argument 0: left alone, and PyTorch writes it")))

  (test-case "a zero written over a zero of the other sign is no write"
    (define zeros (accepted-with '((float32 (0.0 1.0))) (list (result "float32" '(2) 0.0 1.0))))
    (check-equal? (checked 'floor-tensor zeros
                           #:op-of (lambda (_)
                                     (lambda (t)
                                       (copy! t (tensor '(-0.0 1.0)))
                                       (tensor '(0.0 1.0)))))
                  '()))

  (test-case "an op whose stride defaults to the empty list is called with it"
    (match-define (list specs _ ...) (candidates (find-entry manifest 'max-pool2d)))
    (check-equal? (list-ref specs 2) '())
    (check-equal? (tensor-shape
                   ((bound-op 'max-pool2d) (randn 1 1 4 4) '(2 2) '() '(0 0) '(1 1) #f))
                  '(1 1 2 2)))

  (test-case "each ladder of scalars fills every Scalar slot, defaults included"
    (define scalars
      (for/list ([ladder (in-list (list exact-scalars-ladder large-scalars-ladder
                                        inexact-scalars-ladder))])
        (for*/list ([e (in-list manifest)]
                    [specs (in-list (candidates e #:ladder ladder))]
                    [(arg spec) (in-parallel (entry-arguments e) specs)]
                    #:when (scalar-kind? arg)
                    [scalar (in-list (if (list? spec) spec (list spec)))])
          scalar)))
    (match-define (list exact large inexact) scalars)
    (check-pred pair? exact)
    (check-true (andmap exact-integer? exact))
    (check-true (for/and ([n (in-list large)])
                  (and (exact-integer? n) (not (= n (exact->inexact n))))))
    (check-true (andmap flonum? inexact)))

  (test-case "a rejected op is a finding unless it is listed, a listed one if PyTorch runs it"
    (define listed (tables-with #:untested (hasheq 'floor-tensor '(rejected "a reason"))))
    (define accepted (accepted-with '((float32 (1.5))) (list (result "float32" '(1) 1.0))))
    (define rejected (refusal "RuntimeError: boom"))
    (define runs '("floor-tensor: listed as untested, but PyTorch runs it; delete its line"))
    (check-equal? (checked 'floor-tensor rejected)
                  '("floor-tensor: PyTorch rejects it: RuntimeError: boom"))
    (check-equal? (checked 'floor-tensor rejected #:tables listed) '())
    (check-equal? (checked 'floor-tensor accepted #:tables listed) runs)
    (check-equal? (checked 'floor-tensor accepted #:tables listed
                           #:op-of (lambda (_) (lambda (_) (error "broken"))))
                  runs))

  (test-case "a listed op whose class PyTorch contradicts is a finding"
    (define (listed-as class reply)
      (checked 'floor-tensor (refusal reply)
               #:tables (tables-with
                         #:untested (table-of-groups `(((mm floor-tensor) ,class "a reason"))))))
    (check-equal? (listed-as 'no-cpu-kernel "NoKernel: Could not run")
                  '("mm: a recipe or untested line names no op of the manifest"))
    (check-equal? (listed-as 'rejected "RuntimeError: boom")
                  '("mm: a recipe or untested line names no op of the manifest"))
    (check-not-false
     (member "floor-tensor: listed as rejected, but PyTorch answers NoKernel: Could not run"
             (listed-as 'rejected "NoKernel: Could not run")))
    (check-not-false
     (member "floor-tensor: listed as no-cpu-kernel, but PyTorch answers RuntimeError: boom"
             (listed-as 'no-cpu-kernel "RuntimeError: boom"))))

  (test-case "a result in another tensor's storage is told from a copy"
    (define views
      (accepted-with '((float32 (1.5 2.5))) (list (result "float32" '(2) 1.5 2.5)) #:shares '(0)))
    (check-equal? (checked 'detach views) '())
    (check-equal? (checked 'detach-copy views)
                  '("detach-copy: result 0: in the storage of tensor arguments (), not (0)")))

  (test-case "a functional op that draws or writes is a finding unless it is no-retry"
    (define (retried name #:writes [writes '((#f))] #:draws? [draws? #f])
      (define op (find-entry manifest name))
      (define reply
        (accepted-with '((float32 (1.5))) (list (result "float32" '(1) 1.0))
                       #:writes writes #:draws? draws?))
      (for/list ([no-retry? (in-list '(#f #t))])
        (define e (struct-copy entry op [no-retry? no-retry?]))
        (define b (battery (tables-with) (list (trial e "" reply)) '() '() '() '() '()))
        (length (filter (lambda (finding) (regexp-match? #rx"lacks #:no-retry" finding))
                        (findings b bound-op)))))
    (check-equal? (retried 'floor-tensor) '(0 0))
    (check-equal? (retried 'floor-tensor #:draws? #t) '(1 0))
    (check-equal? (retried 'floor-tensor #:writes (list (list (result "float32" '(1) 2.0)))) '(1 0))
    (check-equal? (retried 'floor! #:draws? #t) '(0 0)))

  (test-case "a recipe for no op of the manifest is a finding"
    (check-equal? (findings (battery (tables-with #:recipes (hasheq 'gone '()))
                                     '() '() '() '() '() '())
                            bound-op)
                  '("gone: a recipe or untested line names no op of the manifest")))

  (test-case "an override line of several names is one override of each"
    (check-equal? (append-map overrides-of '((mm "[a]" (1)) ((mv dot) "[b]" (2))))
                  '((mm "[a]" (1)) (mv "[b]" (2)) (dot "[b]" (2)))))

  (test-case "a name on two lines of a table is an error"
    (check-equal? (table-of '((mm 1) (mv 2))) (hasheq 'mm '(1) 'mv '(2)))
    (check-exn #rx"mm has two lines" (lambda () (table-of '((mm 1) (mv 2) (mm 3))))))

  (test-case "an argument nothing shows to matter needs a line, and a line needs such an argument"
    (define (reported . lines)
      (define unshown (if (null? lines) (hasheq) (hasheq 'mm (table-of lines))))
      (define mm (find-entry manifest 'mm))
      (findings (battery (tables-with #:unshown unshown) '() '() '()
                         (list (variant mm 'self '() #f) (variant mm 'mat2 '() "runs out of time"))
                         '() '())
                bound-op))
    (check-equal? (reported)
                  (list (string-append "mm[mat2]: no variant shows that it matters, "
                                       "and no line says why: runs out of time")))
    (check-equal? (reported '(mat2 "a reason")) '())
    (check-equal? (map (lambda (finding) (first (regexp-match #rx"^[^:]*" finding)))
                       (reported '(mat2 "a reason") '(self "a reason")))
                  '("mm[self]")))

  (test-case "a line names each value a binding stuck at would pass with, and no other"
    (define gather (find-entry manifest 'gather))
    (define (trial-with sparse-grad)
      (trial gather "" (accepted-with `((float32 (3.0 1.0)) 0 (int64 (1 0)) ,sparse-grad)
                                      (list (result "float32" '(2) 1.0 3.0))
                                      #:writes '((#f) () (#f) ()))))
    (define unmoved (variant gather 'sparse_grad '() "unmoved"))
    (define (reported #:op [op (bound-op 'gather)] . values)
      (define unshown (hasheq 'gather (table-of `((sparse_grad "a reason" ,@values)))))
      (findings (battery (tables-with #:unshown unshown) (list (trial-with #f)) '() '()
                         (list unmoved)
                         (list (constant unmoved 3 #f) (constant unmoved 3 #t))
                         '())
                (lambda (_) op)))
    (check-equal? (reported #f #t) '())
    (check-equal? (reported)
                  '("gather[sparse_grad]: a binding stuck at (#f #t) passes, and its line says ()"))
    (define ((refusing refused) t dim index sparse-grad)
      (when (eq? sparse-grad refused)
        (error "refused"))
      ((bound-op 'gather) t dim index sparse-grad))
    (check-equal? (reported #:op (refusing #t) #f #t)
                  (list (string-append "gather[sparse_grad]: a binding stuck at (#f) passes, "
                                       "and its line says (#f #t)"))))

  (test-case "an op another would pass for needs a line, and a line needs such an op"
    (define mm (find-entry manifest 'mm))
    (define (reported reply . others)
      (define lines (lookalikes-of `((mm ,others "a reason"))))
      (findings (battery (tables-with #:lookalikes lines) '() '() '() '() '()
                         (list (resemblance mm (if (list? reply) (likeness reply '()) reply))))
                bound-op))
    (define matmul (find-entry manifest 'matmul))
    (check-equal? (reported (list matmul)) '("mm: matmul would pass for it on every input"))
    (check-equal? (reported (list matmul) 'matmul) '())
    (check-equal? (reported (list matmul) 'matmul 'mv)
                  '("mm: mv is recorded as passing for it, but it doesn't; delete it"))
    (check-equal? (reported (refusal "runs out of time"))
                  '("mm: asking which ops answer alike fails: runs out of time")))

  (test-case "a line of aliases covers each pair of them, and a stale member is a finding"
    (define aliases (map (lambda (name) (find-entry manifest name)) '(mm matmul mv)))
    (define (reported alike-of . lines)
      (findings (battery (tables-with #:lookalikes (lookalikes-of lines)) '() '() '() '() '()
                         (for/list ([e (in-list aliases)]) (resemblance e (likeness (alike-of e) '()))))
                bound-op))
    (define (all-others e) (remq e aliases))
    (define (all-others-but-mv e)
      (if (eq? 'mv (entry-name e)) '() (remq* (list e (last aliases)) aliases)))
    (check-equal? (reported all-others '((mm matmul mv) "a reason")) '())
    (check-equal? (length (reported all-others '((mm matmul) "a reason"))) 4)
    (check-equal? (reported all-others '((mm matmul) "a reason") '(mv (mm matmul) "a reason")
                            '(mm (mv) "a reason") '(matmul (mv) "a reason"))
                  '())
    (check-equal? (sort (reported all-others-but-mv '((mm matmul mv) "a reason")) string<?)
                  (for/list ([pair (in-list '((matmul mv) (mm mv) (mv matmul) (mv mm)))])
                    (match-define (list name other) pair)
                    (format "~a: ~a is recorded as passing for it, but it doesn't; delete it"
                            name other)))
    (check-exn #rx"mv is recorded twice as passing for mm"
               (lambda () (lookalikes-of '(((mm matmul mv) "a reason") (mm (mv) "a reason"))))))

  (test-case "two ops that call the same kernels both ways need no line, and may have none"
    (define mm (find-entry manifest 'mm))
    (define matmul (find-entry manifest 'matmul))
    (define (reported kernels-of-mm kernels-of-matmul . lines)
      (findings (battery (tables-with #:lookalikes (lookalikes-of lines)) '() '() '() '() '()
                         (list (resemblance mm (likeness (list matmul) kernels-of-mm))
                               (resemblance matmul (likeness (list mm) kernels-of-matmul))))
                bound-op))
    (check-equal? (reported (list matmul) (list mm)) '())
    (check-equal? (length (reported (list matmul) '())) 2)
    (check-equal? (length (reported '() (list mm))) 2)
    (check-equal? (reported (list matmul) (list mm) '((mm matmul) "a reason"))
                  (for/list ([pair (in-list '((matmul mm) (mm matmul)))])
                    (match-define (list name other) pair)
                    (format (string-append "~a: ~a is recorded as passing for it, "
                                           "but both call the same kernels; delete it")
                            name other))))

  (test-case "a line of two groups pairs the ops of one with those of the other"
    (check-equal? (lookalikes-of '((((mm) (matmul mv)) "a reason")))
                  (hasheq 'mm '(matmul mv) 'matmul '(mm) 'mv '(mm))))

  (test-case "the summary names the ops of a refused question"
    (define mm (find-entry manifest 'mm))
    (define lines
      (summary (battery (tables-with) '()
                        (list (trial mm "[infinities]" (refusal "ValueError: boom"))) '() '() '()
                        (list (resemblance mm (refusal "runs out of time"))))))
    (check-not-false (member "1 edge inputs rejected (mm[infinities])" lines))
    (check-not-false (member "1 questions of which ops answer alike refused (mm: runs out of time)"
                             lines)))

  (define (made-up name)
    (entry (string->symbol name) name (list (argument 'x 'tensor #f #f #f)) #f 1 #f))

  (define (flagged name)
    (entry (string->symbol name)
           name
           (list (argument 'x 'tensor #f #f #f) (argument 'flag 'bool #f #f #f))
           #f
           1
           #f))

  (define extra-tensor-ignored
    (entry 'ignores_the_extra_tensor
           "ignores_the_extra_tensor"
           (list (argument 'x 'tensor #f #f #f) (argument 'extra 'optional-tensor #f #f #f))
           #f
           1
           #f))

  (define (battery-of #:tables [known (tables-with)] . entries)
    (call-with-oracle #:script made-up-ops
                      (lambda (ask) (answered-battery ask entries known))))

  (define (base-replies . names)
    (map trial-reply (battery-bases (apply battery-of (map made-up names)))))

  (define (flag-variant name)
    (last (battery-variants (battery-of (flagged name)))))

  (define (tells-integers-apart default)
    (entry 'tells_integers_apart
           "tells_integers_apart"
           (list (argument 'x 'tensor #f #f #f) (argument 'n 'scalar #f default #f))
           #f
           1
           #f))

  (cond
    [(not python) (displayln "[parity-battery-test] skipped the made-up ops: no python3")]
    [else
     (test-case "an op that kills Python is named and the others are still answered"
       (match-define (list before (refusal death) _ damaged (refusal stall) after)
         (base-replies "fine" "dies" "fine" "dies_unless_first" "stalls" "fine"))
       (check-regexp-match #rx"^kills the Python process" death)
       (check-equal? stall "runs out of time")
       (check-equal? (list damaged after) (list before before)))
     (test-case "a rejection carries the first reason, a missing kernel its own"
       (check-equal? (map refusal-reason
                          (base-replies "refuses" "lacks_a_kernel" "differs_when_repeated"))
                     '("ValueError: boom"
                       "NoKernel: no CPU kernel"
                       "Undefined: answers uninitialised memory")))
     (test-case "one value, no value, or one value from one value is weak"
       (check-equal? (map answer-weak
                          (base-replies "fine" "constant" "empty" "lone_values_only"
                                        "reduces_to_one_value"))
                     '(#f "one value" "empty" "one value" #f)))
     (test-case "an op that tells NaN apart gets an input that holds it"
       (match-define (list (answer (run (list spec) _ _ _ _) _ weak _))
         (base-replies "tells_nan_apart"))
       (check-false weak)
       (check-regexp-match #rx"nan" (format "~a" spec)))
     (test-case "2 and 2.0 reach Python as an integer and a float"
       (define (dtype-with default)
         (match-define (list (trial _ _ (answer (run _ (list result) _ _ _) _ _ _)))
           (battery-bases (battery-of (tells-integers-apart default))))
         (hash-ref result 'dtype))
       (check-equal? (map dtype-with '(2 2.0)) '("int64" "float32")))
     (test-case "a change the comparison would forgive doesn't show that an argument matters"
       (check-equal? (variant-unshown (flag-variant "moves_below_tolerance"))
                     "no value tried changes the answer")
       (check-false (variant-unshown (flag-variant "moves_above_tolerance"))))
     (test-case "a write shows that an argument matters"
       (check-false (variant-unshown (flag-variant "writes_with_the_flag"))))
     (test-case "an extra tensor the op leaves alone doesn't show that its argument matters"
       (check-equal? (variant-unshown (last (battery-variants (battery-of extra-tensor-ignored))))
                     "no value tried changes the answer"))
     (test-case "an unshown argument keeps the refusal or the crash"
       (check-equal? (variant-unshown (flag-variant "refuses_the_flag")) "ValueError: no such flag")
       (check-regexp-match #rx"^kills the Python process"
                           (variant-unshown (flag-variant "dies_with_the_flag"))))
     (test-case "a value PyTorch refuses is not one a binding stuck at would pass with"
       (define recorded (hasheq 'x '("a reason") 'flag '("a reason" #f)))
       (define b
         (battery-of (flagged "refuses_the_flag")
                     #:tables (tables-with #:unshown (hasheq 'refuses_the_flag recorded))))
       (define (ignores-its-flag x flag)
         (tensor '(1.0 2.0)))
       (check-equal? (findings b (lambda (_) ignores-its-flag)) '()))
     (test-case "a variant on another input is compared with that input unchanged"
       (define moves (flagged "moves_on_columns_of_one"))
       (define one-row
         (tables-with #:unshown (hasheq 'moves_on_columns_of_one (hasheq 'x '("a reason")))))
       (define b (battery-of moves #:tables one-row))
       (define (answers-with flag->first)
         (findings b (lambda (_)
                       (lambda (x flag)
                         (tensor (list (if (equal? '(3 1) (tensor-shape x)) (flag->first flag) 0.0)
                                       2.0))))))
       (check-equal? (answers-with (lambda (flag) (if flag 1.0 0.0))) '())
       (check-equal? (answers-with (lambda (_) 1.0))
                     (list (string-append "moves_on_columns_of_one[flag] unchanged: "
                                          "result 0: element 0 is 1.0, not 0.0"))))
     (test-case "two ops are told apart when one of their inputs does it"
       (define b
         (battery-of (made-up "fine") (made-up "also_fine") (made-up "fine_but_for_nan")
                     (flagged "moves_above_tolerance")))
       (check-equal? (filter (lambda (finding) (regexp-match? #rx"would pass" finding))
                             (findings b (lambda (_) void)))
                     '("fine: also_fine would pass for it on every input"
                       "also_fine: fine would pass for it on every input")))
     (test-case "two arguments of one kind that could trade places are a finding"
       (define (of-two-scalars name)
         (define arguments
           (list (argument 'x 'tensor #f #f #f) (argument 'a 'scalar #f 2 #f)
                 (argument 'b 'scalar #f 1 #f)))
         (entry (string->symbol name) name arguments #f 1 #f))
       (define (swaps-in b)
         (filter (lambda (finding) (regexp-match? #rx"trade places|symmetric" finding))
                 (findings b (lambda (_) void))))
       (check-equal? (swaps-in (battery-of (of-two-scalars "subtracts"))) '())
       (check-equal? (swaps-in (battery-of (of-two-scalars "adds")))
                     '("adds: a and b could trade places in a binding and pass"))
       (define ((recorded known) name)
         (swaps-in (battery-of (of-two-scalars name) #:tables known)))
       (define reasons (hasheq 'a '("a reason") 'b '("a reason")))
       (check-equal? ((recorded (tables-with #:unshown (hasheq 'adds reasons))) "adds") '())
       (define symmetric (tables-with #:symmetric (table-of-groups '(((adds) a b "a reason")))))
       (check-equal? ((recorded symmetric) "adds") '())
       (define stale (tables-with #:symmetric (table-of-groups '(((subtracts) a b "a reason")))))
       (check-equal? ((recorded stale) "subtracts")
                     (list (string-append "subtracts: a and b are recorded as symmetric, "
                                          "but an input tells them apart; delete it"))))
     (test-case "the summary counts each op once"
       (define known
         (tables-with #:untested (hasheq 'lacks_a_kernel '(no-cpu-kernel "a reason"))
                      #:recipes (hasheq 'fine '((randn 2)))
                      #:unshown (hasheq 'fine (hasheq 'x '("a reason")))))
       (check-equal?
        (summary (battery-of #:tables known
                             (made-up "fine") (made-up "constant") (made-up "refuses")
                             (made-up "lacks_a_kernel") (flagged "refuses_the_flag")
                             (made-up "refuses_cycles")))
        (list "6 ops: 3 derived, 1 by recipe, 1 rejected, 1 listed as untested"
              "4 variants, 6 edge inputs, 0 overrides"
              (string-append "2 edge inputs rejected "
                             "(refuses_cycles[ties and NaN]; refuses_cycles[infinities])")
              "1 weak (constant one value)"
              (string-append "5 arguments no variant shows to matter, 4 unrecorded ("
                             "constant[x]: no value tried changes the answer; "
                             "refuses_the_flag[x]: no value tried changes the answer; "
                             "refuses_the_flag[flag]: ValueError: no such flag; "
                             "refuses_cycles[x]: no value tried changes the answer)")
              "0 ops for which another would pass, unrecorded"
              "0 pairs of arguments that could trade places, unrecorded"
              "0 pairs of ops call the same kernels"
              "0 questions of which ops answer alike refused"
              "0 ops answer in a dtype Racket cannot name")))]))
