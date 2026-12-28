#lang racket/base

(module+ test
  (require (only-in racket/port call-with-output-string)
           (only-in racket/pretty pretty-print-columns pretty-write)
           (only-in racket/sequence sequence-length)
           (only-in racket/string string-join)
           (only-in rackunit check-equal? test-case)
           (only-in resyntax/grimoire/syntax-property-bundle
                    syntax-property-bundle-entries)
           (only-in resyntax/private/analyzer expansion-analyze)
           (only-in resyntax/private/syntax-neighbors
                    syntax-label-original-paths)
           resyntax/test/private/rackunit
           (only-in threading ~>)
           "resyntax-rules.rkt"
           (submod "resyntax-rules.rkt" private))

  (define (program #:columns [columns #f] . forms)
    (code-block
     (call-with-output-string
      (lambda (out)
        (displayln "#lang racket/base" out)
        (for ([form (in-list forms)])
          (cond
            [columns
             (parameterize ([pretty-print-columns columns])
               (pretty-write form out))]
            [else (writeln form out)]))))))

  (define (runtime-path-analysis-entry-count . forms)
    (define expanded
      (parameterize ([current-namespace (make-base-namespace)])
        (~> `(module analyzed racket/base ,@forms)
            (datum->syntax #f _)
            syntax-label-original-paths
            expand)))
    (~> (expansion-analyze runtime-path-forms-analyzer expanded)
        syntax-property-bundle-entries
        sequence-length))

  (test-case "the runtime-path analyzer labels only the racket/runtime-path module path"
    (check-equal? (runtime-path-analysis-entry-count '(require racket/runtime-path)
                                                     '(define a 1)
                                                     '(define b 2))
                  1))

  (parameterize ([current-suite-under-test rktorch-rules])
    (test-case "ge on a tensor becomes >="
      (check-suite-refactors
       (program '(require torch) '(ge (tensor (list 1 2 3)) 2))
       (program '(require torch) '(>= (tensor (list 1 2 3)) 2))))

    (test-case "gt, le and lt become >, <= and <"
      (check-suite-refactors
       (program '(require torch)
                '(let ([t (tensor (list 1 2 3))])
                   (list (gt t 1) (le t 2) (lt t (tensor (list 3 2 1))))))
       (program '(require torch)
                '(let ([t (tensor (list 1 2 3))])
                   (list (> t 1) (<= t 2) (< t (tensor (list 3 2 1))))))))

    (test-case "add, sub, mul and div become +, -, * and /"
      (check-suite-refactors
       (program '(require torch)
                '(let ([t (tensor (list 1.0 2.0))])
                   (list (add t 1.0) (sub 1.0 t) (mul t t) (div t 2.0))))
       (program '(require torch)
                '(let ([t (tensor (list 1.0 2.0))])
                   (list (+ t 1.0) (- 1.0 t) (* t t) (/ t 2.0))))))

    (test-case "matmul becomes @"
      (check-suite-refactors
       (program '(require torch)
                '(let ([m (eye 2)]) (matmul m m)))
       (program '(require torch)
                '(let ([m (eye 2)]) (@ m m)))))

    (test-case "a named operator in a ~> step becomes the symbol"
      (check-suite-refactors
       (program '(require torch) '(~> (tensor (list 1.0 2.0)) (mul 2.0)))
       (program '(require torch) '(~> (tensor (list 1.0 2.0)) (* 2.0)))))

    (test-case "a ~>> step keeps its operand first"
      (check-suite-refactors
       (program '(require torch) '(~>> (tensor (list 1.0 2.0)) (sub 1.0)))
       (program '(require torch) '(~>> (tensor (list 1.0 2.0)) (- 1.0)))))

    (test-case "mul stays where * is racket/base's"
      (check-suite-does-not-refactor
       (program '(require (only-in torch mul tensor))
                '(mul (tensor (list 1.0 2.0)) 2.0))))

    (test-case "L9: mul stays under torch/safe alone"
      (check-suite-does-not-refactor
       (program '(require torch/safe)
                '(let ([t (tensor (list 1.0 2.0))]) (mul t 2.0)))))

    (test-case "L9: mul becomes * under torch/safe and torch/operators"
      (check-suite-refactors
       (program '(require torch/operators torch/safe)
                '(let ([t (tensor (list 1.0 2.0))]) (mul t 2.0)))
       (program '(require torch/operators torch/safe)
                '(let ([t (tensor (list 1.0 2.0))]) (* t 2.0)))))

    (test-case "ge stays where >= is racket/base's"
      (check-suite-does-not-refactor
       (program '(require (only-in torch ge tensor))
                '(ge (tensor (list 1 2 3)) 2))))

    (test-case "a ge that is not torch's stays"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(define (ge a b) (>= a b))
                '(ge 2 1)))))

  (parameterize ([current-suite-under-test rktorch-rules])
    (test-case "tensor-device and tensor-dtype become device and dtype"
      (check-suite-refactors
       (program '(require torch)
                '(let ([t (tensor (list 1 2))])
                   (list (tensor-device t) (tensor-dtype t))))
       (program '(require torch)
                '(let ([t (tensor (list 1 2))])
                   (list (device t) (dtype t))))))

    (test-case "a long getter passed as a value becomes the short one"
      (check-suite-refactors
       (program '(require torch)
                '(map tensor-dtype (list (tensor (list 1 2)))))
       (program '(require torch)
                '(map dtype (list (tensor (list 1 2)))))))

    (test-case "a long getter passed as a keyword argument becomes the short one"
      (check-suite-refactors
       (program '(require torch)
                '(sort (list (tensor (list 1.0))) symbol<? #:key tensor-dtype))
       (program '(require torch)
                '(sort (list (tensor (list 1.0))) symbol<? #:key dtype))))

    (test-case "a long getter bound by define becomes the short one"
      (check-suite-refactors
       (program '(require torch) '(define get tensor-dtype))
       (program '(require torch) '(define get dtype))))

    (test-case "a long getter bound by let becomes the short one"
      (check-suite-refactors
       (program '(require torch) '(let ([get tensor-dtype]) get))
       (program '(require torch) '(let ([get dtype]) get))))

    (test-case "a getter call keeps the comment inside it"
      (check-suite-refactors
       (code-block (string-append "#lang racket/base\n"
                                  "(require torch)\n"
                                  "(tensor-dtype ; the tensor\n"
                                  " (tensor (list 1.0)))\n"))
       (code-block (string-append "#lang racket/base\n"
                                  "(require torch)\n"
                                  "(dtype ; the tensor\n"
                                  " (tensor (list 1.0)))\n"))))

    (test-case "a long getter as a ~> step becomes the short one"
      (check-suite-refactors
       (program '(require torch) '(~> (tensor (list 1.0)) tensor-device))
       (program '(require torch) '(~> (tensor (list 1.0)) device))))

    (test-case "a long getter call as a ~>> step becomes the short one"
      (check-suite-refactors
       (program '(require torch)
                '(~>> (tensor (list 1.0)) (tensor-dtype) (list 1)))
       (program '(require torch)
                '(~>> (tensor (list 1.0)) (dtype) (list 1)))))

    (test-case "tensor-device stays where device names a local"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(define (place xs)
                   (define device (tensor-device xs))
                   device))))

    (test-case "tensor-dtype stays where dtype is not imported"
      (check-suite-does-not-refactor
       (program '(require (only-in torch tensor tensor-dtype))
                '(tensor-dtype (tensor (list 1 2))))))

    (test-case "a tensor-dtype that is not torch's stays"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(define (tensor-dtype t) 'float32)
                '(tensor-dtype 1))))

    (test-case "a renamed import of tensor-dtype stays"
      (check-suite-does-not-refactor
       (program '(require (rename-in torch [tensor-dtype long-dtype]))
                '(long-dtype (tensor (list 1 2))))))

    (test-case "a require naming both getters stays"
      (check-suite-does-not-refactor
       (program '(require (only-in torch dtype tensor tensor-dtype))
                '(dtype (tensor (list 1 2))))))

    (test-case "a contract-out export of tensor-device stays"
      (check-suite-does-not-refactor
       (program '(require racket/contract/base torch)
                '(provide (contract-out [tensor-device any/c])))))

    (test-case "a plain export of tensor-dtype stays"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(provide tensor-dtype))))

    (test-case "a quoted tensor-dtype stays"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(list 'tensor-dtype (quote tensor-device)))))

    (test-case "a getter written inside a quasiquote stays"
      (check-suite-does-not-refactor
       (program '(require torch)
                '(define t (tensor (list 1.0)))
                '(list `(tensor-dtype ,t)))))

    (test-case "a renamed import of add stays"
      (check-suite-does-not-refactor
       (program '(require (rename-in torch [add plus]))
                '(plus (tensor (list 1.0)) 1.0)))))

  (define calls
    '((define (f . xs) (car xs))
      (define (g . xs) (car xs))
      (define (h . xs) (car xs))
      (define (k #:y [y 0] . xs) (cons y xs))))

  (define (threaded . forms)
    (apply program '(require torch) (append calls forms)))

  (parameterize ([current-suite-under-test rktorch-rules])
    (test-case "three nested calls thread from the innermost call"
      (check-suite-refactors
       (threaded '(f (g (h 1))))
       (threaded '(~> (h 1) g f))))

    (test-case "steps keep their trailing arguments"
      (check-suite-refactors
       (threaded '(f (g (h 1 2) 3) 4))
       (threaded '(~> (h 1 2) (g 3) (f 4)))))

    (test-case "a residual sum threads through its second operand"
      (check-suite-refactors
       (threaded '(lambda (x) (f (+ x (g (h x))) 2)))
       (threaded '(lambda (x) (~> (h x) g (+ x) (f 2))))))

    (test-case "a product threads through either operand"
      (check-suite-refactors
       (threaded '(list (* 2 (g (h 1))) (* (g (h 1)) 2)))
       (threaded '(list (~> (h 1) g (* 2)) (~> (h 1) g (* 2))))))

    (test-case "values and list collect peers rather than take a step"
      (check-suite-refactors
       (threaded '(values (f (g (h 1))) (list (g (h 1)) 2)))
       (threaded '(values (~> (h 1) g f) (list (g (h 1)) 2)))))

    (test-case "racket/base's + threads the same way"
      (check-suite-refactors
       (program '(require threading) '(+ 1 (add1 (abs 1))))
       (program '(require threading) '(~> (abs 1) add1 (+ 1)))))

    (test-case "a ~> starting from nested calls starts from the innermost"
      (check-suite-refactors
       (threaded '(~> (f (g (h 1)) 2) h))
       (threaded '(~> (h 1) g (f 2) h))))

    (test-case "quoted data rides along as an argument"
      (check-suite-refactors
       (threaded '(f (g (h 1) 'v)))
       (threaded '(~> (h 1) (g 'v) f))))

    (test-case "a call joining two computations starts the chain"
      (check-suite-refactors
       (threaded '(f (g (- (h 1) (h 2)))))
       (threaded '(~> (- (h 1) (h 2)) g f))))

    (test-case "a keyword call threads like any other"
      (check-suite-refactors
       (threaded '(k (g (h 1)) #:y 2))
       (threaded '(~> (h 1) g (k #:y 2)))))

    (test-case "a ~> step already takes the previous result"
      (check-suite-does-not-refactor (threaded '(~> 1 (f (g (h 2)))))))

    (test-case "a ~>> step takes it last"
      (check-suite-does-not-refactor (threaded '(~>> 1 (f (g (h 2)))))))

    (test-case "a keyword step takes it too"
      (check-suite-does-not-refactor (threaded '(~> 1 (k (g (h 2)) #:y 3)))))

    (test-case "a contracted torch step takes it too"
      (check-suite-does-not-refactor
       (threaded '(~> (tensor (list 1.0 2.0)) (reshape (g (h -1)))))))

    (test-case "a computed argument beside the chain stops it"
      (check-suite-does-not-refactor (threaded '(f (g (h 1)) (h 2)))))

    (test-case "two calls stay"
      (check-suite-does-not-refactor (threaded '(f (g 1)))))

    (test-case "an operand that runs code keeps its place"
      (check-suite-does-not-refactor (threaded '(+ (f 1) (g (h 1))))))

    (test-case "a non-commutative operator keeps its operands"
      (check-suite-does-not-refactor
       (threaded '(lambda (x) (f (- x (g (h x))))))))

    (test-case "a sum of three operands stays"
      (check-suite-does-not-refactor (threaded '(+ 1 2 (g (h 1))))))

    (test-case "a core form breaks the chain"
      (check-suite-does-not-refactor (threaded '(f (g (if (h 1) 2 3))))))

    (test-case "a with- form keeps its setting in place"
      (check-suite-refactors
       (threaded '(with-default-device (f (g (h 'cpu))) 1))
       (threaded '(with-default-device (~> (h 'cpu) g f) 1))))

    (test-case "an assertion is not a step"
      (check-suite-does-not-refactor
       (threaded '(define (check-true x) x) '(check-true (f (g 1))))))

    (test-case "without threading's ~> nothing threads"
      (check-suite-does-not-refactor
       (program '(add1 (sub1 (abs 1))))))

    (define (layers . forms) (apply program '(require torch/nn) forms))
    (define (layer-text . lines)
      (code-block (string-join `("#lang racket/base" "(require torch/nn)" ,@lines "") "\n")))

    (test-case "a field list becomes a constructor header and define-field forms"
      (check-suite-refactors
       (layers '(define-layer Residual (up scale down width absent) #:predicate residual?
                  #:contract list #:init (width #:scale [scale 0.5] . more)
                  (define hidden (* 4 width))
                  (set! up (Linear width hidden))
                  (set! down (Linear hidden width))
                  (list more) #:on-move (void up)
                  #:forward (x #:by [by scale]) (list by (down (up x)))))
       (layer-text "(define-layer (Residual width #:scale [scale 0.5] . more)"
                   "              #:contract list"
                   "              #:predicate residual?"
                   "              (define hidden (* 4 width))"
                   "              (define-field up (Linear width hidden))"
                   "              (define-field scale)"
                   "              (define-field down (Linear hidden width))"
                   "              (list more)"
                   "              (define-field width)"
                   "              (define-field absent #f)"
                   "              (define-on-move (void up))"
                   "              (define-forward (x #:by (by scale)) (list by (down (up x)))))")))

    (test-case "without #:init the fields are the arguments"
      (check-suite-refactors
       (layers '(define-layer Scaled (net #:by [by 2]) #:forward (x) (list by (net x))))
       (layer-text "(define-layer (Scaled net #:by [by 2])"
                   "              (define-field net)"
                   "              (define-field by)"
                   "              (define-forward (x) (list by (net x))))")))

    (test-case "adjacent fields become one define-field*"
      (for ([layer
             (in-list
              '((define-layer (Pair n)
                  (define-field a (Linear n n)) (define-field b (Linear n n))
                  (define-forward (x) (b (a x))))
                (define-layer (Pair n)
                  (define-field* (a (Linear n n))) (define-field b (Linear n n))
                  (define-forward (x) (b (a x))))
                (define-layer Pair (a b)
                  #:init (n) (set! a (Linear n n)) (set! b (Linear n n))
                  #:forward (x) (b (a x)))))])
        (check-suite-refactors
         (layers layer)
         (layer-text "(define-layer (Pair n)"
                     "              (define-field* [a (Linear n n)] [b (Linear n n)])"
                     "              (define-forward (x) (b (a x))))"))))

    (test-case "a layer whose rewrite could change what it stores or does stays"
      (for ([form
             (in-list
              '((define-layer Order (a b) #:init () (set! b 1) (set! a 2) #:forward (x) x)
                (define-layer Again (a) #:init (a) (set! a (list a)) #:forward (x) x)
                (define-layer Twice (a) #:init () (set! a 1) (set! a 2) #:forward (x) x)
                (define-layer Nested (a) #:init (n) (when n (set! a 1)) #:forward (x) x)
                (define-layer Early (a) #:init () (define b a) (set! a b) #:forward (x) x)
                (define-layer Itself (a) #:init () (set! a (list a)) #:forward (x) x)
                (define-layer Hides (a) #:init (list) (set! a 1) #:forward (x) (list x))
                (define-layer Local (a) #:init () (define (list) 1) (set! a 1)
                  #:forward (x) (list x))
                (define-layer PerCall (a) #:forward (x) (set! a x) a)
                (define-layer Named (a) #:reflection-name 'Other #:forward (x) x)))])
        (check-suite-does-not-refactor (layers form))))

    (test-case "fields apart, or a field that names a variable, stay as written"
      (check-suite-does-not-refactor
       (layers '(define-layer (Apart n)
                  (define-field a 1) (define m 2) (define-field b 3)
                  (define-field n) (define-field m)
                  (define-forward (x) x)))))

    (test-case "a whole racket/runtime-path becomes only-in"
      (check-suite-refactors
       (program '(require racket/runtime-path)
                '(define-runtime-path here "."))
       (program '(require (only-in racket/runtime-path #%datum define-runtime-path))
                '(define-runtime-path here "."))))

    (test-case "the other required modules keep their places"
      (check-suite-refactors
       (program '(require json racket/runtime-path racket/list)
                '(define-runtime-path here "."))
       (program #:columns 72
                '(require json
                          (only-in racket/runtime-path #%datum define-runtime-path)
                          racket/list)
                '(define-runtime-path here "."))))

    (test-case "a test submodule's require is rewritten too"
      (check-suite-refactors
       (program '(module+ test (require racket/runtime-path)))
       (program '(module+ test
                   (require (only-in racket/runtime-path #%datum define-runtime-path))))))

    (test-case "a module using another racket/runtime-path form keeps it whole"
      (check-suite-refactors
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(define-runtime-paths (a b) (values "a" "b"))
                '(ge (tensor (list 1 2 3)) 2))
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(define-runtime-paths (a b) (values "a" "b"))
                '(>= (tensor (list 1 2 3)) 2))))

    (test-case "a submodule using another racket/runtime-path form keeps it whole"
      (check-suite-refactors
       (program '(require racket/runtime-path torch)
                '(ge (tensor (list 1 2 3)) 2)
                '(module+ test (runtime-require racket/list)))
       (program '(require racket/runtime-path torch)
                '(>= (tensor (list 1 2 3)) 2)
                '(module+ test (runtime-require racket/list)))))

    (test-case "a macro template using another racket/runtime-path form keeps it whole"
      (check-suite-refactors
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(provide mk)
                '(define-syntax (mk stx)
                   (syntax-case stx ()
                     [(_ a b) (syntax (define-runtime-paths (a b) (values "a" "b")))]))
                '(define-runtime-path here ".")
                '(ge (tensor (list 1 2 3)) 2))
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(provide mk)
                '(define-syntax (mk stx)
                   (syntax-case stx ()
                     [(_ a b) (syntax (define-runtime-paths (a b) (values "a" "b")))]))
                '(define-runtime-path here ".")
                '(>= (tensor (list 1 2 3)) 2))))

    (test-case "a quoted runtime-require for syntax keeps racket/runtime-path whole"
      (check-suite-refactors
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(begin-for-syntax (define template (quote-syntax (runtime-require racket/list))))
                '(define-runtime-path here ".")
                '(ge (tensor (list 1 2 3)) 2))
       (program '(require (for-syntax racket/base) racket/runtime-path torch)
                '(begin-for-syntax (define template (quote-syntax (runtime-require racket/list))))
                '(define-runtime-path here ".")
                '(>= (tensor (list 1 2 3)) 2))))

    (test-case "a module re-exporting racket/runtime-path keeps it whole"
      (check-suite-refactors
       (program '(require racket/runtime-path torch)
                '(provide (all-from-out racket/runtime-path))
                '(ge (tensor (list 1 2 3)) 2))
       (program '(require racket/runtime-path torch)
                '(provide (all-from-out racket/runtime-path))
                '(>= (tensor (list 1 2 3)) 2))))

    (test-case "a local binding named like another racket/runtime-path form keeps it whole"
      (check-suite-refactors
       (program '(require racket/runtime-path torch)
                '(define runtime-paths 1)
                '(define-runtime-path here ".")
                '(ge (tensor (list 1 2 3)) 2))
       (program '(require racket/runtime-path torch)
                '(define runtime-paths 1)
                '(define-runtime-path here ".")
                '(>= (tensor (list 1 2 3)) 2))))

    (test-case "an only-in racket/runtime-path stays"
      (check-suite-does-not-refactor
       (program '(require (only-in racket/runtime-path #%datum define-runtime-path))
                '(define-runtime-path here "."))))))
