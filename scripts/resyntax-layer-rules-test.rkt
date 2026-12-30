#lang racket/base

(module+ test
  (require (only-in racket/port call-with-output-string)
           (only-in racket/string string-join)
           (only-in rackunit test-case)
           resyntax/test/private/rackunit
           "resyntax-layer-rules.rkt")

  (define (program layer uses #:modules [modules '(torch/nn torch/train)])
    (code-block
     (call-with-output-string
      (lambda (out)
        (displayln "#lang racket/base" out)
        (writeln `(require racket/contract/base torch ,@modules) out)
        (if (string? layer) (displayln layer out) (writeln layer out))
        (for ([use (in-list uses)])
          (writeln use out))))))

  (define outside
    '((define x 10)
      (define (first _) x)
      (define (Wrap net) (lambda (x) (net x)))
      (require threading)
      (define-syntax-rule (assign-it! a v) (set! a v))
      (define-syntax-rule (define-several a b) (define-values (a b) (values 1 2)))))

  (define (lines . text) (string-join text "\n"))

  (define (outputs build . inputs)
    `((manual-seed! 0)
      (define layer ,build)
      (define (values-of m) (for/list ([p (in-parameters m)]) (tensor->list p)))
      (writeln (list (map car (state-dict layer)) (map car (named-children layer))))
      (writeln (values-of layer))
      (writeln (list (layer ,@inputs) (layer ,@inputs)))
      (define copy (layer-copy layer))
      (with-no-grad (for ([p (in-parameters layer)]) (zero! p)))
      (writeln (list (copy ,@inputs) (layer ,@inputs)))
      (void (to layer 'float64))))

  (define (check-rewrite before after uses)
    (check-suite-refactors (program before uses) (program after uses)))

  (define (check-stays . layers)
    (for ([layer (in-list layers)])
      (check-suite-does-not-refactor (program layer outside))))

  (parameterize ([current-suite-under-test layer-rules])
    (test-case "a field list becomes a constructor header and define-field forms"
      (check-rewrite
       '(define-layer Residual (up scale down width absent) #:predicate residual?
          #:contract (->* [any/c] [#:scale any/c] #:rest any/c any/c)
          #:init (width #:scale [scale 0.5] . more)
          (define hidden (* 4 width))
          (set! up (Linear width hidden))
          (set! down (Linear hidden width))
          (list more) #:on-move (writeln (list 'moved width absent))
          #:forward (x #:by [by scale]) (list by absent (tensor->list (down (relu (up x))))))
       (lines "(define-layer (Residual width #:scale [scale 0.5] . more)"
              "              #:contract (->* (any/c) (#:scale any/c) #:rest any/c any/c)"
              "              #:predicate residual?"
              "              (define hidden (* 4 width))"
              "              (define-field up (Linear width hidden))"
              "              (define-field scale)"
              "              (define-field down (Linear hidden width))"
              "              (list more)"
              "              (define-field width)"
              "              (define-field absent #f)"
              "              (define-on-move (writeln (list (quote moved) width absent)))"
              "              (define-forward (x #:by (by scale))"
              "                              (list by absent (tensor->list (down (relu (up x)))))))")
       (outputs '(Residual 2) '(ones 1 2))))

    (test-case "without #:init the fields are the arguments"
      (check-rewrite
       '(define-layer Scaled (net #:by [by 2]) #:forward (x) (tensor->list (* by (net x))))
       (lines "(define-layer (Scaled net #:by [by 2])"
              "              (define-field net)"
              "              (define-field by)"
              "              (define-forward (x) (tensor->list (* by (net x)))))")
       (outputs '(Scaled (Linear 1 1) #:by 3) '(ones 1 1))))

    (test-case "adjacent fields become one define-field*"
      (for ([layer
             (in-list
              '((define-layer (Pair n)
                  (define-field a (Linear n n)) (define-field b (Linear n n))
                  (define-forward (x) (tensor->list (b (a x)))))
                (define-layer (Pair n)
                  (define-field* (a (Linear n n))) (define-field b (Linear n n))
                  (define-forward (x) (tensor->list (b (a x)))))
                (define-layer Pair (a b)
                  #:init (n) (set! a (Linear n n)) (set! b (Linear n n))
                  #:forward (x) (tensor->list (b (a x))))))])
        (check-rewrite
         layer
         (lines "(define-layer (Pair n)"
                "              (define-field* [a (Linear n n)] [b (Linear n n)])"
                "              (define-forward (x) (tensor->list (b (a x)))))")
         (outputs '(Pair 2) '(ones 1 2)))))

    (test-case "a value may be a procedure that no field or argument is behind"
      (check-rewrite
       '(define-layer Acting (act depth) #:init (#:act [given #f])
          (define (twice n) (* 2 n))
          (set! act (or given relu))
          (set! depth (length (list 1 2)))
          #:forward (x) (define (run h) (act h))
          (for/fold ([h x]) ([_ (in-range depth)]) (run h)))
       (lines "(define-layer (Acting #:act [given #f])"
              "              (define (twice n)"
              "                (* 2 n))"
              "              (define-field* [act (or given relu)] [depth (length (list 1 2))])"
              "              (define-forward (x)"
              "                              (define (run h)"
              "                                (act h))"
              "                              (for/fold ([h x]) ([_ (in-range depth)])"
              "                                (run h))))")
       '((writeln ((Acting #:act abs) -3)))))

    (test-case "a forward may thread a field through steps that apply procedures"
      (check-rewrite
       '(define-layer Threaded (fc) #:init (n) (set! fc (Linear n n))
          #:forward (x) (define (run h) (~> h fc relu))
          (~> x run (reshape 1 4) (+ (length (parameters fc)))))
       (lines "(define-layer (Threaded n)"
              "              (define-field fc (Linear n n))"
              "              (define-forward (x)"
              "                              (define (run h)"
              "                                (~> h fc relu))"
              "                              (~> x run (reshape 1 4) (+ (length (parameters fc))))))")
       '((require threading) (writeln (shape ((Threaded 2) (ones 2 2)))))))

    (test-case "a value may be a definition that holds no procedure"
      (check-rewrite
       '(define-layer Named (fc) #:init (n) (define out (Linear n n)) (set! fc out)
          #:forward (x) (tensor->list (fc x)))
       (lines "(define-layer (Named n)"
              "              (define out (Linear n n))"
              "              (define-field fc out)"
              "              (define-forward (x) (tensor->list (fc x))))")
       (outputs '(Named 2) '(ones 1 2))))

    (test-case "a trainer's field list becomes a constructor header and define-field forms"
      (check-rewrite
       '(define-trainer Tuned (net lr steps) #:predicate tuned? #:automatic-optimization? #t
          #:contract (->* [any/c] [#:lr any/c] any/c)
          (define-hparams lr)
          (define-init (width #:lr [lr 0.5]) (set! net (Linear width 1)) (set! steps 0))
          (define-hook (on-train-batch-end _loss _extra . _batch) (set! steps (add1 steps)))
          (define-forward () (list lr steps))
          (define-optimizers (sgd (parameters net) #:lr lr))
          (define-training-step (x y) (mse-loss (net x) y)))
       (lines
        "(define-trainer (Tuned width #:lr [lr 0.5])"
        "                #:predicate tuned?"
        "                #:automatic-optimization? #t"
        "                #:contract (->* (any/c) (#:lr any/c) any/c)"
        "                (define-field net (Linear width 1))"
        "                (define-field lr)"
        "                (define-field steps 0)"
        "                (define-hparams lr)"
        "                (define-hook (on-train-batch-end _loss _extra . _batch) (set! steps (add1 steps)))"
        "                (define-forward () (list lr steps))"
        "                (define-optimizers (sgd (parameters net) #:lr lr))"
        "                (define-training-step (x y) (mse-loss (net x) y)))")
       '((define tuned (Tuned 1 #:lr 0.25))
         (require (only-in torch/data/loader dataloader tensor-dataset))
         (define data (tensor '((1.0) (2.0))))
         (void (fit tuned (dataloader (tensor-dataset data data)) #:max-epochs 2 #:logger #f))
         (writeln (list (tuned) (trainer-hparams tuned) (map car (state-dict tuned)))))))

    (test-case "a callback's field list becomes a constructor header and define-field forms"
      (check-rewrite
       '(define-callback counting (every #:from [seen 0])
          (define-hook (on-fit-start) (set! seen (+ seen every)))
          (define-reader (seen) seen))
       (lines "(define-callback (counting every #:from [seen 0])"
              "                 (define-field every)"
              "                 (define-field seen)"
              "                 (define-hook (on-fit-start) (set! seen (+ seen every)))"
              "                 (define-reader (seen) seen))")
       '((writeln (counting-seen (counting 2 #:from 3))))))

    (test-case "a trainer or callback whose constructor or later names do not carry over stays"
      (check-stays
       '(define-trainer Order (a b) (define-init () (set! b 1) (set! a 2)))
       '(define-trainer Again (a) (define-init (a) (set! a (list a))))
       '(define-trainer Closure (net step)
          (define-init () (set! net (Linear 1 1)) (set! step (lambda (x) (net x))))
          (define-training-step (x) (step x)))
       '(define-trainer Argument (step) (define-init (net) (set! step (lambda (x) (net x)))))
       '(define-trainer Hides (a) (define-init (list) (set! a 1)) (define-forward (x) (list x)))
       '(define-trainer Outside (a) (define-init (x) (set! a x)) (define-forward (y) (+ x y)))
       '(define-callback outside (a) (define-init (x) (set! a x))
          (define-hook (on-fit-start) (void (+ x a))))
       '(define-callback reading (a) (define-init (x) (set! a 1)) (define-reader (x) x))
       '(define-callback macro (a) (define-init () (assign-it! a 1)))))

    (test-case "a definer is known by its binding, not by its name"
      (define own
        '((define-syntax-rule (define-trainer name (field ...) form ...) (define name '(field ...)))
          (writeln Mine)))
      (check-suite-does-not-refactor (program '(define-trainer Mine (a b)) own))
      (define renamed '((only-in torch/train define-field [define-trainer trainer])))
      (check-suite-refactors
       (program '(trainer Mine (a)) '((writeln (Mine 1))) #:modules renamed)
       (program '(trainer (Mine a) (define-field a)) '((writeln (Mine 1))) #:modules renamed)))

    (test-case "a module that does not import define-field is not told to write it"
      (check-suite-does-not-refactor
       (program '(define-trainer Mine (a)) '((writeln (Mine 1)))
                #:modules '((only-in torch/train define-trainer)))))

    (test-case "fields apart, or a field that names a variable, stay as written"
      (check-stays
       '(define-layer (Apart n)
          (define-field a 1) (define m 2) (define-field b 3)
          (define-field n) (define-field m)
          (define-forward (x) x))))

    (test-case "the constructor's order, names and assignments must carry over"
      (check-stays
       '(define-layer Order (a b) #:init () (set! b 1) (set! a 2) #:forward (x) x)
       '(define-layer Again (a) #:init (a) (set! a (list a)) #:forward (x) x)
       '(define-layer Twice (a) #:init () (set! a 1) (set! a 2) #:forward (x) x)
       '(define-layer Nested (a) #:init (n) (when n (set! a 1)) #:forward (x) x)
       '(define-layer Early (a) #:init () (define b a) (set! a b) #:forward (x) x)
       '(define-layer Itself (a) #:init () (set! a (list a)) #:forward (x) x)
       '(define-layer Hides (a) #:init (list) (set! a 1) #:forward (x) (list x))
       '(define-layer Local (a) #:init () (define (list) 1) (set! a 1) #:forward (x) (list x))
       '(define-layer Named (a) #:reflection-name 'Other #:forward (x) x)))

    (test-case "a field computed from another field, or from a procedure over one, stays"
      (check-stays
       '(define-layer Wrapped (step) #:init (net) (set! step (Wrap net)) #:forward (x) (step x))
       '(define-layer Closure (net step) #:init () (set! net (Linear 1 1))
          (set! step (lambda (x) (net x))) #:forward (x) (step x))
       '(define-layer Chosen (net k) #:init () (set! net (Linear 1 1))
          (set! k (if (= 2 (length (parameters net))) relu sin)) #:forward (x) (k (net x)))
       '(define-layer Through (net step) #:init () (set! net (Linear 1 1))
          (define (run x) (net x))
          (set! step run) #:forward (x) (step x))
       '(define-layer Argument (step) #:init (net)
          (set! step (lambda (x) (net x))) #:forward (x) (step x))
       '(define-layer Named (run) #:init (base) (define (go x) (base x))
          (set! run go) #:forward (x) (run x))
       '(define-layer Renamed (run) #:init (base) (define go (lambda (x) (base x))) (define to go)
          (set! run (or to relu)) #:forward (x) (run x))
       '(define-layer Destructured (run) #:init (base)
          (define-values (go) (lambda (x) (base x)))
          (set! run go) #:forward (x) (run x))
       '(define-layer Replaced (run) #:init (base act)
          (when base (set! act (lambda (x) (base x))))
          (set! run act) #:forward (x) (run x))
       '(define-layer Tested (k) #:init (net)
          (set! k (if (layer? net) relu sin)) #:forward (x) (k x))))

    (test-case "a later body that may assign a field stays"
      (check-stays
       '(define-layer PerCall (a) #:forward (x) (set! a x) a)
       '(define-layer Several (a b) #:forward (x) (set!-values (a b) (values b a)) (list a b))
       '(define-layer InMacro (a) #:forward (x) (assign-it! a x) a)
       '(define-layer Deep (a) #:forward (x) (let ([y x]) (when y (assign-it! a y))) a)
       '(define-layer Threaded (a) #:forward (x) (~> a (assign-it! x)) a)
       '(define-layer ThreadedTwice (a) #:forward (x) (~> a (~> (assign-it! x))) a)
       '(define-layer Unparenthesized (a) #:forward (x) (define-syntax-rule (clear! v) (set! v #f))
          (~> a clear!) a)
       '(define-layer Last (a) #:forward (x) (~>> a (assign-it! x)) a)
       '(define-layer Guarded (a) #:forward (x) (and~> a (assign-it! x)) a)
       '(define-layer OnMove (a) #:on-move (set! a #f) #:forward (x) (list a x))
       '(define-layer MacroOnMove (a) #:on-move (assign-it! a #f) #:forward (x) (list a x))))

    (test-case "a name the later bodies take from outside must not be captured"
      (check-stays
       '(define-layer Default (a) #:init (x) (set! a 1) #:forward (#:x [x x]) (list a x))
       '(define-layer Moving (a) #:init (list) (set! a 1) #:on-move (list a) #:forward (x) x)
       '(define-layer Required (a) #:init () (local-require racket/list) (set! a 1)
          #:forward (x) (first x))
       '(define-layer Unknown (a) #:init () (define-several b c) (set! a 1) #:forward (x) (list x))
       '(define-layer Grouped (a) #:init () (begin (define b 1)) (set! a 1) #:forward (x) x)))))
