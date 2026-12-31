#lang racket/base

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre expr))
           (only-in racket/file make-temporary-file)
           (only-in racket/contract/base ->)
           (only-in racket/contract/region define/contract)
           (only-in racket/function const)
           (only-in racket/match match-define)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           "../main.rkt"
           "../nn.rkt")

  (define (names m) (map car (state-dict m)))

  (define (seeded build)
    (manual-seed! 0)
    (build))

  (define (values-of m)
    (for/list ([p (in-parameters m)]) (tensor->list p)))

  (define (zeroed! m)
    (with-no-grad (for ([p (in-parameters m)]) (zero! p)))
    m)

  (define-layer (Forgot net) (define-forward (x) (net x)))

  (define-layer (Moves net)
    (define-on-move (void net))
    (define-forward (x) x))

  (define-layer (Closed)
    (define-field net (Linear 1 1))
    (define step (compose1 net relu))
    (define-forward (x) (step x)))

  (define-layer (Method)
    (define-field net (Linear 2 2))
    (define (step x) (relu (net x)))
    (define-forward (x) (step x)))

  (define-layer (Hidden t)
    (define held (list t))
    (define-forward (x) ((car held) x)))

  (define-layer (Loops widths)
    (define-field* [stem (Linear 2 2)]
                   [sizes (for/list ([w widths]) (* w (length (parameters stem))))])
    (define-forward (x) sizes))

  (test-case "L5: a variable the forward uses may not hold an undeclared layer, parameter or buffer"
    (for ([held (in-list (list (Linear 1 1) (Parameter (ones 1)) (Buffer (ones 1))
                               (children-by-index (list (Linear 1 1)))
                               (parameters-by-key (list (cons "p" (Parameter (ones 1)))))))])
      (check-exn #rx"^Forgot: .*define-forward.*declare it with define-field\n  variable: 'net"
                 (lambda () (Forgot held))))
    (check-exn #rx"^Moves: .*define-on-move.*\n  variable: 'net" (lambda () (Moves (Linear 1 1))))
    (check-equal? ((Forgot add1) 1) 2)
    (check-equal? (tensor->list ((Forgot (const (ones 1))) 1)) '(1.0)))

  (test-case "L5: a procedure made in the constructor may not use a registered field"
    (check-exn #rx"^Closed: .*\n  procedure: 'step\n  field: 'net" (lambda () (Closed))))

  (test-case "L5: a field may not hold such a procedure either"
    (define-layer (InField)
      (define-field* [net (Linear 1 1)]
                     [act (lambda (x) (net x))])
      (define-forward (x) (act x)))
    (check-exn #rx"^InField: .*\n  procedure: 'act\n  field: 'net" InField))

  (test-case "L5: the procedure is found when set!, or another procedure or function, brings it"
    (define-layer (Assigned)
      (define-field net (Linear 1 1))
      (define step #f)
      (set! step (lambda (x) (net x)))
      (define-forward (x) (step x)))
    (define-layer (Through)
      (define-field net (Linear 1 1))
      (define inner (lambda (x) (net x)))
      (define outer (compose1 inner relu))
      (define-forward (x) (outer x)))
    (define-layer (Private)
      (define-field net (Linear 1 1))
      (define (inner x) (net x))
      (define outer (compose1 inner relu))
      (define-forward (x) (outer x)))
    (for ([(build name) (in-parallel (list Assigned Through Private) '(step outer outer))])
      (check-exn (regexp (format "procedure: '~a\n  field: 'net" name)) build)))

  (test-case "L5: a procedure that uses an undeclared layer hides it from the parameters"
    (define-layer (Hiding other)
      (define step (lambda (x) (other x)))
      (define-forward (x) (step x)))
    (check-exn #rx"^Hiding: .*declare it with define-field\n  variable: 'other"
               (lambda () (Hiding (Linear 1 1))))
    (check-equal? ((Hiding add1) 1) 2))

  (define-syntax-parse-rule (check-refused procedure field form:expr ...)
    (let ()
      (define-layer (Refused) form ...)
      (check-exn (regexp (format (string-append "^Refused: a procedure made in the constructor "
                                                ".*\n  procedure: '~a\n  field: '~a")
                                 'procedure 'field))
                 Refused)))

  (test-case "L5: a procedure made in the constructor may not assign a field"
    (check-refused bump! count
      (define-field count 0)
      (define bump! (lambda () (set! count (add1 count))))
      (define-forward () (bump!) count))
    (check-refused bump! count
      (define-field count 0)
      (define/contract (bump!) (-> void?) (set! count (add1 count)))
      (define-forward () (bump!) count))
    (check-refused cb count
      (define-field count 0)
      (define (bump!) (set! count (add1 count)))
      (define-field cb bump!)
      (define-forward () (cb) count))
    (check-refused bump! count
      (define-field count 0)
      (define (bump!) (set! count (add1 count)))
      (define-field bump!)
      (define-forward () (bump!) count))
    (check-refused twice count
      (define-field count 0)
      (define (bump!) (set! count (add1 count)))
      (define once (lambda () (bump!)))
      (define twice (lambda () (once) (once)))
      (define-forward () (twice) count)))

  (test-case "L5: a procedure made in the constructor may not read a field assigned later"
    (check-refused get count
      (define-field count 0)
      (define get (lambda () count))
      (define-forward () (set! count (add1 count)) (get)))
    (check-refused get count
      (define-field count 0)
      (define (bump!) (set! count (add1 count)))
      (define get (lambda () count))
      (define-forward () (bump!) (get)))
    (check-refused get count
      (define-field count 0)
      (define get (lambda () count))
      (define-on-move (set! count 0))
      (define-forward () (get))))

  (define ((plus start) x) (+ start x))

  (test-case "L5: a procedure made in the constructor may not read a mutable container"
    (define-layer (InField held)
      (define-field kept held)
      (define run (lambda () kept))
      (define-forward () (run)))
    (define-layer (InVariable kept)
      (define-field run (lambda () kept))
      (define-forward () (run)))
    (for* ([held (in-list (list (box 0) (vector 0) (make-hash) (mcons 1 2)
                                (list 1 (vector-immutable (hash 'a (box-immutable (box 0)))))))]
           [build (in-list (list InField InVariable))])
      (check-exn #rx"a mutable container.*\n  procedure: 'run\n  variable: 'kept"
                 (lambda () (build held))))
    (define-layer (Through)
      (define count (box 0))
      (define (bump!) (set-box! count (add1 (unbox count))))
      (define once (lambda () (bump!)))
      (define twice (lambda () (once) (once)))
      (define-forward () (twice) (unbox count)))
    (check-exn #rx"procedure: 'twice\n  variable: 'count" Through))

  (test-case "L5: a body function may, and each copy has its own"
    (define-layer (Counter)
      (define-field count (box 0))
      (define seen (make-hash))
      (define (bump!)
        (set-box! count (add1 (unbox count)))
        (hash-set! seen (unbox count) #t))
      (define-forward () (bump!) (list (unbox count) (hash-count seen))))
    (define m (Counter))
    (check-equal? (m) '(1 1))
    (define copy (layer-copy m))
    (check-equal? (list (copy) (copy) (m)) '((2 2) (3 3) (2 2))))

  (test-case "L5: a procedure made in the constructor may read values that hold no mutable container"
    (define hole (make-placeholder #f))
    (placeholder-set! hole (cons 1 hole))
    (for ([held (in-list (list 3 (format "~a" 'text) (bytes 1) 'a '(1 (2)) '#(1 2) '#&1
                               (hash 'a '(1)) (-> void?) list
                               (make-reader-graph hole)))])
      (define-layer (Reading)
        (define read (lambda () held))
        (define kept held)
        (define-field kept-read (lambda () kept))
        (define-forward () (list (read) (kept-read))))
      (define m (Reading))
      (check-eq? (car (m)) held)
      (check-eq? (cadr (m)) held)))

  (test-case "L5: a mutable container may be read while building, or by a procedure no forward uses"
    (define-layer (Building)
      (define made (box 0))
      (define next! (lambda () (set-box! made (add1 (unbox made))) (unbox made)))
      (define a (plus (next!)))
      (define b (plus (unbox made)))
      (define-forward () (list (a 0) (b 1))))
    (check-equal? ((Building)) '(1 2)))

  (test-case "L5: a call in the constructor may read or assign a plain field"
    (define-layer (Annealed)
      (define-field temperature 1.0)
      (define anneal (plus temperature))
      (define-forward (x) (set! temperature (anneal x)) temperature))
    (define annealed (Annealed))
    (check-equal? (list (annealed 1) (annealed 1)) '(2.0 2.0))
    (define-layer (Scheduled)
      (define-field* [rate 1/2]
                     [next (let ([start rate]) (lambda (n) (/ start n)))])
      (define-forward (n) (set! rate (next n)) rate))
    (define scheduled (Scheduled))
    (check-equal? (list (scheduled 2) (scheduled 2)) '(1/4 1/4))
    (define-layer (Best)
      (define-field best 1)
      (define better? (if (> best 0) < >))
      (define-forward (x) (when (better? x best) (set! best x)) best))
    (check-equal? ((Best) -3) -3)
    (define-layer (Counted)
      (define-field made 0)
      (define (next! #:by [by 1]) (set! made (+ made by)) made)
      (define a (plus (next!)))
      (define b (plus (next! #:by 2)))
      (define-forward () (next!) (list (a 0) (b 0) made)))
    (check-equal? ((Counted)) '(1 3 4))
    (define-layer (Looped)
      (define-field step 2)
      (define total (plus (for/sum ([i (in-range 3)]) (* i step))))
      (define-forward (x) (set! step x) (total 0)))
    (check-equal? ((Looped) 5) 6))

  (test-case "L5: what a call in the constructor returns may still not use a field later"
    (check-refused get count
      (define-field count 0)
      (define (make-get) (lambda () count))
      (define get (make-get))
      (define-forward () (set! count 1) (get)))
    (check-refused get count
      (define-field count 0)
      (define ((getter _) _again) count)
      (define get (getter 1))
      (define-forward () (set! count 1) (get 2)))
    (check-refused bump! count
      (define-field count 0)
      (define make-bump! (lambda () (lambda () (set! count (add1 count)))))
      (define bump! (make-bump!))
      (define-forward () (bump!) count))
    (check-refused get count
      (define-field count 0)
      (define get (case-lambda [() count] [(x) x]))
      (define-forward () (set! count 1) (get))))

  (test-case "L5: a body function declared as a field is told to drop the define-field"
    (define-layer (Declared)
      (define-field net (Linear 1 1))
      (define (f x) (net x))
      (define-field f)
      (define-forward (x) (f x)))
    (check-exn #rx"drop \\(define-field f\\).*\n  procedure: 'f\n  field: 'net" Declared)
    (check-exn (lambda (e) (not (regexp-match? #rx"write it as" (exn-message e)))) Declared))

  (test-case "L5: a procedure may read a field that nothing assigns, and assign one while building"
    (define-layer (Reading)
      (define-field count 0)
      (define fill! (lambda (n) (set! count n)))
      (fill! 3)
      (define get (lambda () count))
      (define-forward () (get)))
    (check-equal? ((Reading)) 3))

  (test-case "L5: the refusal says what to do when only the choice depends on the field"
    (define-layer (Chosen)
      (define-field net (Linear 1 1))
      (define act (if (null? (parameters net)) sin cos))
      (define-forward () (act 0)))
    (check-exn #rx"if only the choice of procedure depends on the field, compute that part in its own definition first"
               Chosen)
    (define-layer (Following)
      (define-field net (Linear 1 1))
      (define bare? (null? (parameters net)))
      (define act (if bare? sin cos))
      (define-forward () (act 0)))
    (check-equal? ((Following)) 1))

  (test-case "L5: a variable may hold what a field registers through its children"
    (define-layer (Tied width)
      (define-field embedding (Linear width width #:bias? #f))
      (define weight (~> embedding parameters car))
      (define-forward (x) (list (embedding x) (@ x (transpose weight 0 1)))))
    (define-layer (Tap body)
      (define-field body)
      (define first-layer (child-ref body "0"))
      (define-forward (x) (list (body x) (first-layer x))))
    (define-layer (Listed first-layer last-layer)
      (define-field steps (children-by-index (list first-layer last-layer)))
      (match-define (list _ last-bias) (~> last-layer (child-ref "0") parameters))
      (define-forward (x) (list (last-layer x) (* x last-bias))))
    (define x (ones 1 1))
    (for ([m (in-list (list (Tied 1)
                            (~> (Linear 1 1) Sequential Tap)
                            (Listed (Linear 1 1) (Sequential (Linear 1 1)))))])
      (define copy (layer-copy m))
      (check-equal? (names copy) (names m))
      (zeroed! copy)
      (check-equal? (map tensor->list (copy x)) '((0.0) (0.0)))
      (check-not-equal? (map tensor->list (m x)) '((0.0) (0.0)))))

  (struct Knot ([children #:mutable])
    #:methods gen:layer
    [(define (layer-forward _self . _inputs) #f)
     (define (layer-named-children self) (Knot-children self))])

  (test-case "L5: the search through the fields' children ends when they form a cycle"
    (define net (Linear 1 1))
    (define knot (Knot '()))
    (set-Knot-children! knot (list (cons "self" knot) (cons "net" net)))
    (define-layer (Around knot held)
      (define-field knot)
      (define-forward (x) (held x)))
    (check-equal? (~> (ones 1 1) ((Around knot net)) shape) '(1 1))
    (check-exn #rx"^Around: .*\n  variable: 'held" (lambda () (Around knot (Linear 1 1)))))

  (test-case "L5: a private method runs the children of the copy it is called on"
    (define m (Method))
    (define copy (layer-copy m))
    (define before (~> (ones 1 2) copy tensor->list))
    (zeroed! m)
    (check-equal? (tensor->list (copy (ones 1 2))) before))

  (test-case "L5: a layer in a list is not looked for, as in PyTorch"
    (check-equal? (parameters (Hidden (Linear 1 1))) '()))

  (test-case "L5: a loop over a field is not a closure"
    (check-equal? ((Loops '(1 2)) 0) '(2 4)))

  (test-case "L5: a layer that a field registers may also be reached through a variable"
    (define-layer (Shared net)
      (define-field kept net)
      (define-forward (x) (list (net x) (kept x))))
    (define m (Shared (Linear 1 1)))
    (check-equal? (names m) '("kept.weight" "kept.bias"))
    (define copy (layer-copy m))
    (zeroed! m)
    (match-define (list through-variable through-field) (copy (ones 1 1)))
    (check-equal? (tensor->list through-variable) (tensor->list through-field))
    (check-equal? (length (parameters copy)) 2))

  (test-case "L6: a constructor variable the forward uses is not registered"
    (define-layer (Scaled width scale)
      (define offsets (list scale width))
      (define-field net (Linear width width))
      (define-forward (x) (list scale offsets (net x))))
    (define m (Scaled 2 0.5))
    (check-equal? (names m) '("net.weight" "net.bias"))
    (check-equal? (map car (named-children m)) '("net"))
    (check-equal? (length (parameters m)) 2)
    (check-equal? (buffers m) '()))

  (test-case "L6: two instances do not share captured values"
    (define-layer (Holding n)
      (define kept (box n))
      (define-forward (by)
        (set-box! kept (+ by (unbox kept)))
        (list n (unbox kept))))
    (define a (Holding 1))
    (define b (Holding 10))
    (check-equal? (a 1) '(1 2))
    (check-equal? (b 1) '(10 11))
    (check-equal? (a 1) '(1 3))
    (define copy (layer-copy a))
    (check-equal? (copy 1) '(1 4))
    (check-equal? (a 1) '(1 4)))

  (test-case "L6: a forward inside a function sees later assignments to that function's variables"
    (define (make start)
      (define seen start)
      (define-layer (Inside n) (define-forward () (list seen n)))
      (define m (Inside 1))
      (define before (m))
      (set! seen 'later)
      (list before (m) ((layer-copy m))))
    (check-equal? (make 'first) '((first 1) (later 1) (later 1))))

  (test-case "L6: a captured list of registered parameters is the copy's own in a copy"
    (define-layer (Weighed)
      (define-field net (Linear 2 2))
      (define weights (parameters net))
      (define-forward () weights))
    (define m (Weighed))
    (check-true (andmap eq? (m) (parameters m)))
    (define copy (layer-copy m))
    (check-true (andmap eq? (copy) (parameters copy)))
    (check-false (ormap (lambda (p) (memq p (parameters m))) (copy))))

  (test-case "L6: layer-rebuild gives a captured layer and its field one replacement"
    (define-layer (Aliased net)
      (define ps (parameters net))
      (define-field kept net)
      (define-forward () (list net kept ps)))
    (define rebuilt
      (layer-rebuild (Aliased (Linear 1 1))
                     (lambda (_name _child) (Linear 1 1))
                     (lambda (t) (~> (shape t) ones Parameter))))
    (match-define (list through-variable through-field _) (rebuilt))
    (check-eq? through-variable through-field)
    (check-eq? through-field (child-ref rebuilt "kept"))
    (check-equal? (map car (named-children rebuilt)) '("kept")))

  (test-case "L6: a tensor used only in the constructor is collected"
    (define seen #f)
    (define-layer (Sampled)
      (define sample (ones 4 4))
      (set! seen (make-weak-box sample))
      (define-field size (length (shape sample)))
      (define-forward () size))
    (define m (Sampled))
    (for ([_ (in-range 20)] #:when (weak-box-value seen))
      (collect-garbage)
      (sleep 0.01))
    (check-false (weak-box-value seen))
    (check-equal? (m) 2))

  (define-layer (Singly width)
    (define-field down (Linear width 2))
    (define middle (~> down parameters car shape car))
    (define-field up (Linear 2 middle))
    (define-forward (x) (~> x down relu up (* scale)))
    (define-field scale (Buffer (randn 2))))

  (define-layer (Grouped width)
    (define-field* [down (Linear width 2)]
                   [up (Linear 2 (~> down parameters car shape car))]
                   [scale (Buffer (randn 2))])
    (define-forward (x) (~> x down relu up (* scale))))

  (define-layer (Mixed width)
    (define-field* [down (Linear width 2)]
                   [up (Linear 2 (~> down parameters car shape car))])
    (define-forward (x) (~> x down relu up (* scale)))
    (define-field scale (Buffer (randn 2))))

  (test-case "L13: grouping fields changes nothing"
    (define x (randn 3 4))
    (define single (seeded (lambda () (Singly 4))))
    (for ([build (in-list (list Grouped Mixed))])
      (define grouped (seeded (lambda () (build 4))))
      (check-equal? (names grouped) (names single))
      (check-equal? (values-of grouped) (values-of single))
      (check-equal? (tensor->list (grouped x)) (tensor->list (single x)))))

  (define-layer DrawnLastOld (query out)
    #:init (width)
    (set! out (Linear width width))
    (set! query (Linear width width))
    #:forward (x)
    (out (query x)))

  (define-layer (DrawnLast width)
    (define out (Linear width width))
    (define-field query (Linear width width))
    (define-field out)
    (define-forward (x) (out (query x))))

  (test-case "L9: (define-field out) registers later than it draws"
    (define old (seeded (lambda () (DrawnLastOld 2))))
    (define new (seeded (lambda () (DrawnLast 2))))
    (check-equal? (names new) '("query.weight" "query.bias" "out.weight" "out.bias"))
    (check-equal? (names new) (names old))
    (check-equal? (values-of new) (values-of old))
    (define x (ones 1 2))
    (check-equal? (tensor->list (new x)) (tensor->list (old x)))
    (define path (make-temporary-file "drawn-last-~a.safetensors"))
    (save-state! old path)
    (load-state! new path)
    (delete-file path))

  (test-case "an argument that becomes a field keeps what set! left in it"
    (define-layer (Normed norm)
      (set! norm (or norm (LayerNorm 2)))
      (define-field norm)
      (define-forward (x) (norm x)))
    (check-equal? (names (Normed #f)) '("norm.weight" "norm.bias"))
    (define given (Linear 2 2))
    (check-eq? (child-ref (Normed given) "norm") given))

  (test-case "constructor code runs once, in order, and a copy does not repeat it"
    (define log '())
    (define (note! x) (set! log (cons x log)))
    (define-layer (Noisy width)
      (note! 'first)
      (define-field up (begin (note! 'up) (Linear width width)))
      (~> (parameters up) length note!)
      (begin (note! 'grouped) (note! 'effects))
      (define-forward (x) (note! 'forward) (up x)))
    (define m (Noisy 2))
    (check-equal? (reverse log) '(first up 2 grouped effects))
    (void (layer-copy m))
    (check-equal? (length log) 5)))
