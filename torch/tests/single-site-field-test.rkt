#lang racket/base

(module+ test
  (require (only-in racket/file make-temporary-file)
           (only-in racket/function const)
           rackunit
           "../main.rkt"
           "../nn.rkt")

  (define (names m) (map car (state-dict m)))

  (define (seeded build)
    (manual-seed! 0)
    (build))

  (define (values-of m)
    (for/list ([p (in-parameters m)]) (tensor->list p)))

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
    (for ([held (list (Linear 1 1) (Parameter (ones 1)) (Buffer (ones 1))
                      (children-by-index (list (Linear 1 1)))
                      (parameters-by-key (list (cons "p" (Parameter (ones 1))))))])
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

  (test-case "L5: a private method runs the children of the copy it is called on"
    (define m (Method))
    (define copy (layer-copy m))
    (define before (~> (ones 1 2) copy tensor->list))
    (with-no-grad (for ([p (in-parameters m)]) (zero! p)))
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
    (with-no-grad (for ([p (in-parameters m)]) (zero! p)))
    (define-values (through-variable through-field) (apply values (copy (ones 1 1))))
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
    (define seen (rebuilt))
    (check-eq? (car seen) (cadr seen))
    (check-eq? (cadr seen) (child-ref rebuilt "kept"))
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
    (for ([build (list Grouped Mixed)])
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
