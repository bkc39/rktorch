#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "../nn.rkt"
           (only-in "private/gradcheck.rkt" gradcheck)
           "private/single-site-layers.rkt")

  (define ((message-matching rx) e)
    (and (exn:fail:contract? e) (regexp-match? rx (exn-message e))))

  (define-layer (Counter width)
    (define-field* [net (Linear width width)]
                   [count 0]
                   [history '()])
    (define-forward (op . args)
      (case op
        [(bump!)
         (set! count (+ count (car args)))
         count]
        [(remember!)
         (set! history (cons (net (car args)) history))
         (length history)]
        [(net) net]
        [(swap!) (set! net (Linear 2 2))])))

  (define-layer (Registered)
    (define-field* [w (Parameter (ones 2))]
                   [shift (Buffer (zeros 2))]
                   [k 1])
    (define-forward (op v)
      (case op
        [(w) (set! w (Parameter (zeros 2)))]
        [(shift) (set! shift (Buffer (ones 2)))]
        [(k) (set! k v)])
      k))

  (define-layer (Holder)
    (define-field slot #f)
    (define (held) slot)
    (define-forward (#:hold! [v held])
      (unless (eq? v held) (set! slot v))
      (held)))

  (define-layer (Moved)
    (define-field* [w (Parameter (ones 2))]
                   [moves 0])
    (define-on-move
      (set! moves (add1 moves)))
    (define-forward () (with-mode (list moves mode))))

  (test-case "L7: set! persists across calls and copies"
    (define c (Counter 2))
    (check-equal? (c 'bump! 3) 3)
    (check-equal? (c 'bump! 2) 5)
    (check-eq? (c 'net) (car (children c)))
    (define copy (layer-copy c))
    (check-equal? (copy 'bump! 0) 5)
    (copy 'bump! 1)
    (check-equal? (c 'bump! 0) 5)
    (check-false (eq? (copy 'net) (c 'net)))
    (check-exn (message-matching #rx"^Counter: .*field: 'net") (lambda () (copy 'swap!))))

  (test-case "L7: set! of a plain field leaves parameters and the state dict alone"
    (define c (Counter 2))
    (define before (parameters c))
    (check-equal? (c 'remember! (ones 2)) 1)
    (check-equal? (c 'remember! (ones 2)) 2)
    (check-true (andmap eq? (parameters c) before))
    (check-equal? (map car (state-dict c)) '("net.weight" "net.bias")))

  (test-case "L7: set! of a field registered at construction raises, naming field and type"
    (define c (Counter 2))
    (define net (c 'net))
    (check-exn (message-matching #rx"^Counter: set! cannot replace a field .*\n  field: 'net")
               (lambda () (c 'swap!)))
    (check-eq? (c 'net) net)
    (define r (Registered))
    (for ([field (in-list '(w shift))])
      (check-exn (message-matching (regexp (format "^Registered: .*\n  field: '~a" field)))
                 (lambda () (r field 0))))
    (check-equal? (r 'k 3) 3))

  (test-case "L7: set! of a registered value into a plain field raises, bare or in a container"
    (define h (Holder))
    (for ([v (in-list (list (Linear 2 2)
                            (Parameter (ones 2))
                            (Buffer (zeros 2))
                            (list (Linear 2 2))
                            (vector (Parameter (ones 2)))
                            (hash 'a (Linear 2 2))
                            (hash (Linear 2 2) 'a)
                            (~> (zeros 2) Buffer box)
                            (list 1 (vector 2 (~> (ones 1)
                                                  Parameter
                                                  (cons "p" _)
                                                  list
                                                  parameters-by-key
                                                  box)))
                            (cons 'a (children-by-key (list (cons "k" (Linear 1 1)))))))])
      (check-exn (message-matching
                  #rx"^Holder: set! cannot put a layer, parameter or buffer .*\n  field: 'slot")
                 (lambda () (h #:hold! v))))
    (check-false (h))
    (check-equal? (children h) '())
    (define t (zeros 2))
    (check-equal? (h #:hold! (list t (vector 1))) (list t (vector 1))))

  (define refuses-to-hold? (message-matching #rx"^Holder: set! cannot put"))

  (test-case "set! takes a cyclic container into a plain field"
    (define h (Holder))
    (define cyclic (box #f))
    (set-box! cyclic (vector cyclic))
    (define done (thread (lambda () (h #:hold! cyclic))))
    (check-not-false (sync/timeout 30 done) "the walk ends on a cycle")
    (kill-thread done)
    (check-eq? (h) cyclic))

  (test-case "set! of a list grown one cons per call walks the new head, not the list"
    (define h (Holder))
    (h #:hold! '())
    (define steps 100000)
    (define done
      (thread (lambda ()
                (for ([i (in-range steps)])
                  (h #:hold! (cons i (h)))))))
    (check-not-false (sync/timeout 30 done) "a quadratic walk takes minutes here")
    (kill-thread done)
    (check-equal? (length (h)) steps))

  (test-case "a value walked clean before still raises once it reaches a layer"
    (define h (Holder))
    (define seen-clean (list 1 2))
    (h #:hold! seen-clean)
    (check-exn refuses-to-hold? (lambda () (h #:hold! (cons (Linear 2 2) seen-clean))))
    (define b (box 1))
    (define through-box (list 1 b))
    (h #:hold! through-box)
    (set-box! b (Linear 2 2))
    (check-exn refuses-to-hold? (lambda () (h #:hold! through-box))
               "a mutable container is walked again")
    (define ph (make-placeholder #f))
    (placeholder-set! ph (cons (cons ph 1) (Linear 2 2)))
    (match-define (and cyclic (cons back _)) (make-reader-graph ph))
    (check-exn refuses-to-hold? (lambda () (h #:hold! cyclic)))
    (check-exn refuses-to-hold? (lambda () (h #:hold! back))
               "a pair inside a cycle is not vouched for before the cycle is done"))

  (test-case "a layer cannot be set! into a field of its own child, bare or in a list"
    (define-layer (Student)
      (define-field* [net (Linear 2 2)]
                     [teacher (Holder)])
      (define-forward () teacher))
    (define s (Student))
    (for ([v (in-list (list s (list s)))])
      (check-exn refuses-to-hold? (lambda () ((s) #:hold! v)))))

  (test-case "layer-copy rebuilds a plain list of parameters as the copy's own"
    (define-layer (Scratch)
      (define-field* [net (Linear 2 2)]
                     [ps (parameters net)]
                     [scratch (zeros 2)])
      (define-forward () (list ps scratch)))
    (define s (Scratch))
    (define copy (layer-copy s))
    (match-define (list ps scratch) (s))
    (match-define (list copy-ps copy-scratch) (copy))
    (check-equal? (length copy-ps) 2)
    (check-true (andmap eq? copy-ps (parameters copy)))
    (check-false (ormap (lambda (p) (memq p ps)) copy-ps))
    (check-false (eq? copy-scratch scratch))
    (check-equal? (tensor->list copy-scratch) '(0.0 0.0)))

  (test-case "L7: on-move and with-mode see the instance"
    (define m (Moved))
    (to m 'float64)
    (to m 'float32)
    (to m 'float32)
    (check-equal? (m) '(2 train))
    (eval! m)
    (check-equal? (m) '(2 eval)))

  (define (within? a b tolerance)
    (and (equal? (shape a) (shape b))
         (~> (- a b) abs max item (<= tolerance))))

  (test-case "tensors of two shapes are not within a tolerance of one another"
    (check-true (within? (ones 2 3) (ones 2 3) 0.0))
    (check-false (within? (ones 2 3) (zeros 2 3) 0.5))
    (check-false (within? (ones 2) (ones 3) 1.0))
    (check-false (within? (ones 1 3) (ones 3) 1.0)))

  (test-case "L7: a cache fed one token at a time equals the uncached forward"
    (define m (CachedAttention 8 2))
    (define x (randn 2 5 8))
    (define whole (m x))
    (define fed
      (for/list ([t (in-range 5)])
        (m (narrow x 1 t 1) #:cached? #t)))
    (check-true (within? (cat fed 1) whole 1e-5))
    (check-equal? (map car (state-dict m)) '("qkv.weight" "qkv.bias" "out.weight" "out.bias"))
    (check-true (within? (m x) whole 0.0)))

  (define acceptance
    (list (list TransformerBlock '(8 2 6) '(2 6 8) '(2 6 8))
          (list Stack '(2 8 2 6) '(2 4 8) '(2 4 8))
          (list CausalSelfAttention '(8 2 6) '(2 6 8) '(2 6 8))
          (list CachedAttention '(8 2) '(2 6 8) '(2 6 8))
          (list BasicBlock '(3 4) '(2 3 8 8) '(2 4 8 8))
          (list BasicBlock '(4 4) '(2 4 8 8) '(2 4 8 8))
          (list Stage '(3 4 2) '(2 3 8 8) '(2 4 8 8))))

  (define (modes m)
    (cons (layer-mode m) (map modes (children m))))

  (for ([spec (in-list acceptance)])
    (match-define (list build arguments input output) spec)
    (define name (object-name build))
    (define (fresh)
      (manual-seed! 0)
      (apply build arguments))

    (test-case (format "L8: ~a~s has the output shape its arguments give" name arguments)
      (check-equal? (shape ((fresh) (apply randn input))) output))

    (test-case (format "L8: ~a~s keeps one mode through its tree" name arguments)
      (define m (fresh))
      (train! m)
      (eval! m)
      (define once (modes m))
      (eval! m)
      (check-equal? (modes m) once)
      (check-equal? (layer-mode m) 'eval))

    (test-case (format "L8: ~a~s is trained by one step" name arguments)
      (define m (fresh))
      (define opt (adam (parameters m) #:lr 0.1))
      (define (snapshot) (for/list ([p (in-parameters m)]) (tensor->list p)))
      (define before (snapshot))
      (define target (apply randn output))
      (~> (apply randn input) m (mse-loss target) backward!)
      (for ([(name p) (in-named-parameters m)])
        (check-not-false (grad p) name))
      (step! opt)
      (for ([(name _) (in-named-parameters m)] [old (in-list before)] [new (in-list (snapshot))])
        (check-not-equal? new old name))))

  (test-case "L8: a layer moved to the device it is on answers itself and runs no define-on-move"
    (define-layer (Placed)
      (define-field* [net (Linear 2 2)]
                     [moves 0])
      (define-on-move (set! moves (add1 moves)))
      (define-forward () moves))
    (define m (Placed))
    (check-eq? (to m (cpu-device)) m)
    (check-equal? (m) 0)
    (for ([spec (in-list acceptance)])
      (match-define (list build arguments _ _) spec)
      (define layer (apply build arguments))
      (check-eq? (to layer (cpu-device)) layer)))

  (test-case "L8: the attention layer's gradients are its finite differences"
    (manual-seed! 0)
    (define m (to (CausalSelfAttention 4 2 3) 'float64))
    (check-true (gradcheck m (list (randn 1 3 4)) #:eps 1e-6 #:rtol 1e-4 #:atol 1e-7)))

  (test-case "names nest by field and by index"
    (check-equal? (map car (named-parameters (Stage 3 4 2)))
                  '("blocks.0.conv1.weight"
                    "blocks.0.bn1.weight" "blocks.0.bn1.bias"
                    "blocks.0.conv2.weight"
                    "blocks.0.bn2.weight" "blocks.0.bn2.bias"
                    "blocks.0.shortcut.0.weight"
                    "blocks.0.shortcut.1.weight" "blocks.0.shortcut.1.bias"
                    "blocks.1.conv1.weight"
                    "blocks.1.bn1.weight" "blocks.1.bn1.bias"
                    "blocks.1.conv2.weight"
                    "blocks.1.bn2.weight" "blocks.1.bn2.bias"))))
