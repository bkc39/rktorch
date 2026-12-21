#lang racket/base

(module callbacks racket/base
  (require (only-in racket/contract/base -> any/c)
           "../train.rkt")

  (provide Saver-unchecked)

  (define-callback counter (seen)
    #:contract (-> counter?)
    (define-init () (set! seen 0))
    (define-reader (seen) #:contract exact-nonnegative-integer? seen)
    (define-reader (label) #:contract string? seen))

  (define-callback Saver (n)
    #:contract (-> saving?)
    #:predicate saving?
    (define-init () (set! n 0))
    (define-reader (n) #:contract exact-nonnegative-integer? n)
    (define-reader (unchecked) n)))

(module+ test
  (require (only-in racket/contract/base any/c)
           rackunit
           (only-in syntax/macro-testing convert-compile-time-error)
           (submod ".." callbacks)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blamed blames-caller? contract-violation?)
           (only-in "private/checkpoint-kit.rkt" Small)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr toy-loader))

  (define (quiet-fit tr #:callbacks [callbacks '()])
    (call-with-quiet-stderr
     (lambda () (fit tr (toy-loader 4) #:max-epochs 1 #:logger #f #:callbacks callbacks))))

  (test-case "L9: save-checkpoint!'s refusal names the callback by its define-callback name"
    (define-callback note ()
      (define-hook (state-dict) (hash "f" void)))
    (with-temporary-directory (dir #:template "note-~a")
      (check-exn #rx"callback: 'note\n"
                 (lambda ()
                   (quiet-fit (Small)
                              #:callbacks (list (note) (model-checkpoint #:dirpath dir)))))))

  (define-trainer Owning (net make)
    (define-init (m) (set! net (Linear 2 1)) (set! make m))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-callbacks (make)))

  (test-case "L10: two definitions that share a name are two callbacks to define-callbacks"
    (define runs (box 0))
    (define own
      (let ()
        (define-callback saver ()
          (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
        saver))
    (define passed
      (let ()
        (define-callback saver ()
          (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
        saver))
    (quiet-fit (Owning own) #:callbacks (list (passed)))
    (check-equal? (unbox runs) 2))

  (test-case "L10: the trainer's instance replaces a passed one of the same definition"
    (define runs (box 0))
    (define-callback saver ()
      (define-hook (on-train-epoch-end) (set-box! runs (add1 (unbox runs)))))
    (quiet-fit (Owning saver) #:callbacks (list (saver)))
    (check-equal? (unbox runs) 1))

  (define blames-this-test? (blames-caller? "callback-reader-test"))

  (define (wrong-argument? message-start)
    (contract-violation? (blamed "callback-reader-test") message-start))

  (test-case "L7: an exported reader blames its caller for a wrong argument"
    (check-exn (wrong-argument? #rx"^counter-seen: contract violation\n  expected: counter[?]\n")
               (lambda () (counter-seen 3)))
    (check-equal? (counter-seen (counter)) 0))

  (test-case "L7: an exported reader blames its own module for a result outside its contract"
    (check-exn (contract-violation? (blamed "callback-reader-test") #rx"promised: string[?]")
               (lambda () (counter-label (counter)))))

  (test-case "L7: model-checkpoint-best-model-path blames its caller for a wrong argument"
    (check-exn blames-this-test? (lambda () (model-checkpoint-best-model-path 3))))

  (test-case "C2: an exported reader's argument error names the predicate #:predicate gives"
    (check-exn (wrong-argument? #rx"^Saver-n: contract violation\n  expected: saving[?]\n")
               (lambda () (Saver-n 3)))
    (check-equal? (Saver-n (Saver)) 0))

  (test-case "C2: a reader without #:contract names the predicate #:predicate gives"
    (check-exn #rx"^Saver-unchecked: contract violation\n  expected: saving[?]\n"
               (lambda () (Saver-unchecked 3)))
    (check-equal? (Saver-unchecked (Saver)) 0))

  (test-case "L7: a reader that is not exported checks its argument as a struct accessor does"
    (define-callback counter (seen)
      (define-init () (set! seen 0))
      (define-reader (seen) seen))
    (check-equal? (counter-seen (counter)) 0)
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e) (regexp-match? #rx"^counter-seen:" (exn-message e))))
               (lambda () (counter-seen 3))))

  (define (make-saver d)
    (define-callback saver (dir)
      (define-init (x) (set! dir x))
      (define-reader (dir) dir))
    (values (saver d) saver-dir))

  (test-case "L11: each evaluation of a define-callback in a function body is its own type"
    (define-values (a read-a) (make-saver "a"))
    (define-values (b read-b) (make-saver "b"))
    (check-equal? (list (read-a a) (read-b b)) '("a" "b"))
    (check-exn #rx"^saver-dir:" (lambda () (read-a b)))
    (check-exn (lambda (e)
                 (and (exn:fail:syntax? e)
                      (regexp-match? #rx"#:contract is only allowed at module level"
                                     (exn-message e))))
               (lambda ()
                 (convert-compile-time-error
                  (let ()
                    (define-callback saver (dir) (define-reader (dir) #:contract any/c dir))
                    saver)))))

  (define settings 'module)

  (test-case "L12: a field shadows an outer binding, and reader ids collide with nothing"
    (define-callback configured (settings staged)
      (define-init () (set! settings 'field) (set! staged #f))
      (define-state-key "keyed")
      (define-hook (setup stage) (set! staged stage))
      (define-hook (state-dict) (hash "staged" (symbol->string staged)))
      (define-hook (load-state! state) (void))
      (define-reader (current) settings)
      (define-reader (settings) settings)
      (define-reader (setup) staged)
      (define-reader (state-key) 'reader))
    (define cb (configured))
    (check-equal? (list settings (configured-current cb) (configured-settings cb))
                  '(module field field))
    (check-equal? (configured-state-key cb) 'reader)
    (with-temporary-directory (dir #:template "keyed-~a")
      (define mc (model-checkpoint #:dirpath dir))
      (quiet-fit (Small) #:callbacks (list cb mc))
      (check-equal? (configured-setup cb) 'fit)
      (check-equal? (hash-ref (hash-ref (read-checkpoint (model-checkpoint-best-model-path mc))
                                        "callbacks")
                              "keyed")
                    (hash "staged" "fit")))))
