#lang racket/base

(module definitions racket/base
  (require (only-in racket/contract/base ->* or/c)
           (only-in "../train.rkt"
                    define-callback define-field* define-hook define-reader define-state-key))

  (define-callback (stopping monitor
                             #:min-delta [min-delta 0.0]
                             #:patience [patience 3]
                             #:verbose? [verbose? #f]
                             #:mode [mode 'min]
                             #:strict? [strict? #t]
                             #:check-finite? [check-finite? #t]
                             #:stopping-threshold [stopping #f]
                             #:divergence-threshold [divergence #f]
                             #:check-on-train-epoch-end [on-epoch-end 'auto])
    #:kind monitor
    #:contract (->* (symbol?)
                    (#:min-delta real? #:patience exact-nonnegative-integer? #:verbose? boolean?
                     #:mode (or/c 'min 'max) #:strict? boolean? #:check-finite? boolean?
                     #:stopping-threshold (or/c #f real?) #:divergence-threshold (or/c #f real?)
                     #:check-on-train-epoch-end (or/c 'auto boolean?))
                    stopping?)
    (define signed-delta (if (eq? mode 'min) (- (abs min-delta)) (abs min-delta)))
    (define-field* [wait 0] [best (if (eq? mode 'min) +inf.0 -inf.0)])
    (define-state-key (format "stopping/~a/~a" monitor mode))
    (define-hook (on-train-batch-end _loss _extra . _batch) (set! wait (add1 wait)))
    (define-reader (wait) #:contract exact-nonnegative-integer? wait)
    (define-reader (best) #:contract real? best)
    (define-reader (settings)
      #:contract list?
      (list signed-delta patience verbose? strict? check-finite? stopping divergence
            on-epoch-end))))

(module+ test
  (require (only-in racket/list first)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           "../main.rkt"
           "../nn.rkt"
           (only-in (submod "../nn/layer.rkt" private) layer-method)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train.rkt"
                    [define-callbacks watchers] [define-hook hook] [define-hparams hparams]
                    [define-optimizers opt] [define-training-step train-step])
           (submod ".." definitions)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/syntax-errors.rkt" check-refused)
           (only-in "private/trainer-kit.rkt" saved-states toy-loader))

  (define (fitted trainer #:epochs [epochs 1] . callbacks)
    (fit trainer (toy-loader 4) #:max-epochs epochs #:logger #f #:callbacks callbacks))

  (define (names m) (map car (state-dict m)))

  (define (seeded make)
    (manual-seed! 0)
    (make))

  (define-trainer (Small)
    (define-field net (Linear 2 1))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "L10: a body function uses run, log! and with-mode when only hooks call it"
    (define seen '())
    (define-trainer (Reporting)
      (define-field net (Linear 2 1))
      (define (report! key v)
        (log! key v)
        (with-mode mode (set! seen (cons (list mode (run-global-step run)) seen))))
      (define (report-twice! v) (report! 'a v) (report! 'b v))
      (define-optimizers (sgd (parameters net) #:lr 0.1))
      (define-training-step (x y)
        (define loss (mse-loss (net x) y))
        (report-twice! loss)
        loss))
    (define r (fitted (Reporting)))
    (check-equal? (run-metric r 'a) (run-metric r 'b))
    (check-equal? (reverse seen) '((train 0) (train 0) (train 1) (train 1))))

  (test-case "L10: a body function that uses run or log! is refused where neither is bound"
    (check-refused (define-callback) "run: only allowed inside a trainer or callback hook body"
                   (counter)
                   (define (epoch) (run-epoch run))
                   (define-hook (on-fit-start) (void (epoch)))
                   (define-reader (epoch) (epoch)))
    (check-refused (define-callback) "log!: only allowed inside a trainer or callback hook body"
                   (saver)
                   #:kind checkpoint
                   (define (say!) (log! 'loss 1.0))
                   (define-last-checkpoints (say!) '()))
    (check-refused (define-trainer define-callback)
                   "run: only allowed inside a trainer or callback hook body"
                   (Early)
                   (define (epoch) (run-epoch run))
                   (define started (epoch))
                   (define-hook (on-fit-start) (void started)))
    (check-refused (define-trainer define-callback) "log!: setup cannot log"
                   (Logging)
                   (define (say!) (log! 'loss 1.0))
                   (define-hook (setup _stage) (say!))))

  (test-case "a body function that nothing uses may still use run and log!"
    (define-trainer (Unused) (define (never) (log! 'a (run-epoch run))))
    (check-pred trainer? (Unused))
    (check-refused (define-trainer define-callback) "missing: unbound identifier"
                   (Unused) (define (never x) (missing x))))

  (test-case "L10: one positional and nine keyword arguments, one of them renamed"
    (define blames-this-test (blames-caller? "single-site-trainer-test"))
    (define cb (stopping 'val/loss #:mode 'max #:min-delta 0.5 #:stopping-threshold 0.9))
    (check-pred callback? cb)
    (check-equal? (stopping-settings cb) '(0.5 3 #f #t #t 0.9 #f auto))
    (check-equal? (list (stopping-wait cb) (stopping-best cb)) '(0 -inf.0))
    (void (fitted (Small) cb))
    (check-equal? (stopping-wait cb) 2)
    (check-exn blames-this-test (lambda () (stopping 'val/loss #:mode 'most)))
    (check-exn #rx"^stopping-wait: contract violation" (lambda () (stopping-wait (Small))))
    (check-exn blames-this-test (lambda () (stopping-wait (Small)))))

  (test-case "L10: a computed state key sees the arguments and the fields"
    (define-callback (keyed name)
      (define-field size 3)
      (define-state-key (format "keyed/~a/~a" name size))
      (define-hook (state-dict) (hash "size" size)))
    (define-callback (plain)
      (define-hook (state-dict) (hash "size" 1)))
    (with-temporary-directory (dir #:template "keyed-~a")
      (define path (build-path dir "saved.ckpt"))
      (save-checkpoint! (fitted (Small) (keyed 'a) (keyed 'b) (plain)) path)
      (check-equal? (saved-states path)
                    (hash "keyed/a/3" (hash "size" 3)
                          "keyed/b/3" (hash "size" 3)
                          "plain" (hash "size" 1)))))

  (test-case "a hook's set! on a field stays in the instance, and in it alone"
    (define-trainer (Counting [count 0])
      (define-field count)
      (define-field net (Linear 2 1))
      (define (bump!) (set! count (add1 count)))
      (define-forward () count)
      (define-hook (on-train-batch-end _loss _extra . _batch) (bump!))
      (define-optimizers (sgd (parameters net) #:lr 0.1))
      (define-training-step (x y) (mse-loss (net x) y)))
    (define counting (Counting))
    (void (fitted counting #:epochs 2))
    (define copy (layer-copy counting))
    (void (fitted copy))
    (check-equal? (list (counting) (copy)) '(4 6)))

  (test-case "define-hparams names fields, which set-hparam! and a schedule write"
    (define rates '())
    (define-trainer (Tuned #:lr [lr 0.1])
      (define-field net (Linear 2 1))
      (define-field lr)
      (define-hparams lr)
      (define (note!) (set! rates (cons lr rates)))
      (define-hook (on-train-batch-start . _batch) (note!))
      (define-optimizers (sgd (parameters net) #:lr 0.1))
      (define-training-step (x y) (mse-loss (net x) y)))
    (define tuned (Tuned #:lr 0.5))
    (check-equal? (trainer-hparams tuned) (hasheq 'lr 0.5))
    (set-hparam! tuned 'lr 0.7)
    (check-equal? (hparam tuned 'lr) 0.7)
    (void (fitted tuned (hparam-scheduler 'lr (lambda (step) (/ 1.0 (add1 step))))))
    (check-equal? (reverse rates) '(1.0 0.5))
    (check-exn #rx"Tuned.*lr" (lambda () (Tuned #:lr "fast"))))

  (test-case "define-hparams fields count as assigned later"
    (define-trainer (Annealed)
      (define-field temperature 1.0)
      (define-hparams temperature)
      (define soften (lambda (x) (/ x temperature)))
      (define-hook (on-fit-start) (void (soften 2))))
    (check-exn #rx"Annealed: a procedure made in the constructor reads a field that is assigned later"
               Annealed)
    (define-trainer (Unscheduled)
      (define-field temperature 1.0)
      (define soften (lambda (x) (/ x temperature)))
      (define-hook (on-fit-start) (void (soften 2))))
    (check-pred trainer? (Unscheduled)))

  (define-callback (headed)
    (define-field head (Linear 2 1))
    (define-field fits 0)
    (define-hook (on-fit-start) (set! fits (add1 fits)))
    (define-reader (fits) fits))

  (define-trainer (Watched)
    (define-field net (Linear 2 1))
    (define watcher (headed))
    (define-forward () watcher)
    (define-callbacks watcher)
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "a trainer may hold a callback in a constructor variable, outside its state dict"
    (define watched (Watched))
    (check-equal? (names watched) '("net.weight" "net.bias"))
    (check-equal? (length (parameters watched)) 2)
    (void (fitted watched))
    (check-equal? (headed-fits (watched)) 1)
    (define copy (layer-copy watched))
    (void (fitted copy))
    (check-equal? (map headed-fits (list (watched) (copy))) '(1 2) "a copy holds its own")
    (define-trainer (Registered)
      (define-field watcher (headed))
      (define-callbacks watcher))
    (check-equal? (names (Registered)) '("watcher.head.weight" "watcher.head.bias")))

  (test-case "a procedure value over a held callback is told to be a function, not a field"
    (define-trainer (Closing)
      (define watcher (headed))
      (define fits-seen (lambda () (headed-fits watcher)))
      (define-hook (on-fit-end) (void (fits-seen))))
    (check-exn
     (regexp (string-append
              "^Closing: a procedure made in the constructor uses a layer held in a constructor"
              " variable; write it as [(]define [(]fits-seen arg [.][.][.][)] [.][.][.][)], or, .*"
              "\n  procedure: 'fits-seen\n  variable: 'watcher"))
     Closing)
    (define-trainer (Calling)
      (define watcher (headed))
      (define (fits-seen) (headed-fits watcher))
      (define-forward () (fits-seen)))
    (check-equal? ((Calling)) 0))

  (test-case "any other layer in a constructor variable is refused, in both definers"
    (define hidden
      (string-append "a constructor variable that ~a uses holds a layer, parameter or buffer;"
                     " declare it with define-field\n  variable: '~a"))
    (define-trainer (Forgetful net) (define-forward (x) (net x)))
    (check-exn (regexp (string-append "^Forgetful: " (format hidden 'define-forward 'net)))
               (lambda () (Forgetful (Linear 1 1))))
    (define-trainer (Nesting)
      (define inner (Small))
      (define-hook (on-fit-start) (void inner)))
    (check-exn (regexp (string-append "^Nesting: " (format hidden 'define-hook 'inner))) Nesting)
    (define-callback (teaching teacher) (define-hook (on-fit-start) (void teacher)))
    (check-exn (regexp (string-append "^teaching: " (format hidden 'define-hook 'teacher)))
               (lambda () (teaching (Linear 1 1))))
    (define-callback (nested) (define held (headed)) (define-hook (on-fit-start) (void held)))
    (check-exn (regexp (string-append "^nested: " (format hidden 'define-hook 'held))) nested))

  (test-case "a layer argument no body form names is accepted and not registered"
    (define-trainer (Silent net) (define-hook (on-fit-start) (void)))
    (check-equal? (names (Silent (Linear 1 1))) '()))

  (test-case "an optimizer made in the constructor trains the trainer it was made for, not a copy"
    (define-trainer (Early)
      (define-field net (Linear 2 1))
      (define optimizer (sgd (parameters net) #:lr 0.1))
      (define-optimizers optimizer)
      (define-training-step (x y) (mse-loss (net x) y)))
    (define early (Early))
    (define copy (layer-copy early))
    (define before (layer-bytes early))
    (void (fitted copy))
    (check-equal? (layer-bytes copy) before)
    (void (fitted early))
    (check-not-equal? (layer-bytes early) before))

  (test-case "body forms work through renamed imports"
    (define fits 0)
    (define-trainer (Renamed)
      (define-field net (Linear 2 1))
      (define-field rate 0.1)
      (hparams rate)
      (watchers (lambda-callback #:on-fit-start (lambda (_r) (set! fits (add1 fits)))))
      (opt (sgd (parameters net) #:lr rate))
      (hook (on-fit-end) (set! fits (* 10 fits)))
      (train-step (x y) (mse-loss (net x) y)))
    (define renamed (Renamed))
    (define before (layer-bytes renamed))
    (check-equal? (run-global-step (fitted renamed)) 2)
    (check-equal? fits 10)
    (check-equal? (trainer-hparams renamed) (hasheq 'rate 0.1))
    (check-not-equal? (layer-bytes renamed) before))

  (test-case "applying a trainer without a define-forward names it"
    (define (names-it? e)
      (and (exn:fail:contract? e)
           (regexp-match? #rx"^Small: this layer has no forward" (exn-message e))))
    (check-exn names-it? (lambda () ((Small) 1)))
    (check-exn names-it? (lambda () ((Small) 1 #:mask 2))))

  (test-case "a step's inputs are counted without its run, and checked by their contracts"
    (define-syntax-parse-rule (check-step pattern (input . inputs))
      (let ()
        (define-trainer (Checked)
          (define-field net (Linear 2 1))
          (define-optimizers (sgd (parameters net) #:lr 0.1))
          (define-training-step (input . inputs) (sum (net input))))
        (check-exn (lambda (e) (and (exn:fail:contract? e) (regexp-match? pattern (exn-message e))))
                   (lambda () (fitted (Checked))))))
    (check-step #rx"^training-step: arity mismatch.*\n  expected: 1\n  given: 2\n" (x))
    (check-step #rx"^training-step: arity mismatch.*\n  expected: at least 3\n  given: 2\n"
                (x y z . more))
    (check-step #rx"^training-step: contract violation.*expected: string[?]" (x [y : string?])))

  (test-case "a layer answers #f for a method it does not have"
    (check-false (layer-method (Linear 1 1) 'training-step))
    (check-false (layer-method (Small) 'on-fit-start))
    (check-true (procedure? (layer-method (Small) 'training-step)))
    (check-exn #rx"^layer-method: contract violation" (lambda () (layer-method 5 'training-step))))

  (define-trainer (Singly)
    (define-field a (Linear 2 2))
    (define-field b (Linear 2 1))
    (define-forward (x) (~> x a relu b)))

  (define-trainer (Grouped)
    (define-field* [a (Linear 2 2)] [b (~> (parameters a) first shape first (Linear 1))])
    (define-forward (x) (~> x a relu b)))

  (define-callback (singly)
    (define-field a (Linear 2 2))
    (define-field b (Linear 2 1)))

  (define-callback (grouped)
    (define-field* [a (Linear 2 2)] [b (Linear 2 1)]))

  (test-case "L13: grouping fields changes nothing in a trainer or a callback"
    (for ([single (in-list (list Singly singly))] [group (in-list (list Grouped grouped))])
      (define one (seeded single))
      (define many (seeded group))
      (check-equal? (names many) '("a.weight" "a.bias" "b.weight" "b.bias"))
      (check-equal? (names many) (names one))
      (check-equal? (layer-bytes many) (layer-bytes one)))
    (define x (ones 3 2))
    (check-equal? (tensor->list ((seeded Grouped) x)) (tensor->list ((seeded Singly) x)))))
