#lang racket/base

(module trainers racket/base
  (require (only-in racket/contract/base -> any/c)
           (only-in "../train.rkt" define-init define-trainer))

  (define-trainer Classifier (net)
    #:contract (-> any/c classifier?)
    (define-init (n) (set! net n))))

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre expr))
           (only-in racket/match match-define)
           (only-in racket/stxparam syntax-parameterize)
           rackunit
           (only-in syntax/macro-testing convert-compile-time-error)
           (only-in syntax/parse/define define-syntax-parse-rule)
           (submod ".." trainers)
           (submod "../train/trainer.rkt" private)
           "../train.rkt"
           (only-in "../train.rkt" [define-hook hk] [define-hparams hp] [define-optimizers opt]))

  (define ((message-matching pattern) e)
    (and (exn:fail:syntax? e)
         (regexp-match? pattern
                        (regexp-replace* #rx"[ \n]+" (exn-message e) " "))))

  (define-syntax-parse-rule (check-syntax-error pattern:expr form:expr)
    (check-exn (message-matching pattern)
               (lambda () (convert-compile-time-error form))))

  (test-case "E1: an unknown hook names the closest one"
    (check-syntax-error
     #rx"define-hook: unknown hook on-batch-end; closest: on-train-batch-end"
     (let ()
       (define-trainer Typo () (define-hook (on-batch-end) (void)))
       Typo))
    (check-syntax-error
     #rx"define-hook: unknown hook on-fit-strat; closest: on-fit-start"
     (let ()
       (define-callback typo () (define-hook (on-fit-strat) (void)))
       typo)))

  (test-case "E2: a hook defined on the wrong side"
    (check-syntax-error
     #rx"define-hook: on-after-batch-transfer is a trainer hook; define-callback cannot define it"
     (let ()
       (define-callback moved ()
         (define-hook (on-after-batch-transfer . batch) (apply values batch)))
       moved))
    (check-syntax-error
     #rx"define-hook: on-exception is a callback hook; define-trainer cannot define it"
     (let ()
       (define-trainer Catching () (define-hook (on-exception e) (void)))
       Catching)))

  (test-case "E3: a hook's arity"
    (check-syntax-error
     #rx": define-hook: on-before-optimizer-step takes 1 argument [(]optimizer[)] at: "
     (let ()
       (define-trainer Stepper () (define-hook (on-before-optimizer-step) (void)))
       Stepper))
    (check-syntax-error
     #rx": define-hook: on-train-batch-end takes 2 arguments [(]loss extra[)] then the batch values at: "
     (let ()
       (define-trainer Ender () (define-hook (on-train-batch-end loss) (void)))
       Ender))
    (check-syntax-error
     #rx": define-hook: on-fit-start takes no arguments at: "
     (let ()
       (define-callback starter () (define-hook (on-fit-start . more) (void)))
       starter))
    (check-syntax-error
     #rx": define-hook: setup takes 1 argument [(]stage[)] at: "
     (let ()
       (define-callback setter () (define-hook (setup stage extra) (void)))
       setter)))

  (test-case "E4: a body form or a hook given twice"
    (check-syntax-error
     #rx"define-trainer: define-optimizers appears twice"
     (let ()
       (define-trainer Twice ()
         (define-optimizers 1)
         (define-optimizers 2))
       Twice))
    (check-syntax-error
     #rx"define-hook: on-fit-start is defined twice"
     (let ()
       (define-callback twice ()
         (define-hook (on-fit-start) 1)
         (define-hook (on-fit-start) 2))
       twice)))

  (test-case "E5: a body form of the other definer"
    (check-syntax-error
     #rx"define-callback: define-training-step is a define-trainer form"
     (let ()
       (define-callback stepping () (define-training-step (x) x))
       stepping))
    (check-syntax-error
     #rx"define-callback: define-optimizers is a define-trainer form"
     (let ()
       (define-callback optimizing () (define-optimizers 1))
       optimizing))
    (check-syntax-error
     #rx"define-callback: define-callbacks is a define-trainer form"
     (let ()
       (define-callback nesting () (define-callbacks 1))
       nesting))
    (check-syntax-error
     #rx"define-callback: define-hparams is a define-trainer form"
     (let ()
       (define-callback tuned (lr) (define-hparams lr))
       tuned))
    (check-syntax-error
     #rx"define-callback: define-forward is a define-trainer form"
     (let ()
       (define-callback forwarding () (define-forward (x) x))
       forwarding))
    (check-syntax-error
     #rx"define-trainer: define-state-key is a define-callback form"
     (let ()
       (define-trainer Keyed () (define-state-key "keyed"))
       Keyed)))

  (test-case "E6: run and log! outside a hook body"
    (check-syntax-error #rx"log!: only allowed inside a trainer or callback hook body"
                        (log! 'loss 1.0))
    (check-syntax-error #rx"log!: only allowed inside a trainer or callback hook body"
                        log!)
    (check-syntax-error #rx"run: only allowed inside a trainer or callback hook body"
                        (run-epoch run)))

  (test-case "E8: define-hparams names fields"
    (check-syntax-error
     #rx"define-hparams: lr is not a field of Classifier"
     (let ()
       (define-trainer Classifier (net momentum)
         (define-hparams momentum lr))
       Classifier)))

  (test-case "body forms are recognised through renamed imports"
    (check-syntax-error
     #rx"define-trainer: define-optimizers appears twice"
     (let ()
       (define-trainer Twice ()
         (opt 1)
         (define-optimizers 2))
       Twice))
    (check-syntax-error
     #rx"define-callback: define-optimizers is a define-trainer form"
     (let ()
       (define-callback optimizing () (opt 1))
       optimizing))
    (check-syntax-error
     #rx"define-hook: unknown hook on-batch-end; closest: on-train-batch-end"
     (let ()
       (define-trainer Typo () (hk (on-batch-end) 1))
       Typo))
    (check-syntax-error
     #rx"define-hook: on-fit-start is defined twice"
     (let ()
       (define-callback twice ()
         (hk (on-fit-start) 1)
         (hk (on-fit-start) 2))
       twice))
    (check-syntax-error
     #rx"define-hparams: lr is not a field of Classifier"
     (let ()
       (define-trainer Classifier (net)
         (hp lr))
       Classifier)))

  (test-case "E9: a body form outside a definer"
    (check-syntax-error
     #rx"define-init: only allowed directly inside define-trainer or define-callback"
     (define-init () (void)))
    (check-syntax-error
     #rx"define-hook: only allowed directly inside define-trainer or define-callback"
     (define-hook (on-fit-start) (void)))
    (check-syntax-error
     #rx"define-training-step: only allowed directly inside define-trainer or define-callback"
     (define-training-step (x) x)))

  (test-case "E10: fields follow define-layer's rules"
    (check-syntax-error
     #rx"define-trainer: with define-init, a field is a bare identifier"
     (let ()
       (define-trainer Defaulted ([lr 0.1]) (define-init () (void)))
       Defaulted))
    (check-syntax-error
     #rx"a field name may not contain a dot"
     (let ()
       (define-callback dotted (ema.decay))
       dotted)))

  (test-case "E11: a callback's kind"
    (check-syntax-error
     #rx"define-callback: expected callback kind [(]plain, monitor or checkpoint[)]"
     (let ()
       (define-callback loud () #:kind loud)
       loud)))

  (test-case "L8: the checkpoint offers need #:kind checkpoint"
    (check-syntax-error
     #rx"define-callback: define-last-checkpoints needs #:kind checkpoint at: [(]define-last-checkpoints "
     (let ()
       (define-callback offering () (define-last-checkpoints '()))
       offering))
    (check-syntax-error
     #rx"define-callback: define-best-checkpoint needs #:kind checkpoint"
     (let ()
       (define-callback offering () #:kind monitor (define-best-checkpoint #f))
       offering)))

  (test-case "L8: define-trainer refuses define-reader"
    (check-syntax-error
     #rx"define-trainer: define-reader is a define-callback form"
     (let ()
       (define-trainer Reading (net) (define-reader (net) net))
       Reading)))

  (test-case "L8: define-reader outside a definer is refused"
    (check-syntax-error
     #rx"define-reader: only allowed directly inside define-trainer or define-callback"
     (define-reader (seen) 1)))

  (test-case "L8: a reader's header takes no argument beyond the callback"
    (check-syntax-error
     #rx"define-reader: a reader takes only the callback; expected [(]reader-id[)]"
     (let ()
       (define-callback counter (seen) (define-reader (seen extra) seen))
       counter)))

  (test-case "L8: a reader id defined twice is refused"
    (check-syntax-error
     #rx"define-reader: seen is defined twice"
     (let ()
       (define-callback counter (seen)
         (define-reader (seen) seen)
         (define-reader (seen) 0))
       counter)))

  (test-case "L8: the new bodies cannot set! a field"
    (check-syntax-error
     #rx"define-reader: a reader cannot set! a field"
     (let ()
       (define-callback counter (seen) (define-reader (seen) (set! seen 0) seen))
       counter))
    (check-syntax-error
     #rx"define-last-checkpoints: the body cannot set! a field"
     (let ()
       (define-callback saver (files)
         #:kind checkpoint
         (define-last-checkpoints (set! files '()) files))
       saver))
    (check-syntax-error
     #rx"define-best-checkpoint: the body cannot set! a field"
     (let ()
       (define-callback saver (best)
         #:kind checkpoint
         (define-best-checkpoint (set! best #f) best))
       saver)))

  (test-case "C5: a set! that set!-values writes points at the field"
    (check-syntax-error
     #rx"trainer-syntax-test[.]rkt:[0-9]+:[0-9]+: define-reader: a reader cannot set! a field at: n "
     (let ()
       (define-callback counter (n) (define-reader (n) (set!-values (n) (values 1)) n))
       counter)))

  (test-case "an offer without a body is refused by the offer's name"
    (check-syntax-error
     #rx"^[^ ]*: define-last-checkpoints: expected more terms"
     (let ()
       (define-callback saver () #:kind checkpoint (define-last-checkpoints))
       saver))
    (check-syntax-error
     #rx"define-trainer: define-last-checkpoints is a define-callback form"
     (let ()
       (define-trainer Saving (net) (define-last-checkpoints))
       Saving)))

  (test-case "a reader's #:contract outside module level is reported at the contract"
    (define e
      (with-handlers ([exn:fail:syntax? values])
        (convert-compile-time-error
         (let ()
           (define-callback counter (n) (define-reader (n) #:contract integer? n))
           counter))))
    (match-define (list at) (exn:fail:syntax-exprs e))
    (check-equal? (syntax->datum at) 'integer?)
    (check-regexp-match
     (format "^[^ ]*:~a:~a: define-reader: #:contract is only allowed at module level"
             (syntax-line at) (syntax-column at))
     (exn-message e))
    (check-false (regexp-match? #rx"parsing context" (exn-message e))))

  (test-case "L8: an offer given twice is refused"
    (check-syntax-error
     #rx"define-callback: define-last-checkpoints appears twice"
     (let ()
       (define-callback saver ()
         #:kind checkpoint
         (define-last-checkpoints '())
         (define-last-checkpoints '()))
       saver))
    (check-syntax-error
     #rx"define-callback: define-best-checkpoint appears twice"
     (let ()
       (define-callback saver ()
         #:kind checkpoint
         (define-best-checkpoint #f)
         (define-best-checkpoint #f))
       saver)))

  (test-case "L8: run and log! are not bound in the new bodies"
    (check-syntax-error
     #rx"run: only allowed inside a trainer or callback hook body"
     (let ()
       (define-callback counter (seen) (define-reader (seen) (run-epoch run)))
       counter))
    (check-syntax-error
     #rx"log!: only allowed inside a trainer or callback hook body"
     (let ()
       (define-callback saver ()
         #:kind checkpoint
         (define-last-checkpoints (log! 'loss 1.0) '()))
       saver))
    (check-syntax-error
     #rx"run: only allowed inside a trainer or callback hook body"
     (let ()
       (define-callback saver ()
         #:kind checkpoint
         (define-best-checkpoint (run-epoch run)))
       saver)))

  (test-case "an option of the other definer"
    (check-syntax-error
     #rx"define-callback: #:automatic-optimization[?] is a define-trainer option"
     (let ()
       (define-callback manual () #:automatic-optimization? #f)
       manual))
    (check-syntax-error
     #rx"define-trainer: #:kind is a define-callback option"
     (let ()
       (define-trainer Watching () #:kind monitor)
       Watching)))

  (test-case "log! in a hook body calls run-log! through its contract"
    (define not-a-run 'not-a-run)
    (define (violates-run-log! e)
      (and (exn:fail:contract? e)
           (regexp-match? #rx"^run-log!: contract violation" (exn-message e))
           (regexp-match? #rx"expected: logging-run/c" (exn-message e))))
    (check-exn violates-run-log!
               (lambda ()
                 (syntax-parameterize ([log! (hook-log! #'not-a-run)])
                   (log! 'loss 1.0))))
    (check-exn violates-run-log!
               (lambda ()
                 ((syntax-parameterize ([log! (hook-log! #'not-a-run)]) log!)
                  'loss 1.0 #:on-step? #t))))

  (test-case "a definition that passes the checks constructs"
    (define-trainer Ender (net)
      #:automatic-optimization? #f
      (define-init (n) (set! net n))
      (define-forward (x) (net x))
      (define-hparams net)
      (define-training-step (x [y : real?]) (net x y))
      (define-hook (on-train-batch-end loss extra x y) (void))
      (define-hook (on-train-batch-start . batch) (void)))
    (define-callback watcher (seen)
      #:kind monitor
      (define-state-key "watcher")
      (define-hook (on-exception e) (set! seen e)))
    (check-pred trainer? (Ender 1))
    (check-pred callback? (watcher 1))
    (check-pred classifier? (Classifier 1))))
