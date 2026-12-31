#lang racket/base

(module older-trainers racket/base
  (require (only-in racket/contract/base -> any/c)
           (only-in "../train.rkt" define-init define-trainer))

  (define-trainer Classifier (net)
    #:contract (-> any/c classifier?)
    (define-init (n) (set! net n))))

(module trainers racket/base
  (require (only-in racket/contract/base -> any/c)
           (only-in "../train.rkt" define-callback define-field define-reader define-trainer))

  (define-trainer (Regressor net)
    #:contract (-> any/c regressor?)
    (define-field net))

  (define-callback (tally n)
    #:contract (-> any/c counting?)
    #:predicate counting?
    (define-reader (n) #:contract integer? n)))

(module+ test
  (require (for-syntax racket/base (only-in syntax/parse/pre expr id))
           (only-in racket/match match-define)
           (only-in racket/stxparam syntax-parameterize)
           rackunit
           (only-in syntax/macro-testing convert-compile-time-error)
           (only-in syntax/parse/define define-syntax-parse-rule)
           (submod ".." older-trainers)
           (submod ".." trainers)
           (submod "../train/trainer.rkt" private)
           "../train.rkt"
           (only-in "../train.rkt" [define-hook hk] [define-hparams hp] [define-optimizers opt])
           (only-in "private/syntax-errors.rkt" check-refused check-syntax-error))

  (define-syntax-parse-rule (check-older-form pattern:expr (definer:id name:id part ...))
    (check-syntax-error pattern (let () (definer name part ...) name)))

  (define-syntax-parse-rule (check-both-forms pattern:expr
                                              (definer:id name:id arguments form ...))
    (begin
      (check-older-form pattern (definer name arguments form ...))
      (check-syntax-error pattern (let () (definer (name . arguments) form ...) name))))

  (test-case "E1: an unknown hook names the closest one"
    (check-both-forms
     #rx"define-hook: unknown hook on-batch-end; closest: on-train-batch-end"
     (define-trainer Typo () (define-hook (on-batch-end) (void))))
    (check-both-forms
     #rx"define-hook: unknown hook on-fit-strat; closest: on-fit-start"
     (define-callback typo () (define-hook (on-fit-strat) (void)))))

  (test-case "E2: a hook defined on the wrong side"
    (check-both-forms
     #rx"define-hook: on-after-batch-transfer is a trainer hook; define-callback cannot define it"
     (define-callback moved ()
       (define-hook (on-after-batch-transfer . batch) (apply values batch))))
    (check-both-forms
     #rx"define-hook: on-exception is a callback hook; define-trainer cannot define it"
     (define-trainer Catching () (define-hook (on-exception e) (void)))))

  (test-case "E3: a hook's arity"
    (check-both-forms
     #rx": define-hook: on-before-optimizer-step takes 1 argument [(]optimizer[)] at: "
     (define-trainer Stepper () (define-hook (on-before-optimizer-step) (void))))
    (check-both-forms
     #rx": define-hook: on-train-batch-end takes 2 arguments [(]loss extra[)] then the batch values at: "
     (define-trainer Ender () (define-hook (on-train-batch-end loss) (void))))
    (check-both-forms
     #rx": define-hook: on-fit-start takes no arguments at: "
     (define-callback starter () (define-hook (on-fit-start . more) (void))))
    (check-both-forms
     #rx": define-hook: setup takes 1 argument [(]stage[)] at: "
     (define-callback setter () (define-hook (setup stage extra) (void)))))

  (test-case "E4: a body form or a hook given twice"
    (check-both-forms
     #rx"define-trainer: define-optimizers appears twice"
     (define-trainer Twice ()
       (define-optimizers 1)
       (define-optimizers 2)))
    (check-both-forms
     #rx"define-hook: on-fit-start is defined twice"
     (define-callback twice ()
       (define-hook (on-fit-start) 1)
       (define-hook (on-fit-start) 2))))

  (test-case "E5: a body form of the other definer"
    (check-both-forms
     #rx"define-callback: define-training-step is a define-trainer form"
     (define-callback stepping () (define-training-step (x) x)))
    (check-both-forms
     #rx"define-callback: define-optimizers is a define-trainer form"
     (define-callback optimizing () (define-optimizers 1)))
    (check-both-forms
     #rx"define-callback: define-callbacks is a define-trainer form"
     (define-callback nesting () (define-callbacks 1)))
    (check-both-forms
     #rx"define-callback: define-hparams is a define-trainer form"
     (define-callback tuned (lr) (define-hparams lr)))
    (check-older-form
     #rx"define-callback: define-forward is a define-trainer form"
     (define-callback forwarding () (define-forward (x) x)))
    (check-refused (define-callback)
                   "define-callback: define-forward is a define-layer or define-trainer form"
                   (forwarding) (define-forward (x) x))
    (check-both-forms
     #rx"define-trainer: define-state-key is a define-callback form"
     (define-trainer Keyed () (define-state-key "keyed"))))

  (test-case "E6: run and log! outside a hook body"
    (check-syntax-error #rx"log!: only allowed inside a trainer or callback hook body"
                        (log! 'loss 1.0))
    (check-syntax-error #rx"log!: only allowed inside a trainer or callback hook body"
                        log!)
    (check-syntax-error #rx"run: only allowed inside a trainer or callback hook body"
                        (run-epoch run)))

  (test-case "E8: define-hparams names fields"
    (check-older-form
     #rx"define-hparams: lr is not a field of Classifier"
     (define-trainer Classifier (net momentum)
       (define-hparams momentum lr)))
    (check-refused (define-trainer)
                   "define-hparams: lr is not a field of Classifier; declare it with define-field"
                   (Classifier lr momentum)
                   (define-field momentum)
                   (define-hparams momentum lr)))

  (test-case "body forms are recognised through renamed imports"
    (check-both-forms
     #rx"define-trainer: define-optimizers appears twice"
     (define-trainer Twice ()
       (opt 1)
       (define-optimizers 2)))
    (check-both-forms
     #rx"define-callback: define-optimizers is a define-trainer form"
     (define-callback optimizing () (opt 1)))
    (check-both-forms
     #rx"define-hook: unknown hook on-batch-end; closest: on-train-batch-end"
     (define-trainer Typo () (hk (on-batch-end) 1)))
    (check-both-forms
     #rx"define-hook: on-fit-start is defined twice"
     (define-callback twice ()
       (hk (on-fit-start) 1)
       (hk (on-fit-start) 2)))
    (check-both-forms
     #rx"define-hparams: lr is not a field of Classifier"
     (define-trainer Classifier (net)
       (hp lr))))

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
    (check-older-form
     #rx"define-trainer: with define-init, a field is a bare identifier"
     (define-trainer Defaulted ([lr 0.1]) (define-init () (void))))
    (check-older-form
     #rx"a field name may not contain a dot"
     (define-callback dotted (ema.decay)))
    (check-refused (define-trainer define-callback)
                   "define-field: a field name may not contain a dot; it is one state-dict segment"
                   (Dotted) (define-field ema.decay 1))
    (check-refused (define-trainer define-callback)
                   "a field name may not contain a dot; it is one state-dict segment"
                   (Dotted) (define-field* [ema.decay 1])))

  (test-case "E11: a callback's kind"
    (check-both-forms
     #rx"define-callback: expected callback kind [(]plain, monitor or checkpoint[)]"
     (define-callback loud () #:kind loud)))

  (test-case "L8: the checkpoint offers need #:kind checkpoint"
    (check-both-forms
     #rx"define-callback: define-last-checkpoints needs #:kind checkpoint at: [(]define-last-checkpoints "
     (define-callback offering () (define-last-checkpoints '())))
    (check-both-forms
     #rx"define-callback: define-best-checkpoint needs #:kind checkpoint"
     (define-callback offering () #:kind monitor (define-best-checkpoint #f))))

  (test-case "L8: define-trainer refuses define-reader"
    (check-both-forms
     #rx"define-trainer: define-reader is a define-callback form"
     (define-trainer Reading (net) (define-reader (net) net))))

  (test-case "L8: define-reader outside a definer is refused"
    (check-syntax-error
     #rx"define-reader: only allowed directly inside define-trainer or define-callback"
     (define-reader (seen) 1)))

  (test-case "L8: a reader's header takes no argument beyond the callback"
    (check-both-forms
     #rx"define-reader: a reader takes only the callback; expected [(]reader-id[)]"
     (define-callback counter (seen) (define-reader (seen extra) seen))))

  (test-case "L8: a reader id defined twice is refused"
    (check-both-forms
     #rx"define-reader: seen is defined twice"
     (define-callback counter (seen)
       (define-reader (seen) seen)
       (define-reader (seen) 0))))

  (test-case "L8: the new bodies cannot set! a field"
    (check-older-form
     #rx"define-reader: a reader cannot set! a field"
     (define-callback counter (seen) (define-reader (seen) (set! seen 0) seen)))
    (check-older-form
     #rx"define-last-checkpoints: the body cannot set! a field"
     (define-callback saver (files)
       #:kind checkpoint
       (define-last-checkpoints (set! files '()) files)))
    (check-older-form
     #rx"define-best-checkpoint: the body cannot set! a field"
     (define-callback saver (best)
       #:kind checkpoint
       (define-best-checkpoint (set! best #f) best)))
    (check-refused (define-callback) "define-reader: a reader cannot set! a field"
                   (counter)
                   (define-field seen 0)
                   (define-reader (seen) (set! seen 0) seen))
    (check-refused (define-callback) "define-reader: a reader cannot set! a field"
                   (counter)
                   (define-field seen 0)
                   (define (reset!) (set! seen 0) seen)
                   (define-reader (seen) (reset!)))
    (check-refused (define-callback) "define-state-key: the body cannot set! a field"
                   (counter)
                   (define-field seen 0)
                   (define-state-key (begin (set! seen 0) "counter")))
    (check-refused (define-callback) "define-last-checkpoints: the body cannot set! a field"
                   (saver)
                   #:kind checkpoint
                   (define-field files '())
                   (define-last-checkpoints (set! files '()) files))
    (check-refused (define-callback) "define-best-checkpoint: the body cannot set! a field"
                   (saver)
                   #:kind checkpoint
                   (define-field best #f)
                   (define-best-checkpoint (set! best #f) best)))

  (test-case "L10: a reader or an offer cannot set! a constructor variable"
    (check-refused (define-callback) "define-reader: a reader cannot set! a constructor variable"
                   (counter seen) (define-reader (seen) (set! seen 0) seen))
    (check-refused (define-callback)
                   "define-last-checkpoints: the body cannot set! a constructor variable"
                   (saver) #:kind checkpoint
                   (define files '())
                   (define-last-checkpoints (set! files '()) files))
    (check-refused (define-callback)
                   "define-best-checkpoint: the body cannot set! a constructor variable"
                   (saver best) #:kind checkpoint (define-best-checkpoint (set! best #f) best)))

  (test-case "set!-values on a field points at the field"
    (check-older-form
     #rx"trainer-syntax-test[.]rkt:[0-9]+:[0-9]+: define-reader: a reader cannot set! a field at: n "
     (define-callback counter (n) (define-reader (n) (set!-values (n) (values 1)) n)))
    (check-syntax-error
     #rx"trainer-syntax-test[.]rkt:[0-9]+:[0-9]+: define-reader: a reader cannot set! a field at: n "
     (let ()
       (define-callback (counter)
         (define-field n 0)
         (define-reader (n) (set!-values (n) (values 1)) n))
       counter)))

  (test-case "an offer without a body is refused by the offer's name"
    (check-both-forms
     #rx"^[^ ]*: define-last-checkpoints: expected more terms"
     (define-callback saver () #:kind checkpoint (define-last-checkpoints)))
    (check-both-forms
     #rx"define-trainer: define-last-checkpoints is a define-callback form"
     (define-trainer Saving (net) (define-last-checkpoints))))

  (test-case "a reader's #:contract outside module level is reported at the contract"
    (define-syntax-parse-rule (check-reported (part ...))
      (let ()
        (define e
          (with-handlers ([exn:fail:syntax? values])
            (convert-compile-time-error (let () (part ...) (void)))))
        (match-define (list at) (exn:fail:syntax-exprs e))
        (check-equal? (syntax->datum at) 'integer?)
        (check-regexp-match
         (format "^[^ ]*:~a:~a: define-reader: #:contract is only allowed at module level"
                 (syntax-line at) (syntax-column at))
         (exn-message e))
        (check-false (regexp-match? #rx"parsing context" (exn-message e)))))
    (check-reported (define-callback counter (n) (define-reader (n) #:contract integer? n)))
    (check-reported (define-callback (counter n) (define-reader (n) #:contract integer? n))))

  (test-case "L8: an offer given twice is refused"
    (check-both-forms
     #rx"define-callback: define-last-checkpoints appears twice"
     (define-callback saver ()
       #:kind checkpoint
       (define-last-checkpoints '())
       (define-last-checkpoints '())))
    (check-both-forms
     #rx"define-callback: define-best-checkpoint appears twice"
     (define-callback saver ()
       #:kind checkpoint
       (define-best-checkpoint #f)
       (define-best-checkpoint #f))))

  (test-case "L8: run and log! are not bound in the new bodies"
    (check-both-forms
     #rx"run: only allowed inside a trainer or callback hook body"
     (define-callback counter (seen) (define-reader (seen) (run-epoch run))))
    (check-both-forms
     #rx"log!: only allowed inside a trainer or callback hook body"
     (define-callback saver ()
       #:kind checkpoint
       (define-last-checkpoints (log! 'loss 1.0) '())))
    (check-both-forms
     #rx"run: only allowed inside a trainer or callback hook body"
     (define-callback saver ()
       #:kind checkpoint
       (define-best-checkpoint (run-epoch run)))))

  (test-case "an option of the other definer"
    (check-both-forms
     #rx"define-callback: #:automatic-optimization[?] is a define-trainer option"
     (define-callback manual () #:automatic-optimization? #f))
    (check-both-forms
     #rx"define-trainer: #:kind is a define-callback option"
     (define-trainer Watching () #:kind monitor)))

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
    (check-pred classifier? (Classifier 1)))

  (test-case "a constructor-form definition that passes the checks constructs"
    (define-trainer (Ender net)
      #:automatic-optimization? #f
      (define-field net)
      (define-forward (x) (net x))
      (define-hparams net)
      (define-training-step (x [y : real?]) (net x y))
      (define-hook (on-train-batch-end loss extra x y) (void))
      (define-hook (on-train-batch-start . batch) (void)))
    (define-callback (watcher)
      #:kind monitor
      (define-field seen #f)
      (define-state-key "watcher")
      (define-hook (on-exception e) (set! seen e)))
    (check-pred trainer? (Ender 1))
    (check-pred callback? (watcher))
    (check-pred regressor? (Regressor 1))
    (check-pred counting? (tally 1))
    (check-equal? (tally-n (tally 1)) 1))

  (test-case "an option's bad value is reported as a bad value"
    (check-both-forms
     #rx"define-callback: expected callback kind [(]plain, monitor or checkpoint[)] at: loud"
     (define-callback loud () #:kind loud (define-hook (on-fit-start) (void))))
    (check-both-forms #rx"define-trainer: expected boolean at: 1"
                      (define-trainer Manual () #:automatic-optimization? 1))
    (check-both-forms #rx"define-(trainer|callback): expected identifier at: 1"
                      (define-callback numbered () #:predicate 1))))
