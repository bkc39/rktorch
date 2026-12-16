#lang racket/base

(module+ test
  (require rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in (submod "../data/loader.rkt" private) dataloader-generator)
           (only-in "../main.rkt"
                    current-generator generator-state make-generator ones set-generator-state!
                    zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt"
                    check-malformed-refused edit-at fit-resumed mid-epoch-file removed reshaping)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args fixture-world training-world)
           (only-in "private/trainer-kit.rkt" warnings-matching))

  (define inside-epoch-args (cons '(#:val-check-interval . 4) fixture-fit-args))

  (define ((generator-world make-generators) _dir)
    (training-world #:loader-generators make-generators))

  (define (own-val) (values #f (make-generator 13)))

  (define (own-both) (values (make-generator 11) (make-generator 13)))

  (define (shared)
    (define g (make-generator 11))
    (values g g))

  (test-case "T3-L1: the resume law with a shuffling loader that has its own generator"
    (check-resume (lambda (dir) (fixture-world dir #:generator? #t))
                  #:split '(2) #:total 4 #:fit-args fixture-fit-args))

  (test-case "LO-13: a split in epoch 1 restores the training loader's own generator"
    (check-resume (lambda (_dir) (training-world #:generator? #t)) #:split-step 6 #:total 3
                  #:fit-args fixture-fit-args))

  (test-case "LO-13: a split in epoch 0 with validation inside the epoch restores both loaders'"
    (check-resume (generator-world own-both) #:split-step 3 #:total 2 #:fit-args inside-epoch-args))

  (test-case "LO-13: the validation loader's own generator, split mid-epoch and at an epoch end"
    (check-resume (generator-world own-val) #:split-step 3 #:total 2 #:fit-args inside-epoch-args)
    (check-resume (generator-world own-val) #:split '(1) #:total 2 #:fit-args inside-epoch-args))

  (test-case "one generator shared by both loaders resumes mid-epoch and at an epoch end"
    (check-resume (generator-world shared) #:split-step 3 #:total 2 #:fit-args inside-epoch-args)
    (check-resume (generator-world shared) #:split '(1) #:total 2 #:fit-args inside-epoch-args))

  (test-case "a loader generator that is also the current-generator resumes mid-epoch"
    (define g (make-generator 21))
    (define start (generator-state g))
    (define (current)
      (set-generator-state! g start)
      (values g #f))
    (parameterize ([current-generator g])
      (check-resume (generator-world current) #:split-step 3 #:total 2
                    #:fit-args inside-epoch-args)))

  (define (shuffled #:generator [g #f])
    (dataloader (tensor-dataset (zeros 8 2) (ones 8 1)) #:batch-size 2 #:shuffle? #t #:generator g))

  (define (resume-warnings path loader)
    (define-values (_r warnings) (fit-resumed path loader))
    (warnings-matching #rx"#:generator" warnings))

  (test-case "the accessor reads the loader's own generator"
    (define g (make-generator 5))
    (check-eq? (dataloader-generator (shuffled #:generator g)) g)
    (check-false (dataloader-generator (shuffled))))

  (test-case "a file and a loader that disagree on a generator warn, naming the loader"
    (with-temporary-directory (dir #:template "disagree-~a")
      (define held
        (mid-epoch-file dir "held.ckpt" #:loader (shuffled #:generator (make-generator 5))))
      (define none (mid-epoch-file dir "none.ckpt" #:loader (shuffled)))
      (check-match (resume-warnings held (shuffled))
                   (list (regexp #rx"holds the state of the train loader's own #:generator")))
      (check-match (resume-warnings none (shuffled #:generator (make-generator 5)))
                   (list (regexp #rx"the train loader draws from its own #:generator")))
      (check-equal? (resume-warnings held (shuffled #:generator (make-generator 5))) '())
      (check-equal? (resume-warnings none (shuffled)) '())))

  (test-case "a file without the loaders' generator states still resumes"
    (with-temporary-directory (dir #:template "older-~a")
      (define older-edits
        (list (reshaping "rng" (edit-at '("rng" "loaders") removed))
              (reshaping "start"
                         (edit-at '("loops" "fit_loop" "epoch_start_rng" "loaders") removed))))
      (define path (mid-epoch-file dir "older.ckpt" #:loader (shuffled) #:edits older-edits))
      (check-false (hash-ref (hash-ref (read-checkpoint path) "rng") "loaders" #f))
      (check-equal? (resume-warnings path (shuffled)) '())
      (check-match (resume-warnings path (shuffled #:generator (make-generator 5)))
                   (list (regexp #rx"the train loader draws from its own #:generator")))))

  (define malformed-loader-entries
    (list (list '("rng" "loaders") 1)
          (list '("rng" "loaders" "train") (zeros 3))
          (list '("rng" "loaders" "val") "state")
          (list '("loops" "fit_loop" "epoch_start_rng" "loaders" "train") (zeros 3))))

  (check-malformed-refused malformed-loader-entries
                           (lambda () (shuffled #:generator (make-generator 5)))
                           #:template "malformed-loaders-~a"))
