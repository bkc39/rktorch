#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           (only-in racket/string string-contains? string-join)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in (submod "../data/loader.rkt" private) dataloader-generator)
           (only-in "../main.rkt"
                    current-generator generator-state make-generator ones set-generator-state!
                    zeros)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" edit-at removed reshaping Small)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-fit-args fixture-world training-world)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings)
           (only-in "private/wedge.rkt" call-with-process-deadline))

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

  (define (mid-epoch-file dir name loader #:edits [edits '()])
    (define path (build-path dir name))
    (void (fit (Small) loader #:max-epochs 1 #:logger #f
               #:callbacks (append edits
                                   (list (lambda-callback
                                          #:on-train-batch-end
                                          (lambda (r . _)
                                            (when (= (run-global-step r) 2)
                                              (save-checkpoint! r path))))))))
    path)

  (define (resume-warnings path loader)
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (parameterize ([current-error-port (open-output-nowhere)])
           (fit (Small) loader #:max-epochs 2 #:logger #f #:ckpt-path path)))))
    (filter (lambda (w) (regexp-match? #rx"#:generator" w)) warnings))

  (test-case "the accessor reads the loader's own generator"
    (define g (make-generator 5))
    (check-eq? (dataloader-generator (shuffled #:generator g)) g)
    (check-false (dataloader-generator (shuffled))))

  (test-case "a file and a loader that disagree on a generator warn, naming the loader"
    (with-temporary-directory (dir #:template "disagree-~a")
      (define held (mid-epoch-file dir "held.ckpt" (shuffled #:generator (make-generator 5))))
      (define none (mid-epoch-file dir "none.ckpt" (shuffled)))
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
      (define path (mid-epoch-file dir "older.ckpt" (shuffled) #:edits older-edits))
      (check-false (hash-ref (hash-ref (read-checkpoint path) "rng") "loaders" #f))
      (check-equal? (resume-warnings path (shuffled)) '())
      (check-match (resume-warnings path (shuffled #:generator (make-generator 5)))
                   (list (regexp #rx"the train loader draws from its own #:generator")))))

  (define malformed-loader-entries
    (list (list '("rng" "loaders") 1)
          (list '("rng" "loaders" "train") (zeros 3))
          (list '("rng" "loaders" "val") "state")
          (list '("loops" "fit_loop" "epoch_start_rng" "loaders" "train") (zeros 3))))

  (with-temporary-directory (dir #:template "malformed-loaders-~a")
    (for ([malformed (in-list malformed-loader-entries)] [i (in-naturals)])
      (match-define (list keys v) malformed)
      (define key (string-join keys "."))
      (test-case (format "~a as ~e is refused before any hook, naming the path and the key" key v)
        (call-with-process-deadline
         60
         #:what (format "refusing a malformed ~a" key)
         (lambda ()
           (define loader (shuffled #:generator (make-generator 5)))
           (define path
             (mid-epoch-file dir (format "~a.ckpt" i) loader
                             #:edits (list (reshaping i (edit-at keys v)))))
           (define seen (box '()))
           (check-exn (lambda (e)
                        (and (regexp-match? (regexp (string-append "cannot be resumed.*key: \""
                                                                   (regexp-quote key)))
                                            (exn-message e))
                             (string-contains? (exn-message e) (path->string path))))
                      (lambda ()
                        (fit (Small) loader #:max-epochs 2 #:logger #f #:ckpt-path path
                             #:callbacks (list (lambda-callback
                                                #:setup (lambda (_r _s)
                                                          (set-box! seen '(setup))))))))
           (check-equal? (unbox seen) '())))))))
