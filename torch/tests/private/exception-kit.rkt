#lang racket/base

(require (only-in racket/match match-define struct*)
         rackunit
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader default-collate tensor-dataset)
         (only-in (submod "../../data/loader.rkt" private) dataloader-generator)
         (only-in "../../main.rkt"
                  + cpu-device generator-state make-generator manual-seed! rand-like randn
                  rng-state)
         (only-in "../../nn.rkt"
                  Dropout Linear Sequential adamw cosine-annealing-lr mse-loss
                  optimizer-state-dict parameters scheduler-state-dict state-dict)
         (only-in "../../private/util.rkt" with-temporary-directory)
         "../../train.rkt"
         (only-in "../../train/private/saved-tree.rkt" fit-loop)
         (only-in "../../train/private/state.rkt" run-batches-stepped run-eval-batches)
         (only-in "comparable.rkt" comparable host-bytes)
         (only-in "trainer-kit.rkt"
                  apply-keywords at? call-with-quiet-stderr failing-at step-each!))

(provide breaking-at
         check-exact
         config
         failed-file
         failing-after-draw
         failing-in-validation
         failing-next-bundle
         fit-seeded
         resume-rng-entry)

(define epochs 3)

(struct config (accumulate dropout shuffle? schedulers? rows workers generator? collate
                           val? val-check-interval val-generator? factors device manual?)
  #:name config-struct
  #:constructor-name make-config)

(define (config #:accumulate [accumulate 4] #:dropout [dropout 0.5] #:shuffle? [shuffle? #t]
                #:schedulers? [schedulers? #t] #:rows [rows 16] #:workers [workers 0]
                #:generator? [generator? #f] #:collate [collate default-collate]
                #:val-check-interval [val-check-interval #f]
                #:val? [val? (and val-check-interval #t)] #:val-generator? [val-generator? #t]
                #:factors [factors #f] #:device [device (cpu-device)]
                #:manual? [manual? #f])
  (make-config accumulate dropout shuffle? schedulers? rows workers generator? collate
               val? val-check-interval val-generator? factors device manual?))

(define (dropping-net p)
  (Sequential (Linear 4 8) (Dropout #:p p) (Linear 8 1)))

(define-trainer Dropping (net schedulers?)
  (define-init (p s?)
    (set! net (dropping-net p))
    (set! schedulers? s?))
  (define-optimizers
    (define opt (adamw (parameters net) #:lr 0.01))
    (if schedulers?
        (values opt (scheduler-config (cosine-annealing-lr opt #:t-max 6) #:interval 'step))
        opt))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y)
    (log! 'val-loss (~> (+ x (rand-like x)) net (mse-loss y)))))

(define-trainer DroppingByHand (net)
  #:automatic-optimization? #f
  (define-init (p) (set! net (dropping-net p)))
  (define-optimizers (adamw (parameters net) #:lr 0.01))
  (define-training-step (x y)
    (step-each! run (run-optimizers run) (lambda () (mse-loss (net x) y)))
    #f))

(define (outcome tr r generators)
  (hasheq 'parameters (comparable (state-dict tr))
          'optimizers (for/list ([opt (in-list (run-optimizers r))])
                        (comparable (optimizer-state-dict opt tr)))
          'schedulers (for/list ([c (in-list (run-schedulers r))])
                        (~> c scheduler-config-scheduler scheduler-state-dict))
          'global-step (run-global-step r)
          'batches-stepped (run-batches-stepped r)
          'eval-batches (run-eval-batches r)
          'cpu-rng (host-bytes (rng-state))
          'device-rng (host-bytes (rng-state #:device (run-device r)))
          'racket-rng (pseudo-random-generator->vector (current-pseudo-random-generator))
          'loader-generators (map (lambda (g) (host-bytes (generator-state g))) generators)))

(define (fit-seeded c seed #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f]
                    #:observing [observed values])
  (match-define (struct* config-struct ([accumulate a] [dropout p] [shuffle? shuffle?]
                                        [schedulers? schedulers?] [rows rows]
                                        [workers workers] [generator? generator?]
                                        [collate collate] [val? val?]
                                        [val-check-interval interval]
                                        [val-generator? val-generator?] [factors factors]
                                        [device device] [manual? manual?]))
    c)
  (manual-seed! seed)
  (random-seed seed)
  (define source (make-generator 3))
  (define (data n)
    (tensor-dataset (randn n 4 #:generator source) (randn n 1 #:generator source)))
  (define tr (if manual? (DroppingByHand p) (Dropping p schedulers?)))
  (define g (and generator? (make-generator 11)))
  (define val-g (and val-generator? (make-generator 13)))
  (define train
    (dataloader (data rows) #:batch-size 2 #:shuffle? shuffle? #:generator g #:workers workers
                #:collate collate))
  (define val
    (and val? (dataloader (data 8) #:batch-size 2 #:shuffle? #t #:generator val-g)))
  (define r
    (call-with-quiet-stderr
     (lambda ()
       (fit tr (observed train) #:val val #:val-check-interval interval #:max-epochs epochs #:logger #f
            #:accumulate-grad-batches a #:ckpt-path ckpt-path #:device device
            #:callbacks (if factors
                            (cons (gradient-accumulation-scheduler factors) callbacks)
                            callbacks)))))
  (outcome tr r (filter values (list g val-g))))

(define (failing-after-draw epoch batch)
  (failing-at epoch batch #:hook '#:on-before-backward))

(define (failing-in-validation batch)
  (failing-at 1 batch #:hook '#:on-validation-batch-end))

(define (failing-next-bundle epoch batch #:hook [hook '#:on-train-batch-end])
  (define armed? #f)
  (define (arm! r . _)
    (when (at? r epoch batch)
      (set! armed? #t)))
  (define (read-generator _loader g)
    (when armed?
      (set! armed? #f)
      (error 'fit "planned failure"))
    g)
  (values (lambda (loader) (chaperone-struct loader dataloader-generator read-generator))
          (apply-keywords lambda-callback (list (cons hook arm!)))))

(define (breaking-at point occurrence epoch batch #:hook [hook '#:on-train-batch-end])
  (define left #f)
  (define (arm! r . _)
    (when (at? r epoch batch)
      (set! left occurrence)))
  (define (break-here! name _subject)
    (cond
      [(not (and left (eq? name point))) (void)]
      [(positive? left) (set! left (sub1 left))]
      [else
       (set! left #f)
       (break-thread (current-thread))]))
  (values break-here! (apply-keywords lambda-callback (list (cons hook arm!)))))

(define (planned? e)
  (or (exn:break? e) (regexp-match? #rx"planned failure" (exn-message e))))

(define (failed-file c dir failing #:seed [seed 0] #:ckpt-path [ckpt-path #f]
                     #:edits [edits '()] #:observing [observed values])
  (check-exn planned?
             (lambda ()
               (fit-seeded c seed #:ckpt-path ckpt-path #:observing observed
                           #:callbacks (append edits
                                               (list failing
                                                     (on-exception-checkpoint #:dirpath dir))))))
  (build-path dir "on_exception.ckpt"))

(define (resume-rng-entry path)
  (~> path read-checkpoint fit-loop (hash-ref "resume_rng" #f)))

(define (check-exact c what #:observing [observed values] . failures)
  (with-temporary-directory (dir #:template "window-~a")
    (define straight (fit-seeded c 0))
    (define path
      (for/fold ([path #f]) ([failing (in-list failures)] [k (in-naturals)])
        (failed-file c (build-path dir (number->string k)) failing #:ckpt-path path
                     #:seed (if path 777 0) #:observing observed)))
    (define resumed (fit-seeded c 12345 #:ckpt-path path))
    (for ([(key v) (in-hash straight)])
      (check-equal? (hash-ref resumed key) v (format "~a: ~a" what key)))))
