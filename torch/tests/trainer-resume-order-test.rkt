#lang racket/base

(module+ test
  (require (only-in racket/list append* drop range take)
           (only-in racket/match match match-define)
           (only-in racket/string string-join)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader default-collate tensor-dataset)
           (only-in (submod "../data/workers.rkt" private) live-worker-count)
           (only-in "../main.rkt"
                    arange generator-state make-generator manual-seed! randn rng-state tensor->list)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/saved-tree.rkt" fit-loop)
           (only-in "private/checkpoint-kit.rkt"
                    check-refused-before-any-hook loop-edit mid-epoch-file removed)
           (only-in "private/comparable.rkt" host-bytes)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at toy-loader))

  (define-trainer Recording (net seen)
    (define-init (s) (set! net (Linear 1 1)) (set! seen s))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y i)
      (set-box! seen (cons (tensor->list i) (unbox seen)))
      (mse-loss (net x) y)))

  (define batches 8)
  (define epochs 2)

  (struct world (trainer loader generator seen))

  (struct config (workers generator? accumulate rows) #:transparent)

  (define (make-world c seed #:collate [collate default-collate])
    (match-define (config workers generator? _ rows) c)
    (manual-seed! seed)
    (define source (make-generator 3))
    (define g (and generator? (make-generator 11)))
    (define seen (box '()))
    (world (Recording seen)
           (dataloader (tensor-dataset (randn rows 1 #:generator source)
                                       (randn rows 1 #:generator source)
                                       (arange rows #:dtype 'int64))
                       #:batch-size 2 #:shuffle? #t #:generator g #:workers workers
                       #:collate collate)
           g
           seen))

  (define (fit-world! w c #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
    (call-with-quiet-stderr
     (lambda ()
       (fit (world-trainer w) (world-loader w) #:max-epochs epochs #:logger #f
            #:accumulate-grad-batches (config-accumulate c) #:callbacks callbacks
            #:ckpt-path ckpt-path))))

  (define (trained w)
    (~> w world-seen unbox reverse))

  (define (loader-draws w)
    (host-bytes (match (world-generator w)
                  [#f (rng-state)]
                  [g (generator-state g)])))

  (define without-resume-rng (loop-edit "resume_rng" removed))

  (struct straight-run (order draws steps))

  (define straights (make-hash))

  (define (straight c)
    (hash-ref! straights c
               (lambda ()
                 (define w (make-world c 0))
                 (define r (fit-world! w c))
                 (straight-run (trained w) (loader-draws w) (run-global-step r)))))

  (define ((failing-collate target) samples)
    (define-values (x y i) (default-collate samples))
    (when (equal? (tensor->list i) target)
      (error 'planned "failure in the fetch"))
    (values x y i))

  (define (global epoch batch)
    (+ (* epoch batches) batch))

  (define (saving-at epoch batch path)
    (lambda-callback #:on-train-batch-end
                     (lambda (r . _)
                       (when (equal? (list (run-epoch r) (run-batch-index r)) (list epoch batch))
                         (save-checkpoint! r path)))))

  (define (leg-world c from leg)
    (define seed (if from 12345 0))
    (match leg
      [(list 'fetch epoch batch)
       (define order (straight-run-order (straight c)))
       (define at (global epoch batch))
       (define target (list-ref order at))
       (check-false (member target (take order at)) "no batch before holds the failing one's")
       (make-world c seed #:collate (failing-collate target))]
      [_ (make-world c seed)]))

  (define (leg-edits leg)
    (match leg
      [(list 'old _ _) (list without-resume-rng)]
      [_ '()]))

  (define (stopped-leg! c dir k from leg #:edits [edits (leg-edits leg)])
    (match-define (list kind epoch batch) leg)
    (define w (leg-world c from leg))
    (define leg-dir (build-path dir (number->string k)))
    (match kind
      ['save
       (define path (build-path dir (format "~a.ckpt" k)))
       (void (fit-world! w c #:callbacks (list (saving-at epoch batch path)) #:ckpt-path from))
       (values w path)]
      [_
       (define callbacks
         (append edits
                 (list (on-exception-checkpoint #:dirpath leg-dir))
                 (if (eq? kind 'fetch) '() (list (failing-at epoch batch)))))
       (check-exn #rx"planned"
                  (lambda () (fit-world! w c #:callbacks callbacks #:ckpt-path from)))
       (values w (build-path leg-dir "on_exception.ckpt"))]))

  (define (restart c leg)
    (match leg
      [(list 'save epoch batch) (global epoch (add1 batch))]
      [(list _ epoch batch) (global epoch (- batch (modulo batch (config-accumulate c))))]))

  (define (leg-end order leg)
    (match leg
      [(list 'save _ _) (length order)]
      [(list _ epoch batch) (global epoch batch)]))

  (define (drawn-by c leg)
    (match leg
      [(list 'fetch _ batch) #:when (positive? (config-workers c)) batch]
      [(list _ _ batch) (add1 batch)]))

  (define (loop-entry path key)
    (~> path read-checkpoint fit-loop (hash-ref key removed)))

  (define (drawn-entry path)
    (loop-entry path "batches_drawn"))

  (define (kept-batches path)
    (if (hash? (loop-entry path "resume_rng")) 0 (drawn-entry path)))

  (define (check-chain c legs)
    (match-define (straight-run order draws steps) (straight c))
    (for ([epoch (in-range epochs)])
      (check-equal? (~> order (drop (global epoch 0)) (take batches) append* (sort <))
                    (range (config-rows c))
                    "each sample once an epoch"))
    (with-temporary-directory (dir #:template "order-~a")
      (define-values (path from _kept)
        (for/fold ([path #f] [from 0] [kept 0])
                  ([leg (in-list legs)] [k (in-naturals)])
          (define-values (w saved) (stopped-leg! c dir k path leg))
          (check-equal? (trained w) (~> order (take (leg-end order leg)) (drop from))
                        (format "leg ~a's batches" k))
          (check-equal? (drawn-entry saved) (max kept (drawn-by c leg))
                        (format "leg ~a's batches_drawn" k))
          (values saved (restart c leg) (kept-batches saved))))
      (define resumed (make-world c 12345))
      (define r (fit-world! resumed c #:ckpt-path path))
      (check-equal? (trained resumed) (drop order from) "the batches from the restart on")
      (check-equal? (loader-draws resumed) draws "the loader's draws")
      (check-equal? (run-global-step r) steps "the steps")
      (check-equal? (live-worker-count #:wait 5) 0 "a worker outlived the fits")))

  (define (leg-name leg)
    (match-define (list kind epoch batch) leg)
    (format (match kind
              ['fail "a failure at batch ~a of epoch ~a"]
              ['old "a failure at batch ~a of epoch ~a in a file without resume_rng"]
              ['fetch "a failure fetching batch ~a of epoch ~a"]
              ['save "a save after batch ~a of epoch ~a"])
            batch epoch))

  (define (case-name c legs)
    (match-define (config workers generator? accumulate rows) c)
    (format "#630: ~a, #:workers ~a, ~a-batch windows, ~a rows~a"
            (string-join (map leg-name legs) ", then ") workers accumulate rows
            (if generator? ", the loader's own #:generator" "")))

  (define (order-case c . legs)
    (test-case (case-name c legs)
      (check-chain c legs)))

  (for* ([workers (in-list '(0 1 2))]
         [epoch (in-range epochs)]
         [batch (in-range batches)])
    (order-case (config workers #t 2 16) (list 'fail epoch batch)))

  (for* ([generator? (in-list '(#f #t))]
         [epoch (in-range epochs)]
         [workers-batch (in-list '((0 0) (1 6) (2 4)))])
    (match-define (list workers batch) workers-batch)
    (order-case (config workers generator? 1 16) (list 'fail epoch batch)))

  (for* ([epoch (in-range epochs)]
         [workers-batch (in-list '((0 1) (1 7) (2 5)))])
    (match-define (list workers batch) workers-batch)
    (order-case (config workers #f 2 16) (list 'fail epoch batch)))

  (for ([generator? (in-list '(#f #t))])
    (order-case (config 0 generator? 1 15) '(fail 0 7)))

  (for ([fetch (in-list (list (list (config 0 #t 1 16) 0 0)
                              (list (config 0 #f 1 16) 1 0)
                              (list (config 0 #t 1 15) 0 7)
                              (list (config 1 #t 1 16) 0 6)
                              (list (config 1 #t 2 16) 0 7)
                              (list (config 1 #t 2 16) 1 0)
                              (list (config 1 #f 2 16) 1 7)
                              (list (config 2 #t 2 16) 0 4)
                              (list (config 2 #t 2 16) 1 5)))])
    (match-define (list c epoch batch) fetch)
    (order-case c (list 'fetch epoch batch)))

  (for ([chain (in-list (list (list (config 0 #t 4 15) '(fail 0 7) '(fail 0 5))
                              (list (config 0 #t 4 15) '(fail 0 7) '(fail 0 4))
                              (list (config 1 #t 4 16) '(fail 0 7) '(fail 0 5))
                              (list (config 0 #t 4 16) '(fail 0 7) '(fail 0 5))
                              (list (config 0 #t 4 15) '(fail 0 7) '(save 0 5))
                              (list (config 1 #t 4 16) '(fail 0 7) '(save 0 5))
                              (list (config 0 #t 4 15) '(fail 0 7) '(save 0 5) '(fail 0 6))
                              (list (config 1 #t 4 16) '(fail 0 7) '(fail 0 5) '(fail 0 4))
                              (list (config 0 #t 4 15) '(fail 0 7) '(save 1 1))
                              (list (config 1 #t 4 16) '(fail 0 7) '(fetch 1 0))
                              (list (config 0 #t 4 16) '(old 0 7) '(fail 0 5))
                              (list (config 0 #f 4 16) '(old 0 7) '(fail 0 5))
                              (list (config 1 #t 4 16) '(old 0 7) '(fail 0 5))
                              (list (config 0 #t 4 15) '(old 0 7) '(fail 0 5) '(fail 0 4))
                              (list (config 0 #t 1 16) '(old 0 6) '(fail 0 6))))])
    (apply order-case chain))

  (test-case "#630: a malformed batches_drawn is refused before any hook, naming the key"
    (with-temporary-directory (dir #:template "drawn-~a")
      (for ([refused (in-list '(("window-start" "yes") ("window-start" 1.0) ("window-start" 0)
                                ("window-start" 5) ("batch-end" 1) (#f 1)))]
            [k (in-naturals)])
        (match-define (list resumes-as v) refused)
        (define phase-edits
          (if resumes-as
              (list (loop-edit "phase" "exception") (loop-edit "resumes_as" resumes-as))
              '()))
        (define path
          (mid-epoch-file dir (format "~a.ckpt" k)
                          #:edits (append phase-edits (list (loop-edit "batches_drawn" v)))))
        (check-refused-before-any-hook #rx"cannot be resumed.*key: \"loops.fit_loop.batches_drawn"
                                       path (toy-loader 8)
                                       (format "batches_drawn as ~e, resuming as ~a" v
                                               (or resumes-as "saved"))))))

  (test-case "#630: a file without batches_drawn resumes as if the saved batch was drawn"
    (define c (config 1 #t 2 16))
    (match-define (straight-run order draws _) (straight c))
    (define (resumed-from drawn)
      (with-temporary-directory (dir #:template "undrawn-~a")
        (define-values (_failed path)
          (stopped-leg! c dir 0 #f '(fetch 0 6)
                        #:edits (list (loop-edit "batches_drawn" drawn)
                                      without-resume-rng)))
        (check-equal? (drawn-entry path) drawn)
        (define resumed (make-world c 12345))
        (void (fit-world! resumed c #:ckpt-path path))
        (list (trained resumed) (loader-draws resumed))))
    (define as-if-drawn (resumed-from 7))
    (check-equal? (resumed-from removed) as-if-drawn)
    (match-define (list resumed-order resumed-draws) as-if-drawn)
    (check-equal? (take resumed-order 2) (~> order (drop 6) (take 2)) "the failed epoch's batches")
    (check-not-equal? resumed-draws draws "the seventh batch's draw shows")))
