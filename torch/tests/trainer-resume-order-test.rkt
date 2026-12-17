#lang racket/base

(module+ test
  (require (only-in racket/list append* drop range take)
           (only-in racket/match match match-define)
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
                    check-refused-before-any-hook edit-at mid-epoch-file removed reshaping)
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
    (reverse (unbox (world-seen w))))

  (define (loader-draws w)
    (host-bytes (match (world-generator w)
                  [#f (rng-state)]
                  [g (generator-state g)])))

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

  (define (failed-file! c dir epoch batch fetch? #:edits [edits '()])
    (define at (+ (* epoch batches) batch))
    (define order (straight-run-order (straight c)))
    (define target (list-ref order at))
    (define w
      (cond
        [fetch?
         (check-false (member target (take order at)) "no batch before holds the failing one's")
         (make-world c 0 #:collate (failing-collate target))]
        [else (make-world c 0)]))
    (define callbacks
      (append edits
              (list (on-exception-checkpoint #:dirpath dir))
              (if fetch? '() (list (failing-at epoch batch)))))
    (check-exn #rx"planned" (lambda () (fit-world! w c #:callbacks callbacks)))
    (values w (build-path dir "on_exception.ckpt")))

  (define (check-order-resume c epoch batch #:fetch? [fetch? #f])
    (match-define (straight-run order draws steps) (straight c))
    (with-temporary-directory (dir #:template "order-~a")
      (define-values (failed path) (failed-file! c dir epoch batch fetch?))
      (check-equal? (~> path read-checkpoint fit-loop (hash-ref "batch_fetched")) (not fetch?))
      (define resumed (make-world c 12345))
      (define r (fit-world! resumed c #:ckpt-path path))
      (define window-start (- batch (modulo batch (config-accumulate c))))
      (define restart (+ (* epoch batches) window-start))
      (check-equal? (trained resumed) (drop order restart) "the batches from the restart on")
      (check-equal? (~> (append (take (drop (trained failed) (* epoch batches)) window-start)
                                (take (trained resumed) (- batches window-start)))
                        append*
                        (sort <))
                    (range (config-rows c))
                    "each sample once in the failed epoch")
      (check-equal? (loader-draws resumed) draws "the loader's draws")
      (check-equal? (run-global-step r) steps)
      (check-equal? (live-worker-count #:wait 5) 0 "a worker outlived the fits")))

  (define (case-name c epoch batch fetch?)
    (match-define (config workers generator? accumulate rows) c)
    (format "#630: a failure ~a batch ~a of epoch ~a, #:workers ~a, ~a-batch windows, ~a rows~a"
            (if fetch? "fetching" "at") batch epoch workers accumulate rows
            (if generator? ", the loader's own #:generator" "")))

  (define (order-case c epoch batch #:fetch? [fetch? #f])
    (test-case (case-name c epoch batch fetch?)
      (check-order-resume c epoch batch #:fetch? fetch?)))

  (for* ([workers (in-list '(0 1 2))]
         [epoch (in-range epochs)]
         [batch (in-range batches)])
    (order-case (config workers #t 2 16) epoch batch))

  (for* ([generator? (in-list '(#f #t))]
         [epoch (in-range epochs)]
         [workers-batch (in-list '((0 0) (1 6) (2 4)))])
    (match-define (list workers batch) workers-batch)
    (order-case (config workers generator? 1 16) epoch batch))

  (for* ([epoch (in-range epochs)]
         [workers-batch (in-list '((0 1) (1 7) (2 5)))])
    (match-define (list workers batch) workers-batch)
    (order-case (config workers #f 2 16) epoch batch))

  (for ([generator? (in-list '(#f #t))])
    (order-case (config 0 generator? 1 15) 0 7))

  (for ([fetch (in-list (list (list (config 0 #t 1 16) 0 0)
                              (list (config 0 #f 1 16) 1 0)
                              (list (config 0 #t 1 15) 0 7)
                              (list (config 1 #t 1 16) 0 6)
                              (list (config 1 #t 2 16) 0 7)
                              (list (config 1 #f 2 16) 1 7)
                              (list (config 2 #t 2 16) 0 4)
                              (list (config 2 #t 2 16) 1 5)))])
    (match-define (list c epoch batch) fetch)
    (order-case c epoch batch #:fetch? #t))

  (define (exception-edit key v)
    (reshaping key (edit-at (list "loops" "fit_loop" key) v)))

  (test-case "#630: a malformed batch_fetched is refused before any hook, naming the key"
    (with-temporary-directory (dir #:template "fetched-~a")
      (for ([v (in-list (list "yes" 1))] [k (in-naturals)])
        (define path
          (mid-epoch-file dir (format "~a.ckpt" k)
                          #:edits (list (exception-edit "phase" "exception")
                                        (exception-edit "resumes_as" "window-start")
                                        (exception-edit "batch_fetched" v))))
        (check-refused-before-any-hook #rx"cannot be resumed.*key: \"loops.fit_loop.batch_fetched"
                                       path (toy-loader 8) (format "batch_fetched as ~e" v)))))

  (test-case "#630: an exception file without batch_fetched resumes as if the batch was fetched"
    (define c (config 1 #t 2 16))
    (match-define (straight-run order draws _) (straight c))
    (with-temporary-directory (dir #:template "unfetched-~a")
      (define-values (_failed path)
        (failed-file! c dir 0 7 #t #:edits (list (exception-edit "batch_fetched" removed))))
      (check-false (~> path read-checkpoint fit-loop (hash-has-key? "batch_fetched")))
      (define resumed (make-world c 12345))
      (void (fit-world! resumed c #:ckpt-path path))
      (check-equal? (trained resumed) (drop order 6))
      (check-equal? (loader-draws resumed) draws))))
