#lang racket/base

(module+ test
  (require (only-in json write-json)
           (only-in racket/file display-to-file file->bytes)
           (only-in racket/match match-define)
           (only-in racket/sequence sequence->list)
           rackunit
           (only-in "../main.rkt" full manual-seed! ones randn tensor->bytes with-no-grad)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/prediction-world.rkt"
                    Answering files-in index-name index-of inputs shard-files shard-name)
           (only-in "private/within.rkt" bounded-test))

  (define ((numbered from) i) (full (* 1.0 (+ from i)) 4 #:dtype 'float32))

  (define batch-bytes 16)

  (define (write! dir #:answer [answer (numbered 0)] #:batches [n 6] #:size [size (* 3 batch-bytes)]
                  #:exists [exists 'error] #:after [after '()] #:ckpt-path [ckpt-path #f])
    (predict (Answering (lambda (_net i _x) (answer i))) (inputs n)
             #:return-predictions? #f
             #:ckpt-path ckpt-path
             #:callbacks (cons (prediction-writer dir #:max-shard-size size #:exists exists)
                               after)))

  (define (read-back dir)
    (comparable (sequence->list (in-predictions dir))))

  (define (answers answer n)
    (comparable (build-list n answer)))

  (define (outcome thunk)
    (with-handlers ([exn:fail? exn-message]) (thunk)))

  (define (interleaved dir pause-at exists size)
    (define paused (make-semaphore))
    (define resume (make-semaphore))
    (define (pausing i)
      (when (= i pause-at)
        (semaphore-post paused)
        (semaphore-wait resume))
      ((numbered 0) i))
    (define first-run
      (thread (lambda ()
                (outcome (lambda () (write! dir #:answer pausing #:exists exists #:size size))))))
    (semaphore-wait paused)
    (define (finish-first! _r)
      (semaphore-post resume)
      (thread-wait first-run))
    (outcome (lambda ()
               (write! dir #:answer (numbered 100) #:exists 'replace #:size size
                       #:after (list (lambda-callback #:on-predict-start finish-first!)))))
    (outcome (lambda () (read-back dir))))

  (bounded-test "two runs writing one directory never read back as a mixture"
    (define whole (list (answers (numbered 0) 6) (answers (numbered 100) 6)))
    (define outcomes
      (for*/list ([exists '(error replace)] [held '(1 2 3)] [pause-at (in-range 6)])
        (with-temporary-directory (dir #:template "predictions-~a")
          (define seen
            (with-no-grad (interleaved dir pause-at exists (* held batch-bytes))))
          (check-true (or (string? seen) (and (member seen whole) #t))
                      (format "~a, ~a batches a file, paused at ~a: ~s" exists held pause-at seen))
          seen)))
    (check-not-false (for/or ([seen (in-list outcomes)])
                       (and (string? seen) (regexp-match? #rx"different predicts" seen)))
                     "some interleaving leaves the files of two runs under one index"))

  (define (run-of dir)
    (hash-ref (hash-ref (index-of dir) 'metadata) 'run))

  (define (draws)
    (list (random 1000000) (tensor->bytes (randn 4))))

  (bounded-test "each predict has its own run id, and writing draws from no seeded generator"
    (define (after-predict callbacks)
      (manual-seed! 7)
      (random-seed 7)
      (void (predict (Answering (lambda (_net i _x) ((numbered 0) i))) (inputs 3)
                     #:callbacks callbacks))
      (draws))
    (define expected (after-predict '()))
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb (prediction-writer dir #:exists 'replace))
      (define runs
        (for/list ([_ (in-range 3)])
          (check-equal? (after-predict (list cb)) expected)
          (run-of dir)))
      (check-equal? (length runs) 3)
      (for ([run (in-list runs)] [k (in-naturals)])
        (check-false (member run (list-tail runs (add1 k)))))))

  (bounded-test "a directory rewritten while it is read raises"
    (define (longer i) (hasheq 'a-much-longer-name ((numbered 100) i)))
    (for* ([answer (list longer (numbered 100))] [held '(1 2 3 6)])
      (define size (* held batch-bytes))
      (with-temporary-directory (dir #:template "predictions-~a")
        (write! dir #:size size)
        (define-values (more? next) (sequence-generate (in-predictions dir)))
        (check-equal? (comparable (for/list ([_ (in-range 2)] #:when (more?)) (next)))
                      (answers (numbered 0) 2))
        (write! dir #:answer answer #:size size #:exists 'replace)
        (check-exn #rx"in-predictions: .*different predicts.*predictions-0000"
                   (lambda () (when (more?) (next)))
                   (format "~a batches a file" held)))))

  (define-trainer Wide (net)
    (define-init () (set! net (Linear 3 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net (ones 2 3)) y)))

  (define (contents dir)
    (for/list ([name (in-list (files-in dir))])
      (cons name (file->bytes (build-path dir name)))))

  (bounded-test "'replace keeps the earlier predictions when the checkpoint does not load"
    (with-temporary-directory (root #:template "predictions-~a")
      (define wide (build-path root "wide.ckpt"))
      (define garbage (build-path root "garbage.ckpt"))
      (display-to-file "garbage" garbage)
      (void (fit (Wide) (inputs 1) #:max-epochs 1 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-end (lambda (r) (save-checkpoint! r wide))))))
      (define dir (build-path root "out"))
      (write! dir)
      (define before (contents dir))
      (for ([path (list wide garbage (build-path root "none.ckpt"))])
        (check-exn exn:fail? (lambda () (write! dir #:exists 'replace #:ckpt-path path)))
        (check-equal? (contents dir) before (path->string path)))
      (check-equal? (read-back dir) (answers (numbered 0) 6))))

  (define (call-with-dangling-link name proc)
    (with-temporary-directory (root #:template "predictions-~a")
      (define dir (build-path root "out"))
      (define target (build-path root "elsewhere"))
      (define (link! . _) (make-file-or-directory-link target (build-path dir name)))
      (make-directory dir)
      (proc dir link!)
      (check-false (file-exists? target) name)))

  (bounded-test "a dangling link under a file's name is not followed out of the directory"
    (for ([name (list (shard-name 1) (shard-name 2) index-name)])
      (call-with-dangling-link
       name
       (lambda (dir link!)
         (link!)
         (check-exn #rx"prediction-writer: .*holds predictions" (lambda () (write! dir)))
         (check-equal? (files-in dir) (list name))
         (write! dir #:exists 'replace)
         (check-false (link-exists? (build-path dir name)))
         (check-equal? (read-back dir) (answers (numbered 0) 6))))
      (call-with-dangling-link
       name
       (lambda (dir link!)
         (define linking (lambda-callback #:on-predict-start link!))
         (check-exn #rx"prediction-writer: .*another writer"
                    (lambda () (write! dir #:after (list linking))))))))

  (define (rewrite-index! dir proc)
    (define index (proc (index-of dir)))
    (call-with-output-file (build-path dir index-name) #:exists 'truncate
      (lambda (out) (write-json index out))))

  (define ((in-metadata key proc) index)
    (hash-update index 'metadata (lambda (metadata) (hash-update metadata key proc))))

  (define ((in-weight-map proc) index)
    (hash-update index 'weight_map proc))

  (define (varied i)
    (case i
      [(0 3) ((numbered 0) i)]
      [(1 4) (list (ones 1) (ones 1))]
      [(2) (hasheq 'a (ones 1) 'b (ones 1))]
      [(5) '()]))

  (define (check-index-refused proc rx #:size [size 64])
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir #:answer varied #:size size)
      (rewrite-index! dir proc)
      (check-exn rx (lambda () (in-predictions dir)))))

  (define malformed #rx"in-predictions: .*index is malformed")

  (bounded-test "an entry dropped from the index raises before the first output"
    (for* ([size '(1 24 1000)] [name '(|0| |1.0| |1.1| |2.a| |2.b| |3| |4.1|)])
      (check-index-refused (in-weight-map (lambda (files) (hash-remove files name))) malformed
                           #:size size)))

  (bounded-test "an index whose batch count, entry counts or run id are wrong is malformed"
    (define huge (expt 10 15))
    (for ([proc (list (in-metadata 'batches (lambda (_) huge))
                      (in-metadata 'batches add1)
                      (in-metadata 'batches (lambda (n) (* 1.0 n)))
                      (in-metadata 'entries (lambda (_) huge))
                      (in-metadata 'entries cdr)
                      (in-metadata 'entries (lambda (counts) (append counts '(0))))
                      (in-metadata 'entries reverse)
                      (in-metadata 'run (lambda (_) 5))
                      (in-metadata 'run (lambda (_) ""))
                      (lambda (index)
                        (hash-update index 'metadata
                                     (lambda (metadata) (hash-remove metadata 'run)))))])
      (check-index-refused proc malformed)))

  (bounded-test "a file whose entries are not the index's raises at its first batch"
    (define (check-file-refused proc rx)
      (with-temporary-directory (dir #:template "predictions-~a")
        (write! dir #:answer varied #:size 1000)
        (rewrite-index! dir proc)
        (define-values (more? next) (sequence-generate (in-predictions dir)))
        (check-exn rx (lambda () (when (more?) (next))))))
    (define dropped (in-weight-map (lambda (files) (hash-remove files '|2.b|))))
    (define recounted (in-metadata 'entries (lambda (_) '(1 2 1 1 2 0))))
    (check-file-refused (lambda (index) (recounted (dropped index)))
                        #rx"in-predictions: .*does not give it.*\"2.b\"")
    (define (renamed files) (hash-set (hash-remove files '|2.b|) '|2.c| (hash-ref files '|2.b|)))
    (check-file-refused (in-weight-map renamed) #rx"in-predictions: .*lacks an entry.*\"2.c\""))

  (bounded-test "a file from another predict, or with no run id, raises"
    (with-temporary-directory (root #:template "predictions-~a")
      (match-define (list one two) (for/list ([name '("one" "two")]) (build-path root name)))
      (write! one)
      (write! two)
      (check-equal? (shard-files one) (shard-files two))
      (define shard (build-path one (shard-name 2)))
      (define own (file->bytes shard))
      (define foreign (file->bytes (build-path two (shard-name 2))))
      (define anonymous (regexp-replace #rx#"\"run\"" own #"\"ran\""))
      (for ([bstr (list foreign anonymous)])
        (call-with-output-file shard #:exists 'truncate (lambda (out) (write-bytes bstr out)))
        (check-exn #rx"in-predictions: .*different predicts.*predictions-00002"
                   (lambda () (read-back one)))))))
