#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/format ~a)
           (only-in racket/list append*)
           (only-in racket/sequence sequence->list)
           rackunit
           (only-in "../foreign.rkt" requires-grad?)
           (only-in "../main.rkt" * copy! cpu-device device full narrow ones zeros)
           (only-in "../nn.rkt" parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/prediction-world.rkt"
                    Answering dtypes files-in index-name index-of inputs named-entries
                    shaped-outputs shard-bytes shard-files)
           (only-in "private/safetensors-reader.rkt" safetensors-metadata read-safetensors)
           (only-in "private/within.rkt" bounded-test))

  (define (seen v) (comparable v #:hash-kinds? #t))

  (define (read-back dir) (sequence->list (in-predictions dir)))

  (define (predicted tr dir #:batches [n 5] #:size [size 64] #:exists [exists 'error])
    (predict tr (inputs n)
             #:callbacks (list (prediction-writer dir #:max-shard-size size #:exists exists))))

  (define (check-kept tr #:batches [n 5] #:size [size 64])
    (with-temporary-directory (dir #:template "predictions-~a")
      (define kept (predicted tr dir #:batches n #:size size))
      (check-equal? (seen (read-back dir)) (seen kept))))

  (define (answering answer)
    (Answering (lambda (_net i x) (answer i x))))

  (define (outputs-only answer)
    (answering (lambda (i _x) (answer i))))

  (bounded-test "P1: the files read back as what predict returns, after a real fit"
    (define tr (Answering (lambda (net _i x) (net x))))
    (void (fit tr (inputs 4) #:max-epochs 1 #:logger #f))
    (check-kept tr)
    (check-kept (Answering (lambda (net _i x) (list (net x) (* 2 x)))))
    (check-kept (Answering (lambda (net _i x) (hasheq 'logits (net x) 'input x)))))

  (bounded-test "P1: every dtype, as tensors, lists and hashes, of every layout"
    (for ([dt (in-list dtypes)])
      (define count (length (shaped-outputs 0 dt)))
      (check-kept #:batches count
                  (outputs-only (lambda (i) (cdr (list-ref (shaped-outputs i dt) i)))))
      (check-kept (outputs-only (lambda (i) (map cdr (shaped-outputs i dt)))))
      (check-kept (outputs-only (lambda (i) (make-immutable-hasheq (shaped-outputs i dt)))))))

  (bounded-test "P1: outputs of a different form in every batch, and more than ten of each"
    (define (row n) (full (* 1.0 n) 1 #:dtype 'float32))
    (check-kept #:batches 24
                (outputs-only
                 (lambda (i)
                   (case (modulo i 4)
                     [(0) (row i)]
                     [(1) (for/list ([k (in-range 12)]) (row (+ i k)))]
                     [(2) (hasheq 'a (row i) 'b (zeros 0))]
                     [(3) '()])))))

  (bounded-test "P1: keys with dots, keys that look like indices, and empty outputs"
    (define one (ones 1))
    (define two (full 2.0 2))
    (define outputs
      (list one
            (list one)
            (hasheq '|0| one)
            (hasheq '|0| one '|1| two)
            (hasheq '|1| one)
            (hasheq '|0| one '|00| two)
            (hasheq '|0| one 'a two)
            (hasheq '|0.a| one 'a.b two 'a one '|a.| two '|.a| one)
            (hasheq '|| one)
            (hasheq '__metadata__ one '|7| two)
            (hasheq '|a b\n"\\/| one 'λ two '|𝔸| one)
            '()
            (hasheq)
            (list one two)))
    (check-kept #:batches (length outputs) (outputs-only (lambda (i) (list-ref outputs i))))
    (check-kept #:batches 3 (outputs-only (lambda (_i) '())))
    (check-kept #:batches 3 (outputs-only (lambda (_i) (hasheq)))))

  (bounded-test "P1: a hash reads back as a hasheq whatever its kind"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define kept (predicted (outputs-only (lambda (_i) (hash 'a (ones 1)))) dir))
      (check-true (andmap hash-eq? (read-back dir)))
      (check-equal? (comparable (read-back dir)) (comparable kept))))

  (bounded-test "P1: a hash keyed by symbols that are not interned reads back as a hash"
    (define one (ones 1))
    (define two (full 2.0 2))
    (define outputs
      (list (hasheq (string->uninterned-symbol "0") one)
            (hasheq (string->unreadable-symbol "0") one)
            (hasheq '|0| one (string->uninterned-symbol "1") two)
            (hash (string->uninterned-symbol "1") two (string->unreadable-symbol "0") one)))
    (define interned
      (list (hasheq '|0| one)
            (hasheq '|0| one)
            (hasheq '|0| one '|1| two)
            (hasheq '|0| one '|1| two)))
    (with-temporary-directory (dir #:template "predictions-~a")
      (void (predicted (outputs-only (lambda (i) (list-ref outputs i))) dir
                       #:batches (length outputs)))
      (check-equal? (seen (read-back dir)) (seen interned))))

  (bounded-test "P1: a buffer the step refills is written as it was at its batch"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define buffer (zeros 4))
      (define (refilled i _x)
        (copy! buffer (full (* 1.0 i) 4 #:dtype 'float32))
        (list buffer (narrow buffer 0 1 2)))
      (void (predicted (answering refilled) dir #:size 4096))
      (check-equal? (seen (read-back dir))
                    (seen (for/list ([i (in-range 5)])
                            (list (full (* 1.0 i) 4 #:dtype 'float32)
                                  (full (* 1.0 i) 2 #:dtype 'float32)))))))

  (bounded-test "P1: a parameter is written, and reads back on the CPU without a gradient"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define tr (Answering (lambda (net _i _x) (parameters net))))
      (check-equal? (seen (predicted tr dir)) (seen (read-back dir)))
      (for* ([p (in-predictions dir)] [t (in-list p)])
        (check-equal? (device t) (cpu-device))
        (check-false (requires-grad? t)))))

  (define sizes (list 0 4 12 1 7 0 40 3 3 3 8 0 0 25 2))

  (define (sized-outputs i)
    (define n (list-ref sizes i))
    (if (even? i)
        (zeros n)
        (hasheq 'a (full (* 1.0 i) n #:dtype 'float32) 'b (full i n #:dtype 'uint8))))

  (define (sized-prediction dir limit)
    (predicted (outputs-only sized-outputs) dir #:batches (length sizes) #:size limit))

  (bounded-test "P2: the shard size changes no output"
    (define expected (seen (for/list ([i (in-range (length sizes))]) (sized-outputs i))))
    (for ([limit '(1 15 16 17 48 60 61 200 1000000)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (void (sized-prediction dir limit))
        (check-equal? (seen (read-back dir)) expected (~a limit)))))

  (define (batches-in dir name)
    (for/hash ([entry (in-hash-keys (read-safetensors (build-path dir name)))])
      (values (car (regexp-match #rx"^[0-9]+" entry)) #t)))

  (bounded-test "P3: a shard is within the limit or one batch, and no two adjacent ones fit in one"
    (for ([limit '(1 15 16 17 48 60 61 200 1000000)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (void (sized-prediction dir limit))
        (define names (shard-files dir))
        (define bytes-of (for/list ([name (in-list names)]) (shard-bytes dir name)))
        (for ([size (in-list bytes-of)] [name (in-list names)])
          (check-true (or (<= size limit) (= 1 (hash-count (batches-in dir name))))
                      (format "~a at ~a holds ~a" name limit size)))
        (for ([a (in-list bytes-of)] [b (in-list (cdr bytes-of))])
          (check-true (> (+ a b) limit) (format "~a and ~a at ~a" a b limit))))))

  (bounded-test "P3: a shard of exactly the limit holds every batch that fits"
    (for ([(limit shards) (in-hash (hash 31 3 32 2 33 2 47 2 48 1))])
      (with-temporary-directory (dir #:template "predictions-~a")
        (void (predicted (outputs-only (lambda (_i) (ones 4))) dir #:batches 3 #:size limit))
        (check-equal? (length (shard-files dir)) shards (~a limit)))))

  (bounded-test "P4: the index lists every entry once, with the totals"
    (for ([limit '(1 48 1000000)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (define kept (sized-prediction dir limit))
        (define index (index-of dir))
        (define entries (named-entries kept))
        (define weight-map (hash-ref index 'weight_map))
        (check-equal? (sort (hash-keys index) symbol<?) '(metadata weight_map))
        (check-equal? (hash-remove (hash-ref index 'metadata) 'run)
                      (hasheq 'total_size (for/sum ([name (in-list (shard-files dir))])
                                            (shard-bytes dir name))
                              'batches (length sizes)
                              'entries (for/list ([i (in-range (length sizes))])
                                         (if (even? i) 1 2))))
        (check-equal? (sort (map symbol->string (hash-keys weight-map)) string<?)
                      (sort (map car entries) string<?))
        (define stored
          (for/hash ([name (in-list (shard-files dir))])
            (values name (read-safetensors (build-path dir name)))))
        (check-equal? (for/sum ([held (in-hash-values stored)]) (hash-count held))
                      (length entries))
        (for ([(name t) (in-dict entries)])
          (define file (hash-ref weight-map (string->symbol name)))
          (check-equal? (host-bytes (hash-ref (hash-ref stored file) name)) (host-bytes t) name)))))

  (bounded-test "P4: the files and names the manual gives, and no other file"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define (answer i)
        (case i
          [(0) (ones 2)]
          [(1) (list (ones 1) (ones 1))]
          [(2) (hasheq 'logits (ones 2))]))
      (void (predicted (outputs-only answer) dir #:batches 3 #:size 8))
      (check-equal? (files-in dir)
                    (list "predictions-00001.safetensors" "predictions-00002.safetensors"
                          "predictions-00003.safetensors" index-name))
      (define index (index-of dir))
      (define run (hash-ref (hash-ref index 'metadata) 'run))
      (check-regexp-match #px"^[0-9a-f]{32}$" run)
      (for ([name (in-list (shard-files dir))])
        (check-equal? (safetensors-metadata (build-path dir name)) (hasheq 'run run)))
      (check-equal? index
                    (hasheq 'metadata
                            (hasheq 'run run 'total_size 24 'batches 3 'entries '(1 2 1))
                            'weight_map (hasheq '|0| "predictions-00001.safetensors"
                                                '|1.0| "predictions-00002.safetensors"
                                                '|1.1| "predictions-00002.safetensors"
                                                '|2.logits| "predictions-00003.safetensors")))))

  (bounded-test "#:limit-predict-batches counts and writes only the batches that ran"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define kept
        (predict (answering (lambda (_i x) x)) (inputs 6) #:limit-predict-batches 2
                 #:callbacks (list (prediction-writer dir))))
      (check-equal? (length kept) 2)
      (check-equal? (hash-ref (hash-ref (index-of dir) 'metadata) 'batches) 2)
      (check-equal? (seen (read-back dir)) (seen kept))))

  (bounded-test "without #:return-predictions? the result is void and the files are the same"
    (define tr (answering (lambda (_i x) x)))
    (with-temporary-directory (dir #:template "predictions-~a")
      (define kept (predict tr (inputs 3)))
      (check-pred void? (predict tr (inputs 3) #:return-predictions? #f
                                 #:callbacks (list (prediction-writer dir))))
      (check-equal? (seen (read-back dir)) (seen kept)))
    (check-pred void? (predict tr (inputs 3) #:return-predictions? #f))
    (check-equal? (seen (predict tr (inputs 3) #:return-predictions? #t))
                  (seen (predict tr (inputs 3)))))

  (bounded-test "in-predictions restarts, nests, and yields batches numerically"
    (with-temporary-directory (dir #:template "predictions-~a")
      (void (predicted (outputs-only (lambda (i) (full (* 1.0 i) 1 #:dtype 'float32)))
                       dir #:batches 12 #:size 8))
      (define ps (in-predictions dir))
      (define (numbers v) (map host-bytes v))
      (define expected
        (for/list ([i (in-range 12)])
          (host-bytes (full (* 1.0 i) 1 #:dtype 'float32))))
      (check-equal? (numbers (sequence->list ps)) expected)
      (check-equal? (numbers (sequence->list ps)) expected)
      (define pairs (for*/list ([p ps] [q ps]) (list (host-bytes p) (host-bytes q))))
      (check-equal? pairs (for*/list ([p (in-list expected)] [q (in-list expected)]) (list p q)))))

  (define (open-files c super)
    (append* (for/list ([v (in-list (custodian-managed-list c super))])
               (cond
                 [(custodian? v) (open-files v super)]
                 [(file-stream-port? v) (list v)]
                 [else '()]))))

  (bounded-test "in-predictions stopped early leaves no file open"
    (with-temporary-directory (dir #:template "predictions-~a")
      (void (predicted (outputs-only (lambda (_i) (ones 4))) dir))
      (define outer (current-custodian))
      (define inner (make-custodian outer))
      (define during '())
      (parameterize ([current-custodian inner])
        (for ([p (in-predictions dir)] [i (in-range 2)])
          (set! during (open-files inner outer))))
      (check-equal? during '())
      (check-equal? (open-files inner outer) '())
      (custodian-shutdown-all inner)))

  (bounded-test "a relative directory is the one at the constructor's call"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb
        (parameterize ([current-directory dir]) (prediction-writer (build-path "a" "b"))))
      (define kept (predict (answering (lambda (_i x) x)) (inputs 2) #:callbacks (list cb)))
      (define ps (parameterize ([current-directory dir]) (in-predictions (build-path "a" "b"))))
      (check-equal? (seen (sequence->list ps)) (seen kept))))

  (bounded-test "fit, validate and test neither read nor make the directory"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define tr (answering (lambda (_i x) x)))
      (define callbacks (list (prediction-writer (build-path dir "out"))))
      (void (fit tr (inputs 2) #:val (inputs 2) #:max-epochs 1 #:logger #f #:callbacks callbacks)
            (validate tr (inputs 2) #:logger #f #:callbacks callbacks)
            (test tr (inputs 2) #:logger #f #:callbacks callbacks))
      (check-equal? (files-in dir) '())))

  (test-case "a bad argument blames the caller"
    (for ([make (in-list (list (lambda () (prediction-writer 5))
                               (lambda () (prediction-writer "d" #:max-shard-size 0))
                               (lambda () (prediction-writer "d" #:exists 'append))
                               (lambda () (in-predictions 5))
                               (lambda ()
                                 (predict (outputs-only void) (inputs 1)
                                          #:return-predictions? 'no))))])
      (check-exn (blames-caller? "prediction-writer-test") make))
    (check-true (prediction-writer? (prediction-writer "d")))
    (check-false (prediction-writer? 5)))

  (test-case "prediction/c takes tensors, lists of them and immutable hashes of them"
    (define one (ones 1))
    (for ([v (in-list (list one '() (list one one) (hasheq) (hasheq 'a one) (hash 'a one)))])
      (check-true (prediction/c v)))
    (for ([v (in-list (list "text" 1 #f (void) (list one 1) (list (list one)) (hasheq 'a 1)
                            (hash "a" one) (make-hasheq (list (cons 'a one))) (vector one)))])
      (check-false (prediction/c v)))))
