#lang racket/base

(module+ test
  (require (only-in racket/file display-to-file file->bytes make-directory*)
           (only-in racket/list remove-duplicates)
           (only-in racket/sequence sequence->list)
           rackunit
           (only-in "../main.rkt" * full ones)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/prediction-world.rkt"
                    Answering files-in index-name inputs shard-files shard-name)
           (only-in "private/safetensors-reader.rkt" read-safetensors)
           (only-in "private/within.rkt" bounded-test))

  (define (answering answer)
    (Answering (lambda (_net i _x) (answer i))))

  (define (numbered i) (full (* 1.0 i) 4 #:dtype 'float32))

  (define batch-bytes 16)

  (define (write! dir #:answer [answer numbered] #:batches [n 5] #:size [size batch-bytes]
                  #:exists [exists 'error] #:before [before '()] #:after [after '()])
    (predict (answering answer) (inputs n)
             #:return-predictions? #f
             #:callbacks (append before
                                 (list (prediction-writer dir #:max-shard-size size
                                                          #:exists exists))
                                 after)))

  (define (read-back dir)
    (comparable (sequence->list (in-predictions dir))))

  (define (expected n)
    (comparable (build-list n numbered)))

  (define (check-incomplete dir shards)
    (check-equal? (files-in dir) (build-list shards (lambda (k) (shard-name (add1 k)))))
    (for ([k (in-range shards)])
      (check-equal? (comparable (read-safetensors (build-path dir (shard-name (add1 k)))))
                    (hash (number->string k) (car (comparable (list (numbered k)))))))
    (check-exn #rx"in-predictions: .*index" (lambda () (in-predictions dir))))

  (define ((failing-at k fail!) i)
    (when (= i k) (fail!))
    (numbered i))

  (define (fail!) (error 'step "planned failure"))
  (define (break!) (break-thread (current-thread)) (sleep 0) (sync never-evt))

  (bounded-test "P5: a failing step leaves whole shards, no index and no temporary file"
    (for ([k (in-range 5)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (check-exn #rx"planned failure"
                   (lambda () (write! dir #:answer (failing-at k fail!))))
        (check-incomplete dir (max 0 (sub1 k))))))

  (bounded-test "P5: a break in a step does the same"
    (for ([k '(0 2 4)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (check-exn exn:break? (lambda () (write! dir #:answer (failing-at k break!))))
        (check-incomplete dir (max 0 (sub1 k))))))

  (bounded-test "P5: a later callback failing at the epoch's end, before the writer, leaves no index"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define failing (lambda-callback #:on-predict-epoch-end (lambda (_r) (fail!))))
      (check-exn #rx"planned failure" (lambda () (write! dir #:before (list failing))))
      (check-incomplete dir 4)))

  (define (call-with-file-guard guard! thunk)
    (define (check! _who path modes)
      (when path
        (define-values (_dir name _dir?) (split-path path))
        (guard! (path->string name) modes)))
    (parameterize ([current-security-guard
                    (make-security-guard (current-security-guard) check! void)])
      (thunk)))

  (define (temporary? name) (regexp-match? #rx"[.]tmp$" name))

  (bounded-test "P5: a file takes its name only from a temporary one already written"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define named '())
      (define (note! name modes)
        (when (and (memq 'write modes) (regexp-match? #rx"^predictions" name))
          (set! named (cons (cons name (length (filter temporary? (files-in dir)))) named))))
      (call-with-file-guard note! (lambda () (write! dir #:batches 2)))
      (check-equal? (reverse named)
                    (list (cons (shard-name 1) 1) (cons (shard-name 2) 1) (cons index-name 1)))))

  (define (blocking dir name)
    (lambda-callback #:on-predict-start
                     (lambda (_r) (make-directory* (build-path dir name "inside")))))

  (bounded-test "P5: a shard or an index that cannot be put in place leaves no temporary file"
    (for ([name (list (shard-name 1) (shard-name 3) (shard-name 5) index-name)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (check-exn exn:fail:filesystem?
                   (lambda () (write! dir #:before (list (blocking dir name)))))
        (check-equal? (filter temporary? (files-in dir))
                      '())
        (check-exn exn:fail? (lambda () (sequence->list (in-predictions dir)))))))

  (bounded-test "P5: the callback that failed writes the next predict"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb (prediction-writer dir #:max-shard-size 40 #:exists 'replace))
      (define (run answer) (predict (answering answer) (inputs 5) #:callbacks (list cb)))
      (check-exn #rx"planned failure" (lambda () (run (failing-at 3 fail!))))
      (check-equal? (comparable (run numbered)) (expected 5))
      (check-equal? (read-back dir) (expected 5))))

  (bounded-test "P5: a value raised that is no exception leaves the callback usable"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb (prediction-writer dir #:exists 'replace))
      (define (run answer) (predict (answering answer) (inputs 5) #:callbacks (list cb)))
      (with-handlers ([symbol? void]) (run (failing-at 3 (lambda () (raise 'stop)))))
      (check-equal? (files-in dir) '())
      (run numbered)
      (check-equal? (read-back dir) (expected 5))))

  (struct moment (broken? writing? found))

  (define (state-of dir)
    (cond
      [(not (member index-name (files-in dir))) 'incomplete]
      [(equal? (read-back dir) (expected 7)) 'earlier]
      [(equal? (read-back dir) (expected 5)) 'complete]
      [else 'mixed]))

  (define (broken-at k dir)
    (define accesses 0)
    (define reached? #f)
    (define writing? #f)
    (define (break-at-k! _name _modes)
      (define now? (= accesses k))
      (set! accesses (add1 accesses))
      (when now?
        (set! reached? #t)
        (set! writing? (ormap temporary? (files-in dir)))
        (break-thread (current-thread))))
    (define broken?
      (with-handlers ([exn:break? (lambda (_) #t)])
        (call-with-file-guard break-at-k! (lambda () (write! dir #:exists 'replace)))
        (sleep 0)
        #f))
    (and reached? (moment broken? writing? (state-of dir))))

  (bounded-test "P5: a break at any file access leaves no temporary file, and no index of a part"
    (define moments
      (let sweep ([k 0])
        (define m
          (with-temporary-directory (dir #:template "predictions-~a")
            (void (write! dir #:batches 7))
            (begin0 (broken-at k dir)
                    (check-equal? (filter temporary? (files-in dir)) '() (format "access ~a" k)))))
        (if m (cons m (sweep (add1 k))) '())))
    (check-true (andmap moment-broken? moments))
    (check-equal? (sort (remove-duplicates (map moment-found moments)) symbol<?)
                  '(complete earlier incomplete))
    (check-equal? (sort (remove-duplicates (map moment-found (filter moment-writing? moments)))
                        symbol<?)
                  '(complete incomplete)))

  (define (check-refused dir #:exists [exists 'error])
    (define steps 0)
    (check-exn #rx"prediction-writer: .*holds predictions"
               (lambda ()
                 (write! dir #:exists exists
                         #:answer (lambda (i) (set! steps (add1 steps)) (numbered i)))))
    (check-equal? steps 0))

  (bounded-test "P6: a directory with predictions, whole or not, is refused before the first batch"
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir)
      (define before (for/list ([name (in-list (files-in dir))])
                       (file->bytes (build-path dir name))))
      (check-refused dir)
      (check-equal? (for/list ([name (in-list (files-in dir))])
                      (file->bytes (build-path dir name)))
                    before)
      (delete-file (build-path dir index-name))
      (check-refused dir))
    (with-temporary-directory (dir #:template "predictions-~a")
      (display-to-file "{}" (build-path dir index-name))
      (check-refused dir)))

  (define others
    '("notes.txt" "model.safetensors" "model.safetensors.index.json"
      "predictions-1.safetensors" "predictions-00000.safetensors"
      "predictions-000002.safetensors" "predictions-00001.safetensors.bak"
      "my-predictions-00001.safetensors" "predictions-00001.json" "predictions.safetensors"
      "predictions-0000a.safetensors" ".rktorch-0123456789abcdef.tmp"
      "predictions.safetensors.index.json.bak"))

  (bounded-test "P6: 'replace deletes a writer's files, stale shards included, and nothing else"
    (with-temporary-directory (dir #:template "predictions-~a")
      (for ([name (in-list others)]) (display-to-file name (build-path dir name)))
      (define nested (build-path dir "nested"))
      (make-directory* nested)
      (display-to-file "kept" (build-path nested (shard-name 1)))
      (write! dir #:batches 7 #:exists 'error)
      (check-equal? (length (files-in dir)) (+ (length others) 1 7 1))
      (write! dir #:batches 2 #:exists 'replace)
      (check-equal? (files-in dir)
                    (sort (list* "nested" index-name (shard-name 1) (shard-name 2) others)
                          string<?))
      (check-equal? (read-back dir) (expected 2))
      (for ([name (in-list others)])
        (check-equal? (file->bytes (build-path dir name)) (string->bytes/utf-8 name)))
      (check-equal? (file->bytes (build-path nested (shard-name 1))) #"kept")))

  (bounded-test "P6: 'replace that fails at once leaves no earlier prediction behind"
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir)
      (check-exn #rx"planned failure"
                 (lambda () (write! dir #:exists 'replace #:answer (failing-at 0 fail!))))
      (check-equal? (files-in dir) '())))

  (bounded-test "P6: 'replace that cannot delete a shard has deleted the index"
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir)
      (define (refuse! name modes)
        (when (and (memq 'delete modes) (equal? name (shard-name 1)))
          (error 'guard "planned refusal")))
      (check-exn #rx"planned refusal"
                 (lambda ()
                   (call-with-file-guard refuse! (lambda () (write! dir #:exists 'replace)))))
      (check-false (member index-name (files-in dir)))))

  (bounded-test "P6: one callback writes two predicts, or is refused the second"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb (prediction-writer dir #:exists 'replace))
      (for ([n '(5 3)])
        (void (predict (answering numbered) (inputs n) #:callbacks (list cb)))
        (check-equal? (read-back dir) (expected n))))
    (with-temporary-directory (dir #:template "predictions-~a")
      (define cb (prediction-writer dir))
      (define (run) (predict (answering numbered) (inputs 3) #:callbacks (list cb)))
      (void (run))
      (check-exn #rx"holds predictions" run)
      (check-equal? (read-back dir) (expected 3))))

  (bounded-test "P6: two writers of one directory in one predict raise and write no index"
    (for ([exists '(error replace)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (check-exn #rx"prediction-writer: .*another writer"
                   (lambda ()
                     (write! dir #:exists exists
                             #:after (list (prediction-writer dir #:max-shard-size 40
                                                              #:exists exists)))))
        (check-false (member index-name (files-in dir))))))

  (bounded-test "P6: one callback listed twice raises before the first batch and writes nothing"
    (for* ([exists '(error replace)] [n '(0 1 3)] [size (list batch-bytes 1000)])
      (with-temporary-directory (dir #:template "predictions-~a")
        (define cb (prediction-writer dir #:max-shard-size size #:exists exists))
        (define steps 0)
        (define (answer i) (set! steps (add1 steps)) (numbered i))
        (define (run callbacks)
          (predict (answering answer) (inputs 4) #:limit-predict-batches n #:callbacks callbacks))
        (check-exn #rx"prediction-writer: .*listed twice" (lambda () (run (list cb cb))))
        (check-equal? steps 0)
        (check-equal? (files-in dir) '())
        (void (run (list cb)))
        (check-equal? (read-back dir) (expected n)))))

  (bounded-test "P8: an output that is no prediction raises at its batch, naming batch and key"
    (define one (ones 1))
    (for ([(bad rx) (in-hash (hash "text" #rx"batch: 2.*\"text\""
                                   (hasheq 'a one 'caption "text") #rx"batch: 2.*key: 'caption"
                                   (hash "a" one) #rx"batch: 2.*key: \"a\""
                                   (list one "text") #rx"batch: 2.*key: 1"
                                   (list one (list one)) #rx"batch: 2.*key: 1"
                                   (make-hasheq (list (cons 'a one))) #rx"batch: 2"
                                   (void) #rx"batch: 2"))])
      (with-temporary-directory (dir #:template "predictions-~a")
        (define steps 0)
        (check-exn (lambda (e)
                     (and (regexp-match? #rx"^prediction-writer: " (exn-message e))
                          (regexp-match? rx (exn-message e))))
                   (lambda ()
                     (write! dir #:answer (lambda (i)
                                            (set! steps (add1 steps))
                                            (if (= i 2) bad (numbered i))))))
        (check-equal? steps 3)
        (check-incomplete dir 1))))

  (bounded-test "P8: two keys spelled the same raise, naming the entry"
    (with-temporary-directory (dir #:template "predictions-~a")
      (define twin (string->uninterned-symbol "a"))
      (check-exn #rx"prediction-writer: .*\"0.a\""
                 (lambda ()
                   (write! dir #:answer (lambda (_i) (hasheq 'a (ones 1) twin (ones 2))))))
      (check-equal? (files-in dir) '())))

  (define (rewritten path from to)
    (define whole (file->bytes path))
    (check-true (regexp-match? from whole))
    (display-to-file (regexp-replace* from whole to) path #:exists 'truncate))

  (bounded-test "in-predictions raises, before the first output, for files that are not whole"
    (define (check-broken break! rx)
      (with-temporary-directory (dir #:template "predictions-~a")
        (write! dir)
        (break! dir)
        (check-exn rx (lambda () (in-predictions dir)))))
    (define (index dir) (build-path dir index-name))
    (check-exn #rx"in-predictions: .*index" (lambda () (in-predictions "/no/such/directory")))
    (check-broken (lambda (dir) (delete-file (index dir))) #rx"in-predictions: .*index")
    (check-broken (lambda (dir) (delete-file (build-path dir (shard-name 3))))
                  #rx"in-predictions: .*predictions-00003")
    (check-broken (lambda (dir) (display-to-file "{" (index dir) #:exists 'truncate))
                  #rx"in-predictions: .*index")
    (check-broken (lambda (dir) (rewritten (index dir) #rx"predictions-00002" "../elsewhere"))
                  #rx"in-predictions: .*index")
    (check-broken (lambda (dir) (rewritten (index dir) #rx"\"4\"" "\"9\""))
                  #rx"in-predictions: .*index"))

  (bounded-test "in-predictions raises for an entry its file does not hold"
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir)
      (rewritten (build-path dir index-name) #rx"predictions-00002" "predictions-00001")
      (check-exn #rx"in-predictions: .*\"1\"" (lambda () (sequence->list (in-predictions dir))))))

  (bounded-test "in-predictions raises for an entry with an unknown dtype, and for a batch in two files"
    (with-temporary-directory (dir #:template "predictions-~a")
      (write! dir #:answer (lambda (_i) (list (ones 1) (ones 1))) #:size 8)
      (define shard (build-path dir (shard-name 2)))
      (define whole (file->bytes shard))
      (define (display-shard! bytes)
        (call-with-output-file shard #:exists 'truncate (lambda (out) (write-bytes bytes out))))
      (display-shard! (regexp-replace #rx#"F32" whole #"X32"))
      (check-exn #rx"in-predictions: .*malformed.*\"1.[01]\""
                 (lambda () (sequence->list (in-predictions dir))))
      (display-shard! whole)
      (rewritten (build-path dir index-name)
                 #rx"\"1.0\":\"predictions-00002" "\"1.0\":\"predictions-00001")
      (check-exn #rx"in-predictions: .*index is malformed" (lambda () (in-predictions dir)))))

  (bounded-test "in-predictions raises for a batch named both bare and with a key"
    (for ([key '("0.a" "0.b")])
      (with-temporary-directory (dir #:template "predictions-~a")
        (write! dir #:answer (lambda (_i) (hasheq 'a (ones 1) 'b (ones 1)))
                #:batches 1 #:size 100)
        (for ([name (list index-name (shard-name 1))])
          (rewritten (build-path dir name) (string-append "\"" key "\":") "\"0\"  :"))
        (check-exn #rx"in-predictions: .*index is malformed" (lambda () (in-predictions dir)))))))
