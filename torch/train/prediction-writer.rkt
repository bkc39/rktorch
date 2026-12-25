#lang racket/base

(require (only-in json read-json write-json)
         (only-in racket/contract/base -> ->* hash/c listof or/c)
         (only-in racket/file make-directory*)
         (only-in racket/list check-duplicates remove-duplicates)
         (only-in racket/match == match match-define struct*)
         (only-in "../foreign.rkt" copy! dtype shape tensor? with-no-grad zeros)
         (only-in "../foreign/structs.rkt" tensors-free!)
         (only-in "../nn/safetensors.rkt"
                  call-with-atomic-output-file read-safetensors safetensors-entry
                  safetensors-reopened safetensors-tensor tensor-payload-size write-safetensors!)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init))

(define-named-contract prediction/c
  (or/c tensor? (listof tensor?) (hash/c symbol? tensor? #:immutable #t)))

(define index-name "predictions.safetensors.index.json")

(define (shard-name k)
  (define digits (number->string k))
  (define padding (make-string (max 0 (- 5 (string-length digits))) #\0))
  (string-append "predictions-" padding digits ".safetensors"))

(define (shard-name? name)
  (match (regexp-match #px"^predictions-([0-9]{5,})[.]safetensors$" name)
    [(list _ (app string->number k)) (and (positive? k) (equal? name (shard-name k)))]
    [_ #f]))

(struct settings (directory limit exists))

(struct progress (held held-bytes shards batches total files hashes))

(define fresh-progress (progress '() 0 0 0 0 (hasheq) '()))

(define (prediction-files directory)
  (define names (map path->string (directory-list directory)))
  (filter file-exists?
          (map (lambda (name) (build-path directory name))
               (cons index-name (filter shard-name? names)))))

(define (prepare-directory! s)
  (match-define (settings directory _ exists) s)
  (make-directory* directory)
  (define earlier (prediction-files directory))
  (unless (or (null? earlier) (eq? exists 'replace))
    (raise-arguments-error
     'prediction-writer "the directory holds predictions; #:exists 'replace deletes them"
     "directory" directory))
  (for-each delete-file earlier))

(define (indexed? count key?)
  (for/and ([k (in-range count)])
    (key? (number->string k))))

(define (reads-as-list? out)
  (and (hash? out)
       (indexed? (hash-count out) (lambda (k) (hash-has-key? out (string->symbol k))))))

(define (named-tensors i out)
  (define (refuse . fields)
    (apply raise-arguments-error 'prediction-writer
           "a prediction is a tensor, a list of tensors or an immutable hash from symbols to tensors"
           "batch" i fields))
  (define (named key v)
    (unless (tensor? v)
      (refuse "key" key "value" v))
    (cons (format "~a.~a" i key) v))
  (define entries
    (match out
      [(? tensor?) (list (cons (number->string i) out))]
      [(? list?) (for/list ([v (in-list out)] [k (in-naturals)]) (named k v))]
      [(? hash?) #:when (immutable? out)
                 (for/list ([(key v) (in-hash out #t)])
                   (unless (symbol? key)
                     (refuse "key" key "value" v))
                   (named key v))]
      [_ (refuse "output" out)]))
  (define twice (check-duplicates (map car entries)))
  (when twice
    (raise-arguments-error 'prediction-writer "two keys of a prediction have one spelling"
                           "batch" i "entry" twice))
  entries)

(define (host-copy t)
  (define host (zeros (shape t) #:dtype (dtype t) #:device 'cpu))
  (with-no-grad (copy! host t))
  host)

(define (new-file directory name)
  (define path (build-path directory name))
  (when (file-exists? path)
    (raise-arguments-error 'prediction-writer "another writer is writing to the directory"
                           "file" path))
  path)

(define (free-held! p)
  (tensors-free! (map cdr (progress-held p))))

(define (with-shard-written s p)
  (match-define (progress held bytes shards _ total files _) p)
  (cond
    [(null? held) p]
    [else
     (define name (shard-name (add1 shards)))
     (write-safetensors! 'prediction-writer (new-file (settings-directory s) name) (reverse held))
     (free-held! p)
     (struct-copy progress p
                  [held '()]
                  [held-bytes 0]
                  [shards (add1 shards)]
                  [total (+ total bytes)]
                  [files (for/fold ([files files]) ([entry (in-list held)])
                           (hash-set files (string->symbol (car entry)) name))])]))

(define (with-batch s p out)
  (define i (progress-batches p))
  (define entries (named-tensors i out))
  (define bytes
    (for/sum ([entry (in-list entries)]) (tensor-payload-size 'prediction-writer entry)))
  (define fits? (<= (+ (progress-held-bytes p) bytes) (settings-limit s)))
  (define q (if fits? p (with-shard-written s p)))
  (struct-copy progress q
               [held (for/fold ([held (progress-held q)]) ([entry (in-list entries)])
                       (cons (cons (car entry) (host-copy (cdr entry))) held))]
               [held-bytes (+ (progress-held-bytes q) bytes)]
               [batches (add1 i)]
               [hashes (if (reads-as-list? out)
                           (cons i (progress-hashes q))
                           (progress-hashes q))]))

(define (write-index! s p)
  (match-define (struct* progress ([batches batches] [total total] [files files] [hashes hashes])) p)
  (define totals (hasheq 'total_size total 'batches batches))
  (define metadata
    (if (null? hashes) totals (hash-set totals 'hashes (reverse hashes))))
  (call-with-atomic-output-file
   (new-file (settings-directory s) index-name)
   (lambda (out) (write-json (hasheq 'metadata metadata 'weight_map files) out))))

(define-callback prediction-writer (config pending)
  #:contract
  (->* (path-string?)
       (#:max-shard-size exact-positive-integer?
        #:exists (or/c 'error 'replace))
       callback?)
  #:kind plain
  (define-init (dirpath #:max-shard-size [size (* 512 1024 1024)] #:exists [exists 'error])
    (set! config (settings (path->complete-path dirpath) size exists))
    (set! pending fresh-progress))
  (define-hook (setup stage)
    (when (eq? stage 'predict)
      (free-held! pending)
      (set! pending fresh-progress)
      (prepare-directory! config)))
  (define-hook (on-predict-batch-end out . batch)
    (set! pending (with-batch config pending out)))
  (define-hook (on-predict-epoch-end)
    (define written (with-shard-written config pending))
    (set! pending fresh-progress)
    (write-index! config written))
  (define-hook (on-exception exn)
    (free-held! pending)
    (set! pending fresh-progress)))

(struct stored (number file suffixes hash?))

(define (stored-in-order batches groups hashes)
  (define hash-at (for/hasheqv ([i (in-list hashes)]) (values i #t)))
  (for/list ([i (in-range batches)])
    (match-define (cons file suffixes) (hash-ref groups i '(#f)))
    (stored i file suffixes (hash-ref hash-at i #f))))

(define (read-index directory)
  (define path (build-path directory index-name))
  (define (malformed)
    (raise-arguments-error 'in-predictions "the index is malformed" "index" path))
  (define (with-entry groups name file batches)
    (match (regexp-match #rx"^(0|[1-9][0-9]*)(?:[.](.*))?$" (symbol->string name))
      [(list _ (app string->number i) suffix)
       #:when (and (< i batches) (string? file) (shard-name? file))
       (match (hash-ref groups i (list file))
         [(cons (== file) suffixes) (hash-set groups i (list* file suffix suffixes))]
         [_ (malformed)])]
      [_ (malformed)]))
  (unless (file-exists? path)
    (raise-arguments-error 'in-predictions "the directory has no index, so no whole predictions"
                           "directory" directory))
  (match (with-handlers ([exn:fail:read? (lambda (_) #f)])
           (call-with-input-file* path read-json))
    [(hash* ['metadata (hash* ['batches (? exact-nonnegative-integer? batches)]
                              ['hashes (? list? hashes) #:default '()])]
            ['weight_map (? hash? files)])
     (stored-in-order batches
                      (for/fold ([groups (hasheqv)]) ([(name file) (in-hash files)])
                        (with-entry groups name file batches))
                      hashes)]
    [_ (malformed)]))

(define (check-files! directory batches)
  (for ([file (in-list (remove-duplicates (filter values (map stored-file batches))))])
    (define path (build-path directory file))
    (unless (file-exists? path)
      (raise-arguments-error 'in-predictions "a file the index names is missing" "file" path))))

(define ((entry-reader shard path) name)
  (define (missing)
    (raise-arguments-error 'in-predictions "a file lacks an entry the index gives it"
                           "entry" name "file" path))
  (define (malformed)
    (raise-arguments-error 'in-predictions "a file's entry is malformed" "entry" name "file" path))
  (apply safetensors-tensor shard
         (safetensors-entry shard name #:missing missing #:malformed malformed)))

(define (shard-opener directory)
  (define latest #f)
  (define latest-file #f)
  (lambda (file read)
    (define path (build-path directory file))
    (call-with-input-file* path
      (lambda (in)
        (unless (equal? file latest-file)
          (set! latest (read-safetensors in #:who 'in-predictions))
          (set! latest-file file))
        (read (entry-reader (safetensors-reopened latest in) path))))))

(define (assembled i suffixes hash? entry-named)
  (define given (for/hash ([suffix (in-list suffixes)]) (values suffix #t)))
  (define count (hash-count given))
  (define (keyed key) (entry-named (format "~a.~a" i key)))
  (cond
    [(hash-has-key? given #f) (entry-named (number->string i))]
    [(and (not hash?) (indexed? count (lambda (k) (hash-has-key? given k))))
     (build-list count keyed)]
    [else (for/hasheq ([key (in-list suffixes)]) (values (string->symbol key) (keyed key)))]))

(define (read-batch with-shard b)
  (match b
    [(stored _ #f _ hash?) (if hash? (hasheq) '())]
    [(stored i file suffixes hash?)
     (with-shard file (lambda (entry-named) (assembled i suffixes hash? entry-named)))]))

(define/contract-out (in-predictions dirpath)
  (-> path-string? sequence?)
  (define directory (path->complete-path dirpath))
  (define batches (read-index directory))
  (check-files! directory batches)
  (make-do-sequence
   (lambda ()
     (define with-shard (shard-opener directory))
     (values (lambda (rest) (read-batch with-shard (car rest)))
             cdr
             batches
             pair?
             #f
             #f))))
