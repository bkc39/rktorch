#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in json read-json write-json)
         (only-in racket/contract/base -> ->* hash/c listof or/c)
         (only-in racket/file make-directory*)
         (only-in racket/format ~r)
         (only-in racket/list check-duplicates)
         (only-in racket/match == match match-define struct*)
         (only-in racket/random crypto-random-bytes)
         (only-in "../foreign.rkt" tensor?)
         (only-in "../foreign/structs.rkt" tensors-free!)
         (only-in "../nn/safetensors.rkt"
                  call-with-atomic-output-file read-safetensors safetensors-entry safetensors-header
                  safetensors-metadata safetensors-reopened safetensors-tensor tensor-entry-sizes
                  write-safetensors!)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "private/copy.rkt" host-copy)
         (only-in "private/format.rkt" current-header-limit)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init run))

(define-named-contract prediction/c
  (or/c tensor? (listof tensor?) (hash/c symbol? tensor? #:immutable #t)))

(define index-name "predictions.safetensors.index.json")

(define (shard-name k)
  (string-append "predictions-" (~r k #:min-width 5 #:pad-string "0") ".safetensors"))

(define (shard-name? name)
  (match name
    [(pregexp #px"^predictions-([0-9]{5,})[.]safetensors$" (list _ (app string->number k)))
     (and (positive? k) (equal? name (shard-name k)))]
    [_ #f]))

(define current-entry-limit (make-parameter 100000))

(module+ private
  (provide current-entry-limit))

(struct settings (directory limit exists))

(define metadata-json-bound 100)

(struct group (entries bytes header count))

(define no-entries (group '() 0 metadata-json-bound 0))

(struct progress (owner run held shards batches total files counts hashes))

(define (fresh-progress owner run)
  (progress owner run no-entries 0 0 0 (hasheq) '() '()))

(define idle (fresh-progress #f #f))

(define (fresh-run-id)
  (bytes->hex-string (crypto-random-bytes 16)))

(define (taken? path)
  (or (file-exists? path) (link-exists? path)))

(define (prediction-files directory)
  (define names (map path->string (directory-list directory)))
  (filter taken?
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

(define (new-file directory name)
  (define path (build-path directory name))
  (when (taken? path)
    (raise-arguments-error 'prediction-writer "another writer is writing to the directory"
                           "file" path))
  path)

(define (free-held! p)
  (tensors-free! (map cdr (group-entries (progress-held p)))))

(define (write-shard! directory name run entries)
  (define path (new-file directory name))
  (define (check-size! header)
    (when (> (bytes-length header) (current-header-limit))
      (raise-arguments-error 'prediction-writer "a file's header is over safetensors' 100 MB limit"
                             "file" path
                             "entries" (length entries)
                             "limit in bytes" (current-header-limit))))
  (write-safetensors! 'prediction-writer path entries
                      #:metadata (hash "run" run)
                      #:on-header check-size!))

(define (with-shard s p g)
  (match-define (struct* progress ([run run] [shards shards] [total total] [files files])) p)
  (define name (shard-name (add1 shards)))
  (write-shard! (settings-directory s) name run (group-entries g))
  (struct-copy progress p
               [shards (add1 shards)]
               [total (+ total (group-bytes g))]
               [files (for/fold ([files files]) ([entry (in-list (group-entries g))])
                        (hash-set files (string->symbol (car entry)) name))]))

(define (with-held-written s p)
  (match (progress-held p)
    [(struct* group ([entries '()])) p]
    [held
     (define q (with-shard s p (struct-copy group held [entries (reverse (group-entries held))])))
     (free-held! p)
     (struct-copy progress q [held no-entries])]))

(define (fits? s a b)
  (define (within? size limit)
    (<= (+ (size a) (size b)) limit))
  (and (within? group-bytes (settings-limit s))
       (within? group-header (current-header-limit))
       (within? group-count (current-entry-limit))))

(define (batch-group entries)
  (for/fold ([bytes 0] [header 0] #:result (group entries bytes header (length entries)))
            ([entry (in-list entries)])
    (define-values (size header-size) (tensor-entry-sizes 'prediction-writer entry))
    (values (+ bytes size) (+ header header-size))))

(define (with-copies held batch)
  (group (for/fold ([entries (group-entries held)]) ([entry (in-list (group-entries batch))])
           (cons (cons (car entry) (host-copy (cdr entry))) entries))
         (+ (group-bytes held) (group-bytes batch))
         (+ (group-header held) (group-header batch))
         (+ (group-count held) (group-count batch))))

(define (with-group s p batch)
  (define q (if (fits? s (progress-held p) batch) p (with-held-written s p)))
  (define held (progress-held q))
  (if (fits? s held batch)
      (struct-copy progress q [held (with-copies held batch)])
      (with-shard s q batch)))

(define (with-batch s p out)
  (match-define (struct* progress ([batches i] [counts counts] [hashes hashes])) p)
  (define batch (batch-group (named-tensors i out)))
  (struct-copy progress (with-group s p batch)
               [batches (add1 i)]
               [counts (cons (group-count batch) counts)]
               [hashes (if (reads-as-list? out) (cons i hashes) hashes)]))

(define (write-index! s p)
  (match-define (progress _ run _ _ batches total files counts hashes) p)
  (define always
    (hasheq 'run run 'total_size total 'batches batches 'entries (reverse counts)))
  (define metadata
    (if (null? hashes) always (hash-set always 'hashes (reverse hashes))))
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
    (set! pending idle))
  (define-hook (on-predict-start)
    (when (eq? (progress-owner pending) run)
      (raise-arguments-error 'prediction-writer "one callback is listed twice"
                             "directory" (settings-directory config)))
    (free-held! pending)
    (set! pending (fresh-progress run (fresh-run-id)))
    (prepare-directory! config))
  (define-hook (on-predict-batch-end out . batch)
    (set! pending (with-batch config pending out)))
  (define-hook (on-predict-epoch-end)
    (define written (with-held-written config pending))
    (set! pending idle)
    (write-index! config written))
  (define-hook (on-exception exn)
    (free-held! pending)
    (set! pending idle)))

(struct stored (number file suffixes hash?))

(struct index (run names batches))

(define (names-by-file files)
  (for/fold ([names (hash)]) ([(name file) (in-hash files)])
    (hash-update names file (lambda (others) (cons name others)) '())))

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
  (define (stored-in-order counts groups hashes)
    (define hash-at (for/hasheqv ([i (in-list hashes)]) (values i #t)))
    (for/list ([count (in-list counts)] [i (in-naturals)])
      (match-define (cons file suffixes) (hash-ref groups i '(#f)))
      (unless (and (eqv? count (length suffixes))
                   (or (= count 1) (not (member #f suffixes))))
        (malformed))
      (stored i file suffixes (hash-ref hash-at i #f))))
  (unless (file-exists? path)
    (raise-arguments-error 'in-predictions "the directory has no index, so no whole predictions"
                           "directory" directory))
  (match (with-handlers ([exn:fail:read? (lambda (_) #f)])
           (call-with-input-file* path read-json))
    [(hash* ['metadata (hash* ['run (and run (? string?) (pregexp #px"^[0-9a-f]{32}$"))]
                              ['batches batches]
                              ['entries (? list? counts)]
                              ['hashes (? list? hashes) #:default '()])]
            ['weight_map (? hash? files)])
     #:when (eqv? batches (length counts))
     (define groups
       (for/fold ([groups (hasheqv)]) ([(name file) (in-hash files)])
         (with-entry groups name file batches)))
     (index run (names-by-file files) (stored-in-order counts groups hashes))]
    [_ (malformed)]))

(define (check-files! directory names)
  (for ([file (in-hash-keys names)])
    (define path (build-path directory file))
    (unless (file-exists? path)
      (raise-arguments-error 'in-predictions "a file the index names is missing" "file" path))))

(define (refuse-entry message name path)
  (raise-arguments-error 'in-predictions message "entry" name "file" path))

(define (check-shard! shard path run names)
  (unless (equal? (hash-ref (or (safetensors-metadata shard) (hash)) "run" #f) run)
    (raise-arguments-error 'in-predictions "a file and the index are from different predicts"
                           "file" path))
  (define unlisted
    (for/fold ([header (safetensors-header shard)]) ([name (in-list names)])
      (unless (hash-has-key? header name)
        (refuse-entry "a file lacks an entry the index gives it" (symbol->string name) path))
      (hash-remove header name)))
  (unless (hash-empty? unlisted)
    (refuse-entry "a file holds an entry the index does not give it"
                  (symbol->string (car (hash-keys unlisted #t))) path)))

(define ((entry-reader shard path) name)
  (define (refuse)
    (refuse-entry "a file's entry is malformed" name path))
  (apply safetensors-tensor shard
         (safetensors-entry shard name #:missing refuse #:malformed refuse)))

(define (position-of in bstr)
  (file-position in 0)
  (caar (regexp-match-positions (byte-regexp (regexp-quote bstr)) in)))

(define (holds-at? in position bstr)
  (file-position in position)
  (equal? (read-bytes (bytes-length bstr) in) bstr))

(struct opened (file shard run-position))

(define (shard-opener directory run names)
  (define run-bytes (string->bytes/utf-8 run))
  (define latest #f)
  (define (same-file? file in)
    (match latest
      [(opened (== file) _ position) (holds-at? in position run-bytes)]
      [_ #f]))
  (lambda (file read)
    (define path (build-path directory file))
    (call-with-input-file* path
      (lambda (in)
        (unless (same-file? file in)
          (define shard (read-safetensors in #:who 'in-predictions))
          (check-shard! shard path run (hash-ref names file))
          (set! latest (opened file shard (position-of in run-bytes))))
        (read (entry-reader (safetensors-reopened (opened-shard latest) in) path))))))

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
  (match-define (index run names batches) (read-index directory))
  (check-files! directory names)
  (make-do-sequence
   (lambda ()
     (define with-shard (shard-opener directory run names))
     (values (lambda (rest) (read-batch with-shard (car rest)))
             cdr
             batches
             pair?
             #f
             #f))))
