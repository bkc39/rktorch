#lang racket/base

(require (only-in ffi/vector list->s64vector)
         (only-in json jsexpr->string string->jsexpr)
         (only-in file/sha1 bytes->hex-string)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/random crypto-random-bytes)
         (only-in "../foreign.rkt" dtype tensor-shape)
         (only-in "../foreign/error.rkt" check-handle check-ok)
         (only-in "../foreign/raw/creation.rkt" tr-from-bytes-on-device/raw)
         (only-in "../foreign/raw/tensor.rkt" tr-tensor-copy-bytes/raw)
         (only-in "../foreign/structs.rkt" wrap-tensor))

(provide call-with-atomic-output-file
         input-port-size
         read-safetensors
         safetensors-entry
         safetensors-header
         safetensors-header-size
         safetensors-metadata
         safetensors-payload-size
         safetensors-reopened
         safetensors-tensor
         tag-dtype
         tag-width
         tensor-entry-sizes
         write-safetensors!)

;; a tensor's bytes are host order, little-endian on every platform the shim builds for
(define tags
  '((float32 "F32" 4) (float64 "F64" 8) (float16 "F16" 2) (bfloat16 "BF16" 2)
    (int64 "I64" 8) (int32 "I32" 4) (int16 "I16" 2) (int8 "I8" 1) (uint8 "U8" 1)
    (bool "BOOL" 1)))

(define (tag-entry tag)
  (findf (match-lambda [(list _ t _) (equal? t tag)]) tags))

(define (tag-dtype tag)
  (match (tag-entry tag)
    [(list dt _ _) dt]
    [#f #f]))

(define (tag-width tag)
  (match-define (list _ _ width) (tag-entry tag))
  width)

(define (delete-if-there path)
  (when (file-exists? path)
    (delete-file path)))

(define link-hops 40)

(define (raise-filesystem-error message path)
  (raise (exn:fail:filesystem
          (format "call-with-atomic-output-file: ~a\n  path: ~a" message path)
          (current-continuation-marks))))

(define (link-target path)
  (let follow ([p (path->complete-path path)] [hops 0])
    (cond
      [(not (link-exists? p)) p]
      [(= hops link-hops) (raise-filesystem-error "too many levels of links" path)]
      [else
       (define-values (dir _name _must-be-dir?) (split-path p))
       (follow (path->complete-path (resolve-path p) dir) (add1 hops))])))

(define (make-temporary-file-in dir)
  (let retry ()
    (define random-part (bytes->hex-string (crypto-random-bytes 8)))
    (define temporary (build-path dir (string-append ".rktorch-" random-part ".tmp")))
    (with-handlers ([exn:fail:filesystem:exists? (lambda (_) (retry))])
      (close-output-port (open-output-file temporary #:exists 'error))
      temporary)))

(define (call-with-atomic-output-file path write!)
  (define target (link-target path))
  (define-values (dir name _) (split-path target))
  (unless (path? name)
    (raise-filesystem-error "not a file path" path))
  (define breaks (current-break-parameterization))
  (parameterize-break #f
    (define temporary (make-temporary-file-in dir))
    (with-handlers ([(lambda (_) #t)
                     (lambda (e)
                       (delete-if-there temporary)
                       (raise e))])
      (call-with-break-parameterization
       breaks
       (lambda ()
         (call-with-output-file* temporary #:exists 'truncate
           (lambda (out)
             (write! out)
             (flush-output out)))))
      (rename-file-or-directory temporary target #t))))

(struct layout (name tensor tag shape size))

(define (entry-layout who e)
  (match-define (cons name t) e)
  (define shape (tensor-shape t))
  (match (assq (dtype t) tags)
    [(list _ tag width) (layout name t tag shape (* width (apply * shape)))]
    [#f (raise-arguments-error who "unsupported dtype" "entry" name "dtype" (dtype t))]))

(define entry-json-bound 100)
(define char-json-bound 6)
(define dimension-json-bound 20)

(define (tensor-entry-sizes who e)
  (match-define (layout name _ _ shape size) (entry-layout who e))
  (values size
          (+ entry-json-bound
             (* char-json-bound (string-length name))
             (* dimension-json-bound (length shape)))))

(define (copy-payload! who l buffer)
  (match-define (layout name t _ _ size) l)
  (define-values (rc n) (tr-tensor-copy-bytes/raw t (bytes-length buffer) buffer))
  (unless (= rc copy-overflow)
    (check-ok rc who))
  (unless (= n size)
    (raise-arguments-error who "the tensor changed size while it was saved"
                           "entry" name
                           "bytes in the header" size
                           "bytes now" n)))

(define copy-overflow 2)

(define (write-safetensors! who path entries
                            #:metadata [metadata #f]
                            #:on-header [on-header void]
                            #:on-written [on-written void])
  (define layouts (for/list ([e (in-list entries)]) (entry-layout who e)))
  (define fields
    (for/fold ([fields '()] [offset 0] #:result (reverse fields))
              ([l (in-list layouts)])
      (define end (+ offset (layout-size l)))
      (values (cons (cons (string->symbol (layout-name l))
                          (hasheq 'dtype (layout-tag l)
                                  'shape (layout-shape l)
                                  'data_offsets (list offset end)))
                    fields)
              end)))
  (define header
    (make-immutable-hasheq
     (if metadata
         (cons (cons '__metadata__ (for/hasheq ([(k v) (in-hash metadata)])
                                     (values (string->symbol k) v)))
               fields)
         fields)))
  (define header-bytes (string->bytes/utf-8 (jsexpr->string header)))
  (on-header header-bytes)
  (call-with-atomic-output-file
   path
   (lambda (out)
     (write-bytes (integer->integer-bytes (bytes-length header-bytes) 8 #f #f) out)
     (write-bytes header-bytes out)
     (define buffer (make-bytes (apply max 0 (map layout-size layouts))))
     (for ([l (in-list layouts)])
       (copy-payload! who l buffer)
       (write-bytes buffer out 0 (layout-size l)))
     (on-written))))

(struct safetensors (who header metadata in data-start payload-size [buffer #:mutable]))

(define (raise-malformed who message in)
  (raise-arguments-error who message "file" (object-name in)))

(define (input-port-size in)
  (file-position in eof)
  (begin0 (file-position in)
          (file-position in 0)))

(define (read-prefix in)
  (file-position in 0)
  (match (read-bytes 8 in)
    [(? bytes? (app bytes-length 8) prefix) (integer-bytes->integer prefix #f #f)]
    [_ #f]))

(define (safetensors-header-size in)
  (or (read-prefix in) 0))

(define (read-safetensors in #:who [who 'read-safetensors])
  (define size (input-port-size in))
  (define n (or (read-prefix in) (raise-malformed who "the file has no header length" in)))
  (define data-start (+ 8 n))
  (unless (<= data-start size)
    (raise-malformed who "the header runs past the end of the file" in))
  (define text (read-bytes n in))
  (define all
    (match (with-handlers ([exn:fail? (lambda (_) #f)])
             (string->jsexpr (bytes->string/utf-8 text)))
      [(? hash? h) h]
      [_ (raise-malformed who "the header is not a JSON object" in)]))
  (safetensors who
               (hash-remove all '__metadata__)
               (match (hash-ref all '__metadata__ #f)
                 [(? hash? m) (for/hash ([(k v) (in-hash m)]) (values (symbol->string k) v))]
                 [_ #f])
               in
               data-start
               (- size data-start)
               (make-bytes 0)))

(define (safetensors-reopened f in)
  (struct-copy safetensors f [in in]))

(define (safetensors-entry f name #:missing missing #:malformed malformed)
  (match (hash-ref (safetensors-header f) (string->symbol name) #f)
    [#f (missing)]
    [(hash-table ('dtype (? tag-dtype tag))
                 ('shape (list (? exact-nonnegative-integer? dims) ...))
                 ('data_offsets (list (? exact-nonnegative-integer? start)
                                      (? exact-nonnegative-integer? end))))
     #:when (and (<= start end (safetensors-payload-size f))
                 (= (- end start) (* (tag-width tag) (apply * dims))))
     (list tag dims start end)]
    [_ (malformed)]))

(define (entry-buffer! f n)
  (unless (<= n (bytes-length (safetensors-buffer f)))
    (set-safetensors-buffer! f (make-bytes n)))
  (safetensors-buffer f))

;; the payload decodes on the host: an F64 entry bound for a float32 model
;; could not land on an MPS default device
(define (safetensors-tensor f tag shape start end)
  (define n (- end start))
  (define buffer (entry-buffer! f n))
  (define in (safetensors-in f))
  (file-position in (+ (safetensors-data-start f) start))
  (unless (eqv? (read-bytes! buffer in 0 n) n)
    (raise-malformed (safetensors-who f) "the file ends inside an entry" in))
  (wrap-tensor
   (check-handle 'safetensors-tensor
                 (tr-from-bytes-on-device/raw buffer n (list->s64vector shape) (length shape)
                                              (tag-dtype tag) 'cpu 0))))
