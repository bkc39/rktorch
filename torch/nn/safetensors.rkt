#lang racket/base

(require (only-in json jsexpr->string string->jsexpr)
         (only-in racket/file file->bytes make-temporary-file)
         (only-in racket/match match match-define match-lambda)
         (only-in "../foreign.rkt" bytes->tensor dtype tensor->bytes tensor-shape))

(provide (struct-out safetensors)
         call-with-atomic-output-file
         read-safetensors
         safetensors-header-size
         safetensors-payload-size
         safetensors-tensor
         tag-dtype
         tag-width
         write-safetensors!)

;; tensor->bytes is host order, little-endian on every platform the shim builds for
(define tags
  '((float32 "F32" 4) (float64 "F64" 8) (float16 "F16" 2) (bfloat16 "BF16" 2)
    (int64 "I64" 8) (bool "BOOL" 1) (uint8 "U8" 1)))

(define (tag-entry tag)
  (findf (match-lambda [(list _ t _) (equal? t tag)]) tags))

(define (tag-dtype tag)
  (match (tag-entry tag)
    [(list dt _ _) dt]
    [#f #f]))

(define (tag-width tag)
  (match-define (list _ _ width) (tag-entry tag))
  width)

(define (encode who name t)
  (match (assq (dtype t) tags)
    [(list _ tag _) (values tag (tensor->bytes t))]
    [#f (raise-arguments-error who "unsupported dtype" "entry" name "dtype" (dtype t))]))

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

(define (call-with-atomic-output-file path write!)
  (define target (link-target path))
  (define-values (dir name _) (split-path target))
  (unless (path? name)
    (raise-filesystem-error "not a file path" path))
  (define template
    (string-append "." (regexp-replace* #rx"~" (path->string name) "~~") ".~a.tmp"))
  (define temporary (make-temporary-file template #:base-dir dir))
  (with-handlers ([(lambda (_) #t)
                   (lambda (e)
                     (delete-if-there temporary)
                     (raise e))])
    (call-with-output-file temporary #:exists 'truncate
      (lambda (out)
        (write! out)
        (flush-output out)))
    (rename-file-or-directory temporary target #t)))

(define (write-safetensors! who path entries
                            #:metadata [metadata #f]
                            #:on-header [on-header void]
                            #:on-written [on-written void])
  (define-values (fields chunks)
    (for/fold ([fields '()] [chunks '()] [offset 0]
               #:result (values (reverse fields) (reverse chunks)))
              ([e (in-list entries)])
      (match-define (cons name t) e)
      (define-values (tag bs) (encode who name t))
      (define end (+ offset (bytes-length bs)))
      (values (cons (cons (string->symbol name)
                          (hasheq 'dtype tag
                                  'shape (tensor-shape t)
                                  'data_offsets (list offset end)))
                    fields)
              (cons bs chunks)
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
     (for ([bs (in-list chunks)])
       (write-bytes bs out))
     (on-written))))

(struct safetensors (header metadata raw data-start))

(define (safetensors-header-size path)
  (call-with-input-file path
    (lambda (in)
      (match (read-bytes 8 in)
        [(? bytes? (app bytes-length 8) prefix) (integer-bytes->integer prefix #f #f)]
        [_ 0]))))

(define (read-safetensors path)
  (define raw (file->bytes path))
  (define data-start (+ 8 (integer-bytes->integer raw #f #f 0 8)))
  (define all (string->jsexpr (bytes->string/utf-8 raw #f 8 data-start)))
  (safetensors (hash-remove all '__metadata__)
               (match (hash-ref all '__metadata__ #f)
                 [(? hash? m) (for/hash ([(k v) (in-hash m)]) (values (symbol->string k) v))]
                 [_ #f])
               raw
               data-start))

(define (safetensors-payload-size f)
  (- (bytes-length (safetensors-raw f)) (safetensors-data-start f)))

;; the payload decodes on the host: an F64 entry bound for a float32 model
;; could not land on an MPS default device
(define (safetensors-tensor f tag shape start end)
  (define base (safetensors-data-start f))
  (bytes->tensor (subbytes (safetensors-raw f) (+ base start) (+ base end))
                 (tag-dtype tag)
                 shape
                 #:device 'cpu))
