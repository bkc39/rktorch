#lang racket/base

(require (only-in racket/list append* make-list)
         (only-in racket/match match match* match-define match-lambda)
         (only-in racket/promise delay force)
         (only-in "../../foreign.rkt" tensor?)
         (only-in "hash-keys.rkt" check-hashable collapsed! hash-parts rekeyed!)
         (only-in "layer-containers.rkt" Children% Parameters% check-names classify)
         (only-in "layer-core.rkt"
                  layer-named-buffers layer-named-children layer-named-parameters layer?
                  registry-mode set-registry-buffers! set-registry-children!
                  set-registry-params!)
         (only-in "memo.rkt"
                  after-walk! allocated copy-of memo-keys memo-who rebuilt-immutable
                  remembering?))

(provide rebuilt-layer)

(define (rebuilt-layer self
                       #:memo seen #:child child #:tensor tensor #:who who
                       #:make make #:forward forward #:names names #:values vals #:fill fill!
                       #:captured-names [captured-names '()] #:captured [captured #f]
                       #:recapture [recapture! void])
  (define (blank)
    (apply make forward '() '() '() (registry-mode self) (make-list (length names) #f)))
  (define (filled! copy)
    (define copies
      (for/list ([name (in-list names)] [v (in-list vals)])
        (rebuilt-value seen name v child tensor)))
    (apply fill! copy copies)
    (when captured
      (recapture! copy (rebuilt-captured seen who captured-names captured
                                         (registered-copies names vals copies) child tensor)))
    (define-values (params buffers children) (classify names copies))
    (set-registry-params! copy params)
    (set-registry-buffers! copy buffers)
    (set-registry-children! copy children)
    (after-walk! seen (lambda () (check-names who copy))))
  (allocated seen self blank filled!))

(define (rebuilt-captured seen who names captured registered child tensor)
  (define copies
    (for/hasheq ([entry (in-list registered)])
      (match-define (list _ v copy) entry)
      (values v copy)))
  (define below
    (delay (if (remembering? child) (hasheq) (descendant-copies registered))))
  (define (registered-copy variable v)
    (or (hash-ref copies v #f)
        (match (hash-ref (force below) v #f)
          [(? string? path) (raise-gone who variable path)]
          [copy copy])))
  (for/vector #:length (vector-length captured)
              ([name (in-list names)] [v (in-vector captured)])
    (define (child-copy child-name c) (or (registered-copy name c) (child child-name c)))
    (define (tensor-copy t) (or (registered-copy name t) (tensor t)))
    (rebuilt-value seen (symbol->string name) v child-copy tensor-copy)))

(define (raise-gone who variable path)
  (raise-arguments-error
   who
   (string-append "a constructor variable holds a value of a child, and the rebuilt child"
                  " has nothing under that name")
   "variable" variable
   "name" path))

(define (registered-copies names vals copies)
  (append*
   (for/list ([name (in-list names)] [v (in-list vals)] [copy (in-list copies)])
     (match* (v copy)
       [((or (Children% entries) (Parameters% entries))
         (or (Children% copied) (Parameters% copied)))
        (for/list ([entry (in-list entries)] [entry-copy (in-list copied)])
          (match-define (cons key v) entry)
          (list key v (cdr entry-copy)))]
       [(_ _) (if (or (layer? v) (tensor? v)) (list (list name v copy)) '())]))))

(define (descendant-copies registered)
  (define found (make-hasheq))
  (define (record! path v copy)
    (define before (hash-ref found v #f))
    (define news? (or (not before) (and copy (string? before))))
    (when news?
      (hash-set! found v (or copy path)))
    news?)
  (define (under prefix name) (string-append prefix "." name))
  (define (visit-children! path v copy)
    (define copies (make-hash (if copy (layer-named-children copy) '())))
    (for ([entry (in-list (layer-named-children v))])
      (match-define (cons name c) entry)
      (define c-copy (hash-ref copies name #f))
      (when (record! (under path name) c c-copy)
        (visit-children! (under path name) c c-copy))))
  (for ([entry (in-list registered)])
    (match-define (list path v copy) entry)
    (when (layer? v)
      (visit-children! path v copy)
      (define tensors (make-hash (named-tensors copy)))
      (for ([entry (in-list (named-tensors v))])
        (match-define (cons name t) entry)
        (record! (under path name) t (hash-ref tensors name #f)))))
  found)

(define (named-tensors m)
  (append (layer-named-parameters m "") (layer-named-buffers m "")))

(define (rebuilt-value seen name v child tensor)
  (define (immutable v parts make)
    (define (built)
      (define copies (map walk parts))
      (if (andmap eq? parts copies) v (apply make copies)))
    (rebuilt-immutable seen name v built))
  (define (walk v)
    (match v
      [(? layer?) (child name v)]
      [(? tensor?) (tensor v)]
      [(Parameters% alist)
       (rebuilt-immutable
        seen name v
        (lambda () (Parameters% (map (match-lambda [(cons k t) (cons k (tensor t))]) alist))))]
      [(Children% alist)
       (rebuilt-immutable
        seen name v
        (lambda () (Children% (map (match-lambda [(cons k c) (cons k (child k c))]) alist))))]
      [(mcons a d)
       (allocated seen v
                  (lambda () (mcons #f #f))
                  (lambda (c) (set-mcar! c (walk a)) (set-mcdr! c (walk d))))]
      [(cons a d) (immutable v (list a d) cons)]
      [(? immutable? (box x)) (immutable v (list x) box-immutable)]
      [(box x) (allocated seen v (lambda () (box #f)) (lambda (c) (set-box! c (walk x))))]
      [(? immutable? (? vector?)) (immutable v (vector->list v) vector-immutable)]
      [(? vector?)
       (allocated seen v
                  (lambda () (make-vector (vector-length v) #f))
                  (lambda (c)
                    (for ([x (in-vector v)] [i (in-naturals)])
                      (vector-set! c i (walk x)))))]
      [(? immutable? (? hash?))
       (immutable v (hash-parts v) (lambda copies (rehashed seen v copies)))]
      [(? hash?)
       (allocated seen v (lambda () (hash-copy-clear v)) (lambda (c) (filled-hash! seen c v walk)))]
      [(and (? string?) (not (? immutable?)))
       (allocated seen v
                  (lambda () (make-string (string-length v)))
                  (lambda (c) (string-copy! c 0 v)))]
      [(and (? bytes?) (not (? immutable?)))
       (allocated seen v
                  (lambda () (make-bytes (bytes-length v)))
                  (lambda (c) (bytes-copy! c 0 v)))]
      [_ v]))
  (walk v))

(define (rehashed seen h copies)
  (define who (memo-who seen))
  (define equal-keyed? (hash-equal? h))
  (define (settled? k)
    (or (not equal-keyed?) (check-hashable who (memo-keys seen) k #f)))
  (define-values (made built?)
    (let fill ([made (hash-copy-clear h)] [built? #t] [kxs copies])
      (match kxs
        ['() (values made built?)]
        [(list* k x more)
         (define settled (settled? k))
         (fill (hash-set made k x) (and settled built?) more)])))
  (cond
    [(and (not built?) (< (hash-count made) (hash-count h))) (part-built! who)]
    [else (collapsed! who (hash-count h) made)])
  (when equal-keyed?
    (after-walk! seen (lambda () (check-keys seen h))))
  made)

(define (filled-hash! seen c v walk)
  (define who (memo-who seen))
  (define weak? (or (hash-weak? v) (hash-ephemeron? v)))
  (define entries
    (for/list ([(k x) (in-hash v)])
      (define k2 (if weak? k (walk k)))
      (define x2 (walk x))
      (when (hash-equal? c)
        (check-hashable who (memo-keys seen) k2 c))
      (hash-set! c k2 x2)
      (cons k2 x2)))
  (cond
    [weak? (void)]
    [(hash-equal? c) (after-walk! seen (lambda () (rekeyed! who (memo-keys seen) c entries)))]
    [else (collapsed! who (length entries) c)]))

(define (check-keys seen h)
  (define copy (copy-of seen h h))
  (unless (for/and ([k (in-hash-keys h)])
            (eq? (hash-has-key? h k) (hash-has-key? copy (copy-of seen k k))))
    (part-built! (memo-who seen))))

(define (part-built! who)
  (raise-arguments-error
   who
   (string-append "an immutable equal?-based hash was copied while one of its keys"
                  " was still being built, so the copy cannot find that key")))
