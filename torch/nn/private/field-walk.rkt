#lang racket/base

(require (only-in racket/list make-list)
         (only-in racket/match match match* match-lambda)
         (only-in "../../foreign.rkt" tensor?)
         (only-in "hash-keys.rkt" check-hashable collapsed! hash-parts rekeyed!)
         (only-in "layer-containers.rkt" Children% Parameters% check-names classify)
         (only-in "layer-core.rkt"
                  layer? registry-mode set-registry-buffers! set-registry-children!
                  set-registry-params!)
         (only-in "memo.rkt" after-walk! allocated copy-of memo-keys memo-who rebuilt-immutable))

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
      (recapture! copy (rebuilt-captured seen captured-names captured
                                         (registered-copies vals copies) child tensor)))
    (define-values (params buffers children) (classify names copies))
    (set-registry-params! copy params)
    (set-registry-buffers! copy buffers)
    (set-registry-children! copy children)
    (after-walk! seen (lambda () (check-names who copy))))
  (allocated seen self blank filled!))

(define (rebuilt-captured seen names captured copies child tensor)
  (define (child-copy name c) (or (hash-ref copies c #f) (child name c)))
  (define (tensor-copy t) (or (hash-ref copies t #f) (tensor t)))
  (for/vector #:length (vector-length captured)
              ([name (in-list names)] [v (in-vector captured)])
    (rebuilt-value seen (symbol->string name) v child-copy tensor-copy)))

(define (registered-copies vals copies)
  (for/fold ([found (hasheq)]) ([v (in-list vals)] [copy (in-list copies)])
    (match* (v copy)
      [((or (Children% entries) (Parameters% entries))
        (or (Children% copied) (Parameters% copied)))
       (for/fold ([found found]) ([entry (in-list entries)] [entry-copy (in-list copied)])
         (hash-set found (cdr entry) (cdr entry-copy)))]
      [(_ _) (if (or (layer? v) (tensor? v)) (hash-set found v copy) found)])))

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
