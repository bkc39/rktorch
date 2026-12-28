#lang racket/base

(require (only-in ffi/unsafe cpointer-has-tag? cpointer? prop:cpointer)
         (only-in ffi/vector
                  f32vector->list
                  f64vector->list
                  make-f32vector
                  make-f64vector
                  make-s64vector
                  s64vector->list
                  s64vector-ref)
         (only-in racket/contract/base -> any/c)
         (only-in racket/string string-join)
         (only-in "../private/contract.rkt" define/checked-out)
         (only-in "error.rkt" check-handle check-ok)
         (only-in "format.rkt"
                  tensor->pytorch-repr
                  tensor-tree->pytorch-repr)
         (only-in "raw/cas.rkt" cas-add! cas-field-claim!)
         (only-in "raw/fault.rkt" native-fault? note-native-fault! with-fault-handlers)
         (only-in "raw/memory.rkt" free-handles! tr-tensor-free/checked)
         (only-in "raw/race-points.rkt" race-point)
         (only-in "raw/regions.rkt" with-uninterruptible)
         (only-in "raw/tensor.rkt"
                  dtype-code->symbol
                  integer-dtype?
                  tr-tensor-copy-data-f64/raw
                  tr-tensor-copy-data-i64/raw
                  tr-tensor-copy-data/raw
                  tr-tensor-dtype/raw
                  tr-tensor-narrow/raw
                  tr-tensor-print/raw
                  tr-tensor-shape/raw))

(provide (except-out (struct-out tensor-impl)
                     set-tensor-impl-seen! set-tensor-impl-state! tensor-impl-seen)
         call-as-reshape
         last-known-shape
         tensor-handle
         tensor-impl-shape
         handle->string
         handle->repr
         wrap-tensor
         tensor-state-index
         tensor-free!
         tensors-free!)

(define (shape->string dims)
  (if (null? dims) "scalar" (string-join (map number->string dims) "x")))

(define (handle->string h)
  (define-values (rc0 len0) (tr-tensor-print/raw h 0 (make-bytes 0)))
  (cond
    [(zero? rc0) ""]
    [(= rc0 2)
     (define buf (make-bytes len0))
     (define-values (rc1 len1) (tr-tensor-print/raw h len0 buf))
     (check-ok rc1 'tensor->string)
     (bytes->string/utf-8 buf #f 0 len1)]
    [else (check-ok rc0 'tensor->string) ""]))

(define (handle->floats h dims)
  (define numel (apply * dims))
  (define out (make-f32vector numel))
  (define-values (rc _numel) (tr-tensor-copy-data/raw h numel out))
  (check-ok rc 'tensor->repr)
  (f32vector->list out))

(define (handle->doubles h dims)
  (define numel (apply * dims))
  (define out (make-f64vector numel))
  (define-values (rc _numel) (tr-tensor-copy-data-f64/raw h numel out))
  (check-ok rc 'tensor->repr)
  (f64vector->list out))

(define (handle->ints h dims)
  (define numel (apply * dims))
  (define out (make-s64vector numel))
  (define-values (rc _numel) (tr-tensor-copy-data-i64/raw h numel out))
  (check-ok rc 'tensor->repr)
  (s64vector->list out))

(define (empty-repr dims dtype)
  (string-append
   "tensor([]"
   (if (equal? dims '(0))
       ""
       (format ", size=(~a)"
               (string-join (map number->string dims) ", ")))
   (case dtype
     [(int64) ", dtype=torch.int64"]
     [(bool) ", dtype=torch.bool"]
     [else (dtype-suffix dtype)])
   ")"))

;; PyTorch names every dtype but its defaults (float32, int64, bool) after
;; a non-empty tensor's values; an empty tensor also names int64 and bool,
;; since no value shows them.
(define (dtype-suffix dtype)
  (case dtype
    [(float64) ", dtype=torch.float64"]
    [(uint8) ", dtype=torch.uint8"]
    [(int8) ", dtype=torch.int8"]
    [(int16) ", dtype=torch.int16"]
    [(int32) ", dtype=torch.int32"]
    [(float16) ", dtype=torch.float16"]
    [(bfloat16) ", dtype=torch.bfloat16"]
    [else ""]))

(define summarize-threshold 1000)
(define edgeitems 3)

;; a break landing between the take and the release strands the handle
(define (free-handle! h #:take [take! void])
  (dynamic-wind
   void
   (lambda ()
     (parameterize-break #f
       (take!)
       (tr-tensor-free/checked h)))
   void))

(define (call-with-slice h d start len proc)
  (define s (check-handle 'tensor->repr (tr-tensor-narrow/raw h d start len)))
  (begin0
    (proc s)
    (free-handle! s)))

(define (handle->summarized-tree h dims d leaf-values)
  (define n (car dims))
  (define last? (null? (cdr dims)))
  (define elide? (> n (* 2 edgeitems)))
  (cond
    [(and last? elide?)
     (append (call-with-slice h d 0 edgeitems
                              (lambda (s) (leaf-values s (list edgeitems))))
             '(ellipsis)
             (call-with-slice h d (- n edgeitems) edgeitems
                              (lambda (s) (leaf-values s (list edgeitems)))))]
    [last? (leaf-values h (list n))]
    [else
     (define (child i)
       (call-with-slice h d i 1
                        (lambda (s)
                          (handle->summarized-tree s (cdr dims) (add1 d)
                                                   leaf-values))))
     (if elide?
         (append (for/list ([i (in-range edgeitems)]) (child i))
                 '(ellipsis)
                 (for/list ([i (in-range (- n edgeitems) n)]) (child i)))
         (for/list ([i (in-range n)]) (child i)))]))

(define (handle->repr h dims)
  (define-values (dtype-rc code) (tr-tensor-dtype/raw h))
  (define dtype (and (zero? dtype-rc) (dtype-code->symbol code)))
  (define numel (apply * dims))
  (define summarize?
    (and (> numel summarize-threshold)
         (for/or ([n (in-list dims)]) (> n (* 2 edgeitems)))))
  (cond
    [(zero? numel) (empty-repr dims dtype)]
    [summarize?
     (define leaf-values
       (cond
         [(integer-dtype? dtype) handle->ints]
         [(eq? dtype 'float64) handle->doubles]
         [else handle->floats]))
     (define tree (handle->summarized-tree h dims 0 leaf-values))
     (define mode
       (cond
         [(integer-dtype? dtype) 'exact-integers]
         [(eq? dtype 'bool) 'booleans]
         [else #f]))
     (tensor-tree->pytorch-repr tree dims #:mode mode
                                #:suffix (dtype-suffix dtype))]
    [(integer-dtype? dtype)
     (tensor->pytorch-repr (handle->ints h dims) dims
                           #:mode 'exact-integers
                           #:suffix (dtype-suffix dtype))]
    [(eq? dtype 'bool)
     (tensor->pytorch-repr (handle->floats h dims) dims
                           #:mode 'booleans)]
    [(eq? dtype 'float64)
     (tensor->pytorch-repr (handle->doubles h dims) dims
                           #:suffix (dtype-suffix dtype))]
    [else
     (tensor->pytorch-repr (handle->floats h dims) dims
                           #:suffix (dtype-suffix dtype))]))

(define-values (prop:cas-field cas-field? cas-field-index) ;; noqa
  (make-struct-type-property 'cas-field))

(struct reading (epoch shape) #:authentic)

(struct tensor-impl (handle [seen #:mutable] [state #:auto #:mutable])
  #:auto-value 'live
  #:authentic
  #:reflection-name 'tensor
  #:property prop:cpointer (struct-field-index handle)
  #:property prop:cas-field (struct-field-index state)
  #:property prop:custom-write
  (lambda (t port _mode)
    (define h (tensor-impl-handle t))
    (write-string
     (cond
       [(not (cpointer-has-tag? h 'Tensor)) "#<tensor (freed)>"]
       [else
        (with-fault-handlers ([(lambda (e) (not (exn:break? e)))
                               (lambda (e)
                                 (when (native-fault? e)
                                   (note-native-fault! "printing a tensor"))
                                 (string-append "#<tensor:"
                                                (shape->string (last-known-shape t))
                                                ">"))])
          (handle->repr h (tensor-impl-shape t)))])
     port)))

(define/checked-out (tensor? v) ;; noqa
  (-> any/c boolean?)
  (define h (and (tensor-impl? v) (tensor-impl-handle v)))
  (and h (cpointer? h) (cpointer-has-tag? h 'Tensor)))

(define tensor-handle tensor-impl-handle)

(define (handle-shape h)
  (let read ([capacity 0])
    (define dims (make-s64vector capacity))
    (define-values (rc ndim) (tr-tensor-shape/raw h capacity dims))
    (cond
      [(= rc 2) (read ndim)]
      [else
       (check-ok rc 'tensor-shape)
       (race-point shape-read h)
       (for/list ([i (in-range ndim)])
         (s64vector-ref dims i))])))

(define reshapes (box 0))

(define (read-shape h)
  (define epoch (unbox reshapes))
  (memory-order-acquire)
  (define shape (handle-shape h))
  (if (eq? epoch 0) shape (reading epoch shape)))

(define (seen-epoch seen)
  (if (reading? seen) (reading-epoch seen) 0))

(define (seen-shape seen)
  (if (reading? seen) (reading-shape seen) seen))

(define (last-known-shape t)
  (seen-shape (tensor-impl-seen t)))

(define (tensor-impl-shape t)
  (define seen (tensor-impl-seen t))
  (cond
    [(eq? (seen-epoch seen) (unbox reshapes)) (seen-shape seen)]
    [(tensor? t)
     (define fresh (read-shape (tensor-impl-handle t)))
     (memory-order-release)
     (set-tensor-impl-seen! t fresh)
     (seen-shape fresh)]
    [else (seen-shape seen)]))

(define (wrap-tensor h)
  (tensor-impl h (read-shape h)))

(define (call-as-reshape who reshape! receiver)
  (define failure
    (with-uninterruptible
      (begin0
        (with-fault-handlers ([void values])
          (check-ok (reshape!) who)
          #f)
        (race-point receiver-reshaped receiver)
        (memory-order-release)
        (cas-add! reshapes 1))))
  (when failure
    (raise failure))
  receiver)

(define tensor-state-index (cas-field-index struct:tensor-impl))

(define (take-state! t)
  (cas-field-claim! t tensor-state-index 'live 'freeing #:site 'tensor-state))

(define (tensor-free! t)
  (define h (tensor-handle t))
  (define (take!)
    (unless (take-state! t)
      (raise-arguments-error 'tensor-free!
                             "the tensor is being freed or was freed"))
    (race-point free-taken h))
  (free-handle! h #:take take!))

;; A tensor already freed, or being freed by another thread, is skipped.
(define (tensors-free! ts)
  (parameterize-break #f
    (define hs
      (for/list ([t (in-list ts)] #:when (take-state! t))
        (define h (tensor-handle t))
        (race-point free-taken h)
        h))
    (unless (null? hs)
      (free-handles! hs))))
