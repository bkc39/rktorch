#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre ...+ expr id))
         (only-in racket/contract/base
                  -> ->i any/c contract-out flat-named-contract listof
                  or/c unsupplied-arg?)
         (only-in racket/list first range)
         (only-in racket/match == match)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../foreign.rkt"
                  cpu-generator/c draw-seed gen:sized index-select
                  make-generator randperm select)
         (only-in (submod "../foreign.rkt" unchecked)
                  device device-type length narrow shape tensor tensor? to)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "dataset.rkt"
                  collate/c dataset-batch dataset-device dataset-length
                  dataset-ref dataset? default-collate default-collate?
                  define-dataset gen:dataset indices->list indices/c)
         (only-in "workers.rkt"
                  abort-workers! built call-with-abort join-workers! raised raised?
                  receive-batch request-batch! start-workers stop-workers!))

(provide (all-from-out "dataset.rkt"))

(define (run-start indices n)
  (cond
    [(tensor? indices) #f]
    [else
     (define start (first indices))
     (and (for/and ([i (in-list indices)] [k (in-naturals start)]) (= i k))
          (<= (+ start (length indices)) n)
          start)]))

(define batched/c
  (flat-named-contract 'batched-tensor
                       (lambda (v) (and (tensor? v) (pair? (shape v))))))

(define batched-tensors/c (listof batched/c))

(define (same-leading-dimension? t more)
  (for/and ([u (in-list more)])
    (= (car (shape u)) (car (shape t)))))

(define (same-device? t more)
  (for/and ([u (in-list more)])
    (equal? (device u) (device t))))

(define-dataset tensor-dataset (tensors) ;; noqa
  #:contract (->i ([t batched/c])
                  #:rest [more batched-tensors/c]
                  #:pre/name (t more) "tensors of the same leading dimension"
                  (same-leading-dimension? t more)
                  #:pre/name (t more) "tensors on the same device"
                  (same-device? t more)
                  [result tensor-dataset?])
  #:init (t . more)
  (set! tensors (cons t more))
  #:length (car (shape (first tensors)))
  #:ref (i)
  (apply values (for/list ([t (in-list tensors)]) (select t 0 i)))
  #:device (device (first tensors))
  #:batch (indices collate)
  (cond
    [(not (default-collate? collate))
     (collate (for/list ([i (in-list (indices->list indices))])
                (for/list ([t (in-list tensors)]) (select t 0 i))))]
    [else
     (define n (car (shape (first tensors))))
     (define start (run-start indices n))
     (apply values
            (cond
              [start
               (for/list ([t (in-list tensors)])
                 (narrow t 0 start (length indices)))]
              [else
               (define dev (device (first tensors)))
               (define index
                 (if (tensor? indices)
                     (to indices dev)
                     (tensor indices #:dtype 'int64 #:device dev)))
               (for/list ([t (in-list tensors)])
                 (index-select t 0 index))]))]))

(struct dataloader (dataset batch-size shuffle? drop-last? collate generator ;; noqa
                    workers prefetch)
  #:constructor-name make-dataloader
  #:omit-define-syntaxes
  #:methods gen:sized
  [(define (length loader) (batch-count loader))]
  #:property prop:sequence (lambda (loader) (in-dataloader loader)))

(define (host-dataset? ds)
  (define dev (dataset-device ds))
  (or (not dev) (eq? (device-type dev) 'cpu)))

(define/contract-out (dataloader ds ;; noqa
                                 #:batch-size [batch-size 1]
                                 #:shuffle? [shuffle? #f]
                                 #:drop-last? [drop-last? #f]
                                 #:collate [collate default-collate]
                                 #:generator [generator #f]
                                 #:workers [workers 0]
                                 #:prefetch [prefetch 2])
  (->i ([ds dataset?])
       (#:batch-size [batch-size exact-positive-integer?]
        #:shuffle? [shuffle? boolean?]
        #:drop-last? [drop-last? boolean?]
        #:collate [collate collate/c]
        #:generator [generator (or/c cpu-generator/c #f)]
        #:workers [workers exact-nonnegative-integer?]
        #:prefetch [prefetch exact-positive-integer?])
       #:pre/name (ds shuffle?)
       "a shuffled loader needs a non-empty dataset within randperm's size range"
       (or (unsupplied-arg? shuffle?)
           (not shuffle?)
           (< 0 (dataset-length ds) (expt 2 63)))
       #:pre/name (ds workers)
       "workers build CPU tensors: a dataset on an accelerator takes #:workers 0"
       (or (unsupplied-arg? workers) (zero? workers) (host-dataset? ds))
       #:pre/name (workers prefetch)
       "#:prefetch counts batches per worker and needs #:workers above 0"
       (or (unsupplied-arg? prefetch)
           (and (not (unsupplied-arg? workers)) (positive? workers)))
       [result dataloader?])
  (make-dataloader ds batch-size shuffle? drop-last? collate generator
                   workers prefetch))

(provide (contract-out [dataloader? (-> any/c boolean?)]))

(define/contract-out (dataloader-length loader) ;; noqa
  (-> dataloader? exact-nonnegative-integer?)
  (batch-count loader))

(define (batch-count loader)
  (define n (dataset-length (dataloader-dataset loader)))
  (define b (dataloader-batch-size loader))
  (if (dataloader-drop-last? loader)
      (quotient n b)
      (quotient (+ n b -1) b)))

(define (short-last-batch? loader)
  (and (not (dataloader-drop-last? loader))
       (~> loader
           dataloader-dataset
           dataset-length
           (remainder (dataloader-batch-size loader))
           positive?)))

(define (sampler-walk loader)
  (define ds (dataloader-dataset loader))
  (define n (dataset-length ds))
  (define b (dataloader-batch-size loader))
  (define g (dataloader-generator loader))
  (define shuffle? (dataloader-shuffle? loader))
  (define count (batch-count loader))
  (define closing (if (short-last-batch? loader) (sub1 count) count))
  (define base (draw-seed #:generator g))
  (define sampler #f)
  (define (sampler!)
    (unless sampler
      (set! sampler (or g (make-generator (draw-seed)))))
    sampler)
  (define perm #f)
  (define (permutation!)
    (unless perm
      (define drawn (randperm n #:generator (sampler!)))
      (define dev (dataset-device ds))
      (set! perm (if dev (to drawn dev) drawn)))
    perm)
  (define closed? #f)
  (define (close!)
    (permutation!)
    (unless closed?
      (randperm n #:generator (sampler!))
      (set! closed? #t)))
  (define (indices k)
    (define start (* k b))
    (define len (min b (- n start)))
    (define drawn
      (cond
        [(>= k count) #f]
        [shuffle? (narrow (permutation!) 0 start len)]
        [else (range start (+ start len))]))
    (when (and shuffle? (>= k closing))
      (close!))
    drawn)
  (values base count indices))

(define (epoch-batches loader)
  (define-values (_base count indices) (sampler-walk loader))
  (define (batch k)
    (dataset-batch (dataloader-dataset loader) (indices k) (dataloader-collate loader)))
  (define (finish!)
    (void (indices count)))
  (values count batch finish! void))

(define (worker-epoch-batches loader breaks)
  (define workers (dataloader-workers loader))
  (define-values (base count indices) (sampler-walk loader))
  (parameterize-break #f
    (define pool (start-workers (dataloader-dataset loader) (dataloader-collate loader)
                                workers base))
    (pool-batches pool count indices (* workers (dataloader-prefetch loader)) breaks)))

(define (pool-batches pool count indices ahead breaks)
  (define failure #f)
  ;; a break between batch's return and the sequence recording its values
  ;; asks for the same k again
  (define taken #f)
  (define (abort! v)
    (set! failure (raised v))
    (set! taken #f)
    (abort-workers! pool))
  (define (set-up thunk)
    (call-with-abort abort! (lambda () (call-with-break-parameterization breaks thunk))))
  (define (refill! r)
    (match (indices r)
      [#f (void)]
      [batch-indices (request-batch! pool r batch-indices)]))
  (define (received! k result)
    (cond
      [(raised? result) (void)]
      [(= k (sub1 count))
       (refill! (+ k ahead))
       (stop-workers! pool)]
      [else (refill! (+ k ahead))]))
  (define (receive-once! k breakable?)
    (match taken
      [(cons (== k) result) result]
      [_ (set! taken #f)
         (define result (receive-batch pool k breakable?))
         (set! taken (cons k result))
         (call-with-abort abort! (lambda () (received! k result)))
         result]))
  (define (batch k)
    (define breakable? (break-enabled))
    (parameterize-break #f
      (match (or failure (receive-once! k breakable?))
        [(built values-list) (apply values values-list)]
        [(raised v)
         (abort! v)
         (raise v)])))
  (define (exhausted!)
    (set! taken #f)
    (indices count)
    (join-workers! pool))
  (define (abandoned!)
    (set! taken #f)
    (join-workers! pool))
  (set-up (lambda ()
            (for ([r (in-range ahead)])
              (refill! r))))
  (values count batch exhausted! abandoned!))

(define (abandonable-traversal loader [breaks (current-break-parameterization)])
  (if (zero? (dataloader-workers loader))
      (call-with-break-parameterization breaks (lambda () (epoch-batches loader)))
      (worker-epoch-batches loader breaks)))

(define (traversal loader)
  (define-values (count batch finish! _abandon!) (abandonable-traversal loader))
  (values count batch finish!))

(define (call-with-traversal loader proc)
  (define breaks (current-break-parameterization))
  (parameterize-break #f
    (define-values (count batch finish! abandon!) (abandonable-traversal loader breaks))
    (define last-fetched? #f)
    (define (counted-batch k)
      (begin0 (call-with-values (lambda () (batch k)) list)
              (when (= k (sub1 count))
                (set! last-fetched? #t))))
    (dynamic-wind void
                  (lambda ()
                    (begin0 (call-with-break-parameterization breaks
                                                              (lambda () (proc count counted-batch)))
                            (when last-fetched?
                              (finish!))))
                  abandon!)))

(define-syntax-parse-rule (with-traversal ([count:id batch:id] loader:expr) body:expr ...+)
  (call-with-traversal loader (lambda (count batch) body ...)))

(module+ private
  (provide dataloader-generator dataloader-prefetch dataloader-workers sampler-walk traversal
           with-traversal))

(define/contract-out (in-dataloader loader) ;; noqa
  (-> dataloader? sequence?)
  (make-do-sequence
   (lambda ()
     (define-values (count batch finish!) (traversal loader))
     (values batch
             add1
             0
             (lambda (k)
               (or (< k count)
                   (begin
                     (finish!)
                     #f)))
             #f
             #f))))

(define/contract-out (in-epochs loader n-epochs) ;; noqa
  (-> dataloader? exact-nonnegative-integer? sequence?)
  (make-do-sequence
   (lambda ()
     (define e 0)
     (define k 0)
     (define count 0)
     (define batch #f)
     (define finish! void)
     (define started? #f)
     ;; an epoch starts when its first batch is asked for, and the one
     ;; before it is finished then, so a loop that stops on another sequence
     ;; leaves the stream where its last batch left it
     (define (more?)
       (cond
         [(>= e n-epochs) #f]
         [(not started?)
          (define-values (c b f) (traversal loader))
          (set! count c)
          (set! batch b)
          (set! finish! f)
          (set! k 0)
          (set! started? #t)
          (more?)]
         [(< k count) #t]
         [else
          (finish!)
          (set! e (add1 e))
          (set! started? #f)
          (more?)]))
     (values (lambda (_i)
               (call-with-values (lambda () (batch k))
                                 (lambda vals (apply values e vals))))
             (lambda (i)
               (set! k (add1 k))
               (add1 i))
             0
             (lambda (_i) (more?))
             #f
             #f))))
