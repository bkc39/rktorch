#lang racket/base

(require (only-in racket/list group-by partition remove-duplicates)
         (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in "../../foreign.rkt"
                  copy! device dtype narrow numel reshape shape with-no-grad zeros zeros-like)
         (only-in "../../foreign/addresses.rkt" tensor-storage-ptr)
         (only-in "../../foreign/raw/race-points.rkt" race-point)
         (prefix-in g: (only-in "../../generated.rkt" foreach-copy! foreach-lerp-scalar!))
         (only-in "../../nn/layer.rkt" parameters)
         (only-in "../../nn/private/tensor-checks.rkt" float-dtype?)
         (only-in "../../nn/state-dict.rkt" load-tensors! state-dict)
         (only-in "state.rkt"
                  run-averaging run-global-step run-resumes-as run-trainer with-unbroken-change))

(provide averaging-count
         averaging-latest-step
         checkpointed-weights
         finish-on-average!
         fresh-averaging
         load-average!
         move-average!
         rule
         set-averaging-latest-step!
         settle-average!
         swap-average-in!
         swap-average-out!
         training-weights
         update-average!
         with-latest-step)

(struct rule (decay use-buffers? every start))

(struct averaging (rule tracked count latest-step swapped scratch) #:mutable)

(struct weight (live kept blended?))

(define (fresh-averaging a-rule)
  (averaging a-rule '() 0 0 '() #f))

(define (with-latest-step a step)
  (struct-copy averaging a [latest-step step]))

(define (kept-copy live source)
  (define kept (zeros-like live))
  (with-no-grad (copy! kept source))
  kept)

(define (tracked-weights a r source-of)
  (define tr (run-trainer r))
  (define trained
    (for/hasheqv ([p (in-list (parameters tr))]) (values (tensor-storage-ptr p) #t)))
  (define use-buffers? (~> a averaging-rule rule-use-buffers?))
  (for/list ([entry (in-list (remove-duplicates (state-dict tr) eq? #:key cdr))]
             #:unless (~> entry cdr numel zero?))
    (match-define (cons name live) entry)
    (weight live
            (kept-copy live (source-of name live))
            (and (float-dtype? (dtype live))
                 (or use-buffers? (hash-ref trained (tensor-storage-ptr live) #f))))))

(define (kept-by-live a)
  (for/hasheq ([w (in-list (averaging-tracked a))])
    (values (weight-live w) (weight-kept w))))

(define (swapped? a)
  (pair? (averaging-swapped a)))

(define (due? a r)
  (match-define (struct* averaging ([rule (struct* rule ([every every] [start start]))]
                                    [latest-step latest]))
    a)
  (define step (run-global-step r))
  (define index (sub1 step))
  (and (> step latest) (>= index (or start 0)) (zero? (modulo index every))))

(define (decay-at a index)
  (match (~> a averaging-rule rule-decay)
    [(? procedure? curve) (curve index)]
    [decay decay]))

(define (blend! tracked weight-of-live)
  (define-values (blended copied) (partition weight-blended? tracked))
  (define (in-place! op! ws)
    (unless (null? ws)
      (op! (map weight-kept ws) (map weight-live ws))))
  (with-no-grad
    (in-place! (lambda (kept live) (g:foreach-lerp-scalar! kept live weight-of-live)) blended)
    (in-place! (lambda (kept live) (g:foreach-copy! kept live #f)) copied)))

(define (add-weights! a r)
  (define step (run-global-step r))
  (define n (averaging-count a))
  (define first? (zero? n))
  (define tracked
    (if first?
        (tracked-weights a r (lambda (_name live) live))
        (averaging-tracked a)))
  (define weight-of-live
    (if first? 1.0 (real->double-flonum (- 1.0 (decay-at a (sub1 step))))))
  (with-unbroken-change weight-averaging r
    (if first?
        (set-averaging-tracked! a tracked)
        (blend! tracked weight-of-live))
    (begin
      (set-averaging-count! a (add1 n))
      (set-averaging-latest-step! a step))))

(define (update-average! r)
  (define a (run-averaging r))
  (when (and a (equal? (run-resumes-as r) "batch-end") (due? a r))
    (add-weights! a r)))

(define (settle-average! r)
  (swap-average-out! r)
  (define (give-up e)
    (set-averaging-latest-step! (run-averaging r) (run-global-step r))
    (raise e))
  (with-handlers ([exn:fail? give-up])
    (update-average! r)))

(define (slot t i) (list (device t) (dtype t) i))

(define (scratch-for groups)
  (define sizes
    (for*/fold ([sizes (hash)]) ([group (in-list groups)] [(w i) (in-indexed group)])
      (define live (weight-live w))
      (hash-update sizes (slot live i) (lambda (n) (max n (numel live))) 0)))
  (for/hash ([(key n) (in-hash sizes)])
    (match-define (list dev dt _) key)
    (values key (zeros n #:device dev #:dtype dt))))

(define ((undoing undo!) e)
  (undo!)
  (raise e))

(define (exchange! r group scratch)
  (match-define (list (struct* weight ([live lives] [kept kepts])) ...) group)
  (define helds
    (for/list ([live (in-list lives)] [i (in-naturals)])
      (~> scratch (hash-ref (slot live i)) (narrow 0 0 (numel live))
          (apply reshape _ (shape live)))))
  (for-each copy! helds lives)
  (with-handlers ([void (undoing (lambda () (for-each copy! lives helds)))])
    (for ([live (in-list lives)] [kept (in-list kepts)])
      (copy! live kept)
      (race-point weight-swapped r))
    (with-handlers ([void (undoing (lambda () (for-each copy! kepts lives)))])
      (for ([kept (in-list kepts)] [held (in-list helds)])
        (copy! kept held)
        (race-point weight-kept r)))))

(define (sharing-storage tracked)
  (group-by (lambda (w) (~> w weight-live tensor-storage-ptr)) tracked))

(define (swap-average-in! r)
  (define a (run-averaging r))
  (when (and a (not (swapped? a)))
    (define groups (~> a averaging-tracked sharing-storage))
    (define scratch (scratch-for groups))
    (set-averaging-scratch! a scratch)
    (with-unbroken-change weight-swapping r
      (with-handlers ([void (undoing (lambda () (swap-average-out! r)))])
        (with-no-grad
          (for ([group (in-list groups)])
            (exchange! r group scratch)
            (set-averaging-swapped! a (cons group (averaging-swapped a)))))))))

(define (swap-average-out! r)
  (define a (run-averaging r))
  (when (and a (swapped? a))
    (define swapped (averaging-swapped a))
    (define scratch (or (averaging-scratch a) (scratch-for swapped)))
    (with-unbroken-change weight-swapping r
      (with-no-grad
        (for ([group (in-list swapped)])
          (exchange! r group scratch)
          (set-averaging-swapped! a (cdr (averaging-swapped a)))))
      (set-averaging-scratch! a #f))))

(define (finish-on-average! r)
  (swap-average-in! r)
  (define a (run-averaging r))
  (when a
    (set-averaging-scratch! a #f)))

(define (kept-weights a r)
  (define kept (kept-by-live a))
  (for/hash ([entry (in-list (state-dict (run-trainer r)))])
    (match-define (cons name live) entry)
    (values name (hash-ref kept live live))))

(define (live-weights r)
  (~> (run-trainer r) state-dict make-immutable-hash))

(define (scored-weights r)
  (update-average! r)
  (define a (run-averaging r))
  (if (and a (not (swapped? a)))
      (kept-weights a r)
      (live-weights r)))

(define (training-weights r)
  (define a (run-averaging r))
  (if (and a (swapped? a))
      (kept-weights a r)
      (live-weights r)))

(define checkpointed-weights (make-parameter scored-weights))

(define (load-average! r tree)
  (define a (run-averaging r))
  (set-averaging-latest-step! a (hash-ref tree "global_step"))
  (match tree
    [(hash-table ("state_dict" average) ("current_model_state" trained)
                 ("averaging_state" (hash-table ("n_averaged" n))))
     (define (source-of name _live) (hash-ref average name))
     (unless (zero? n)
       (set-averaging-tracked! a (tracked-weights a r source-of))
       (set-averaging-count! a n))
     (load-tensors! (run-trainer r) trained)]
    [_ (void)]))

(define (move-average! r)
  (define a (run-averaging r))
  (define kept (kept-by-live a))
  (define (source-of _name live) (hash-ref kept live live))
  (unless (hash-empty? kept)
    (set-averaging-tracked! a (tracked-weights a r source-of))))
