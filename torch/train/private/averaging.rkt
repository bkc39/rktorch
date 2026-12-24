#lang racket/base

(require (only-in racket/list partition remove-duplicates)
         (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in "../../foreign.rkt"
                  copy! device dtype narrow numel reshape shape with-no-grad zeros zeros-like)
         (only-in "../../foreign/addresses.rkt" tensor-data-ptr)
         (only-in "../../foreign/raw/race-points.rkt" race-point)
         (prefix-in g: (only-in "../../generated.rkt" foreach-copy! foreach-lerp-scalar!))
         (only-in "../../nn/layer.rkt" parameters)
         (only-in "../../nn/private/tensor-checks.rkt" float-dtype?)
         (only-in "../../nn/state-dict.rkt" load-tensors! state-dict)
         (only-in "state.rkt"
                  run-averaging run-global-step run-resumes-as run-trainer with-unbroken-change))

(provide averaging-count
         averaging-latest-step
         finish-on-average!
         fresh-averaging
         load-average!
         move-average!
         rule
         scored-weights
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

(define (place t)
  (if (zero? (numel t)) t (list (tensor-data-ptr t) (shape t) (dtype t))))

(define (tracked-weights a r [saved #f])
  (define tr (run-trainer r))
  (define trained (for/hasheq ([p (in-list (parameters tr))]) (values p #t)))
  (define use-buffers? (~> a averaging-rule rule-use-buffers?))
  (define distinct
    (remove-duplicates (state-dict tr) #:key (lambda (entry) (~> entry cdr place))))
  (for/list ([entry (in-list distinct)])
    (match-define (cons name live) entry)
    (weight live
            (kept-copy live (if saved (hash-ref saved name) live))
            (and (float-dtype? (dtype live)) (or use-buffers? (hash-ref trained live #f))))))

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
  (define tracked (if first? (tracked-weights a r) (averaging-tracked a)))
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

(define (scratch-key t) (cons (device t) (dtype t)))

(define (scratch-for ws)
  (define sizes
    (for/fold ([sizes (hash)]) ([w (in-list ws)])
      (define live (weight-live w))
      (hash-update sizes (scratch-key live) (lambda (n) (max n (numel live))) 0)))
  (for/hash ([(key n) (in-hash sizes)])
    (match-define (cons dev dt) key)
    (values key (zeros n #:device dev #:dtype dt))))

(define (exchange! w scratch)
  (match-define (struct* weight ([live live] [kept kept])) w)
  (define held
    (~> scratch (hash-ref (scratch-key live)) (narrow 0 0 (numel live))
        (apply reshape _ (shape live))))
  (copy! held live)
  (copy! live kept)
  (copy! kept held))

(define (swap-average-in! r)
  (define a (run-averaging r))
  (when a
    (define tracked (averaging-tracked a))
    (define scratch (scratch-for tracked))
    (set-averaging-scratch! a scratch)
    (with-unbroken-change weight-swapping r
      (with-no-grad
        (for ([w (in-list tracked)])
          (exchange! w scratch)
          (set-averaging-swapped! a (cons w (averaging-swapped a)))
          (race-point weight-swapped r))))))

(define (swap-average-out! r)
  (define a (run-averaging r))
  (when (and a (swapped? a))
    (define swapped (averaging-swapped a))
    (define scratch (or (averaging-scratch a) (scratch-for swapped)))
    (with-unbroken-change weight-swapping r
      (with-no-grad
        (for ([w (in-list swapped)])
          (exchange! w scratch)
          (set-averaging-swapped! a (cdr (averaging-swapped a)))
          (race-point weight-swapped r)))
      (set-averaging-scratch! a #f))))

(define (finish-on-average! r)
  (swap-average-in! r)
  (define a (run-averaging r))
  (when a
    (set-averaging-scratch! a #f)))

(define (kept-weights a r)
  (define kept
    (for/hash ([w (in-list (averaging-tracked a))])
      (values (place (weight-live w)) (weight-kept w))))
  (for/hash ([entry (in-list (state-dict (run-trainer r)))])
    (match-define (cons name live) entry)
    (values name (hash-ref kept (place live) live))))

(define (live-weights r)
  (~> (run-trainer r) state-dict make-immutable-hash))

(define (scored-weights r)
  (update-average! r)
  (match (run-averaging r)
    [(? averaging? a) #:when (not (swapped? a)) (kept-weights a r)]
    [_ (live-weights r)]))

(define (training-weights r)
  (match (run-averaging r)
    [(? averaging? a) #:when (swapped? a) (kept-weights a r)]
    [_ (live-weights r)]))

(define (load-average! r tree)
  (define a (run-averaging r))
  (set-averaging-latest-step! a (hash-ref tree "global_step"))
  (match tree
    [(hash-table ("state_dict" average) ("current_model_state" trained)
                 ("averaging_state" (hash-table ("n_averaged" n))))
     (unless (zero? n)
       (set-averaging-tracked! a (tracked-weights a r average))
       (set-averaging-count! a n))
     (load-tensors! (run-trainer r) trained)]
    [_ (void)]))

(define (move-average! r)
  (define a (run-averaging r))
  (define (beside w)
    (match-define (struct* weight ([live live] [kept kept])) w)
    (if (equal? (scratch-key live) (scratch-key kept))
        w
        (struct-copy weight w [kept (kept-copy live kept)])))
  (set-averaging-tracked! a (map beside (averaging-tracked a))))
