#lang racket/base

(require (only-in racket/list append-map list-update make-list)
         (only-in racket/match match match-define)
         (only-in "../foreign/raw/cas.rkt" cas-update!)
         (only-in (submod "param-group.rkt" private)
                  grouped? make-param-group param-group-settings param-group-tensors))

(provide group-store
         store-add!
         store-count
         store-cycle-bounds
         store-cycle-gaps
         store-fill-cycle!
         store-groups
         store-initial-lrs
         store-initial-lrs!
         store-load!
         store-owns?
         store-params
         store-partition
         store-ref
         store-set!
         store-set-all!
         store-set-cycle!
         store-set-each!
         store-update-each!
         store-values)

(struct store (groups-box initial-lrs-box cycle-bounds-box cycle-box
                          [params #:mutable] [owner #:mutable] defaults))

(define (setting v)
  (if (boolean? v) v (real->double-flonum v)))

(define (filled defaults g)
  (make-param-group (param-group-tensors g)
                    (for/fold ([h defaults]) ([(k v) (in-hash (param-group-settings g))])
                      (hash-set h k (setting v)))))

(define (group-store params defaults)
  (define base
    (for/hasheq ([(k v) (in-hash defaults)])
      (values k (setting v))))
  (define groups
    (if (grouped? params)
        (map (lambda (g) (filled base g)) params)
        (list (make-param-group params base))))
  (define owner
    (for/fold ([owner (hasheq)]) ([(g i) (in-indexed groups)])
      (with-owned owner g i)))
  (store (box groups) (box (make-list (length groups) #f)) (box (make-list (length groups) #f))
         (box #f) (append-map param-group-tensors groups) owner base))

(define (with-owned owner g i)
  (for/fold ([owner owner]) ([p (in-list (param-group-tensors g))])
    (hash-set owner p i)))

(define (add-last! b v)
  (cas-update! b (lambda (vs) (append vs (list v)))))

(define (store-add! st given)
  (define g (filled (store-defaults st) given))
  (define owner (with-owned (store-owner st) g (store-count st)))
  (define params (append (store-params st) (param-group-tensors g)))
  (parameterize-break #f
    (add-last! (store-initial-lrs-box st) #f)
    (add-last! (store-cycle-bounds-box st) #f)
    (set-store-owner! st owner)
    (set-store-params! st params)
    (add-last! (store-groups-box st) g)
    (void)))

(define (store-groups st)
  (unbox (store-groups-box st)))

(define (store-owns? st p)
  (hash-has-key? (store-owner st) p))

(define (store-count st)
  (length (store-groups st)))

(define (setting-of g key)
  (hash-ref (param-group-settings g) key))

(define (store-ref st i key)
  (setting-of (list-ref (store-groups st) i) key))

(define (settings-values groups key)
  (map (lambda (g) (setting-of g key)) groups))

(define (store-values st key)
  (settings-values (store-groups st) key))

(define (with-setting g key v)
  (make-param-group (param-group-tensors g) (hash-set (param-group-settings g) key (setting v))))

(define (update-groups! st f)
  (cas-update! (store-groups-box st) f)
  (void))

(define (store-set! st i key v)
  (update-groups! st (lambda (gs) (list-update gs i (lambda (g) (with-setting g key v))))))

(define (store-set-all! st key v)
  (update-groups! st (lambda (gs) (map (lambda (g) (with-setting g key v)) gs))))

(define (one-per-group xs gs)
  (append xs (make-list (- (length gs) (length xs)) #f)))

(define (store-update-each! st key f xs)
  (define (updated-group g x)
    (with-setting g key (f x (setting-of g key))))
  (define (updated gs)
    (map updated-group gs (one-per-group xs gs)))
  (settings-values (cas-update! (store-groups-box st) updated) key))

(define (store-set-each! st key vs)
  (store-update-each! st key (lambda (v _) v) vs)
  (void))

(define (store-initial-lrs! st initial)
  (define groups (store-groups st))
  (cas-update! (store-initial-lrs-box st)
               (lambda (initials)
                 (for/list ([g (in-list groups)] [recorded (in-list initials)])
                   (or initial recorded (setting-of g 'lr))))))

(define (store-initial-lrs st)
  (unbox (store-initial-lrs-box st)))

(define (store-set-cycle! st initial bounds)
  (cas-update! (store-cycle-bounds-box st) (lambda (olds) (map (lambda (_) bounds) olds)))
  (set-box! (store-cycle-box st) (list initial bounds (store-count st))))

(define (store-cycle-bounds st)
  (unbox (store-cycle-bounds-box st)))

(define (without-cycle st)
  (for/list ([i (in-list (store-initial-lrs st))] [b (in-list (store-cycle-bounds st))])
    (not (and (real? i) b))))

(define (store-cycle-gaps st)
  (match-define (list _ _ covered) (unbox (store-cycle-box st)))
  (define missing (without-cycle st))
  (define some-cycle? (and (memq #f missing) #t))
  (for/list ([missing? (in-list missing)] [i (in-naturals)]
             #:when (and missing? (or some-cycle? (>= i covered))))
    i))

(define (store-fill-cycle! st)
  (match-define (list initial bounds _) (unbox (store-cycle-box st)))
  (define missing (without-cycle st))
  (define (filled olds new)
    (for/list ([old (in-list olds)] [m? (in-list missing)]) (if m? new old)))
  (cas-update! (store-initial-lrs-box st) (lambda (olds) (filled olds initial)))
  (cas-update! (store-cycle-bounds-box st) (lambda (olds) (filled olds bounds)))
  (void))

(define (store-load! st settings initial-lrs cycle-bounds)
  (update-groups! st (lambda (gs)
                       (for/list ([g (in-list gs)] [h (in-list settings)])
                         (make-param-group (param-group-tensors g)
                                           (for/hasheq ([(k v) (in-hash h)])
                                             (values k (setting v)))))))
  (cas-update! (store-initial-lrs-box st) (lambda (_) initial-lrs))
  (cas-update! (store-cycle-bounds-box st) (lambda (_) cycle-bounds))
  (void))

(define (store-partition st qs gs)
  (match (store-groups st)
    [(list g) (list (list (param-group-settings g) qs gs))]
    [groups
     (define owner (store-owner st))
     (for/list ([(g i) (in-indexed groups)]
                #:do [(define-values (oqs ogs) (owned-by owner i qs gs))]
                #:unless (null? oqs))
       (list (param-group-settings g) oqs ogs))]))

(define (owned-by owner i qs gs)
  (for/lists (oqs ogs) ([q (in-list qs)] [g (in-list gs)]
                        #:when (eqv? (hash-ref owner q) i))
    (values q g)))
