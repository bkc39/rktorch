#lang racket/base

(require (only-in racket/contract/base
                  -> ->* ->i </c >=/c and/c any/c between/c contract-out
                  flat-named-contract listof or/c)
         (only-in racket/match match match-define)
         (only-in racket/math infinite? nan? pi)
         (only-in threading ~>)
         (only-in "../foreign.rkt"
                  * + - cat dtype index-select length reshape
                  scaled-dot-product-attention shape silu sqrt tensor
                  tensor? to-dtype transpose upsample-nearest2d)
         (only-in "../nn.rkt"
                  Conv2d Dropout Embedding GroupNorm LayerList Linear
                  define-layer in-layers named-children parameters
                  sinusoidal-positions)
         (only-in "../nn/private/body-forms.rkt"
                  define-field define-field* define-forward)
         (only-in "../private/contract.rkt" define/contract-out supplied-or))

(struct schedule (steps betas alphas alpha-bars) ;; noqa
  #:constructor-name make-schedule
  #:omit-define-syntaxes)

(provide (contract-out
          [schedule? (-> any/c boolean?)]
          [schedule-steps (-> schedule? exact-positive-integer?)]
          [schedule-betas (-> schedule? tensor?)]
          [schedule-alphas (-> schedule? tensor?)]
          [schedule-alpha-bars (-> schedule? tensor?)]))

(define (betas->schedule betas)
  (define alphas (for/list ([b (in-list betas)]) (- 1.0 b)))
  (define alpha-bars
    (let loop ([as alphas] [acc 1.0] [out '()])
      (cond
        [(null? as) (reverse out)]
        [else
         (define next (* acc (car as)))
         (loop (cdr as) next (cons next out))])))
  (make-schedule (length betas) (tensor betas) (tensor alphas) (tensor alpha-bars)))

(define variance/c
  (flat-named-contract 'variance (and/c real? (between/c 0.0 1.0))))

(define offset/c
  (flat-named-contract
   'finite-nonnegative-real
   (lambda (v)
     (and (real? v) (>= v 0)
          (let ([f (exact->inexact v)]) (not (or (nan? f) (infinite? f))))))))

(define timesteps/c
  (flat-named-contract
   'int64-vector
   (lambda (v)
     (and (tensor? v) (eq? (dtype v) 'int64) (= 1 (length (shape v)))))))

(define/contract-out (linear-schedule [steps 1000] ;; noqa
                                      #:beta-start [beta-start 1e-4]
                                      #:beta-end [beta-end 0.02])
  (->* []
       [exact-positive-integer? #:beta-start variance/c #:beta-end variance/c]
       schedule?)
  (define span (max 1 (sub1 steps)))
  (betas->schedule
   (for/list ([i (in-range steps)])
     (exact->inexact (+ beta-start (* (- beta-end beta-start) (/ i span)))))))

(define/contract-out (cosine-schedule [steps 1000] #:offset [offset 0.008]) ;; noqa
  (->* [] [exact-positive-integer? #:offset offset/c] schedule?)
  (define (f t)
    (define x (* (/ (+ (/ t steps) offset) (+ 1.0 offset)) (/ pi 2.0)))
    (* (cos x) (cos x)))
  (betas->schedule
   (for/list ([t (in-range steps)])
     (min 0.999 (- 1.0 (/ (f (add1 t)) (f t)))))))

(define/contract-out (q-sample sched x0 t noise) ;; noqa
  (->i ([sched schedule?] [x0 tensor?] [t timesteps/c] [noise tensor?])
       #:pre/name (x0 t noise)
       "one timestep per [N C H W] image, noise of the images' shape"
       (and (= 4 (length (shape x0)))
            (= (car (shape x0)) (car (shape t)))
            (equal? (shape x0) (shape noise)))
       [result tensor?])
  (define a (~> (schedule-alpha-bars sched) (index-select 0 t) (reshape -1 1 1 1)))
  (+ (* (sqrt a) x0) (~> (- 1.0 a) sqrt (* noise))))

(define even-dim/c
  (flat-named-contract 'even-positive-integer
                       (lambda (n) (and (exact-positive-integer? n) (even? n)))))

(define/contract-out (sinusoidal-embedding t dim) ;; noqa
  (-> timesteps/c even-dim/c tensor?)
  (sinusoidal-positions t dim #:layout 'halves))

(define-layer (TimeEmbedding dim) ;; noqa
  #:contract (-> even-dim/c time-embedding?)
  (define-field* [fc1 (Linear dim (* 4 dim))]
                 [fc2 (Linear (* 4 dim) (* 4 dim))])
  (define-forward (t)
    (~> t
        (sinusoidal-embedding dim)
        (to-dtype (~> (parameters fc1) car dtype))
        fc1
        silu
        fc2)))

(define norm-groups 32)

(define channels/c
  (flat-named-contract 'multiple-of-32
                       (lambda (n) (and (exact-positive-integer? n)
                                        (zero? (remainder n norm-groups))))))

(define dropout/c (and/c real? (>=/c 0) (</c 1)))

(define levels/c
  (flat-named-contract 'at-most-five-levels-of-32x32
                       (lambda (l) (and (list? l) (<= 1 (length l) 5)
                                        (andmap exact-positive-integer? l)))))

(define (resolution i) (quotient 32 (expt 2 i)))

(define (reachable? attention mults)
  (for/and ([r (in-list attention)])
    (for/or ([i (in-range (length mults))])
      (= r (resolution i)))))

(define-layer (ResBlock in out t-dim #:dropout [dropout 0.0]) ;; noqa
  #:contract (->* [channels/c channels/c exact-positive-integer?]
                  [#:dropout dropout/c]
                  res-block?)
  (define-field* [norm1 (GroupNorm norm-groups in)]
                 [conv1 (Conv2d in out 3 #:padding 1)]
                 [emb (Linear t-dim out)]
                 [norm2 (GroupNorm norm-groups out)]
                 [drop (Dropout #:p dropout)]
                 [conv2 (Conv2d out out 3 #:padding 1)]
                 [skip (and (not (= in out)) (Conv2d in out 1))])
  (define-forward (x temb)
    (define h (~> x norm1 silu conv1))
    (define shift (~> temb silu emb (reshape (length temb) -1 1 1)))
    (+ (~> (+ h shift) norm2 silu drop conv2) (if skip (skip x) x))))

(define-layer (AttentionBlock channels) ;; noqa
  #:contract (-> channels/c attention-block?)
  (define-field* [norm (GroupNorm norm-groups channels)]
                 [q (Linear channels channels)]
                 [k (Linear channels channels)]
                 [v (Linear channels channels)]
                 [proj (Linear channels channels)])
  (define-forward (x)
    (match-define (list n c h w) (shape x))
    (define tokens (~> (norm x) (reshape n 1 c (* h w)) (transpose 2 3)))
    (define mixed
      (scaled-dot-product-attention (q tokens) (k tokens) (v tokens)))
    (+ x (~> (proj mixed) (transpose 2 3) (reshape n c h w)))))

(define-layer (Downsample channels) ;; noqa
  #:contract (-> channels/c downsample?)
  (define-field conv (Conv2d channels channels 3 #:stride 2 #:padding 1))
  (define-forward (x _temb) (conv x)))

(define-layer (Upsample channels) ;; noqa
  #:contract (-> channels/c upsample?)
  (define-field conv (Conv2d channels channels 3 #:padding 1))
  (define-forward (x) (conv (upsample-nearest2d x))))

(define-layer (Stage res attn)
  (define-field res)
  (define-field attn)
  (define-forward (x temb)
    (define res-out (res x temb))
    (if attn (attn res-out) res-out)))

(define-layer (UNet #:base [base 128] ;; noqa
                    #:mults [mults '(1 2 2 2)]
                    #:blocks [blocks 2]
                    #:attention [attention '(16)]
                    #:dropout [dropout 0.1]
                    #:classes [n-classes #f])
  #:contract (->i ()
                  (#:base [base channels/c]
                   #:mults [mults levels/c]
                   #:blocks [blocks exact-positive-integer?]
                   #:attention [attention (listof exact-positive-integer?)]
                   #:dropout [dropout dropout/c]
                   #:classes [classes (or/c #f exact-positive-integer?)])
                  #:pre/name (mults attention)
                  "every attention resolution must be one of the levels' resolutions"
                  (reachable? (supplied-or attention '(16)) (supplied-or mults '(1 2 2 2)))
                  [result unet?])
  (define t-dim (* 4 base))
  (define levels (length mults))
  (define (width i) (* base (list-ref mults i)))
  (define (stage narrow wide res)
    (Stage (ResBlock narrow wide t-dim #:dropout dropout)
           (and (memv res attention) (AttentionBlock wide))))
  (define-field* [time (TimeEmbedding base)]
                 [classes (and n-classes (Embedding (add1 n-classes) t-dim))]
                 [in-conv (Conv2d 3 base 3 #:padding 1)])
  (define stages '())
  (define skips (list base))
  (define channels base)
  (for ([i (in-range levels)])
    (define wide (width i))
    (for ([_ (in-range blocks)])
      (set! stages (cons (stage channels wide (resolution i)) stages))
      (set! skips (cons wide skips))
      (set! channels wide))
    (unless (= i (sub1 levels))
      (set! stages (cons (Downsample wide) stages))
      (set! skips (cons wide skips))))
  (define-field* [downs (LayerList (reverse stages))]
                 [mid1 (ResBlock channels channels t-dim #:dropout dropout)]
                 [mid-attn (AttentionBlock channels)]
                 [mid2 (ResBlock channels channels t-dim #:dropout dropout)])
  (set! stages '())
  (for ([i (in-range (sub1 levels) -1 -1)])
    (define wide (width i))
    (for ([_ (in-range (add1 blocks))])
      (set! stages (cons (stage (+ channels (car skips)) wide (resolution i)) stages))
      (set! skips (cdr skips))
      (set! channels wide))
    (unless (zero? i)
      (set! stages (cons (Upsample wide) stages))))
  (define-field* [ups (LayerList (reverse stages))]
                 [out-norm (GroupNorm norm-groups (width 0))]
                 [out-conv (Conv2d (width 0) 3 3 #:padding 1)])
  (define-forward (x t y)
    (define images (car (shape x)))
    (define (per-image? v)
      (and (tensor? v) (eq? (dtype v) 'int64) (equal? (shape v) (list images))))
    (unless (and (match (shape x) [(list _ 3 32 32) #t] [_ #f])
                 (per-image? t)
                 (if classes (per-image? y) (not y)))
      (raise-arguments-error 'UNet
                             "an [N 3 32 32] batch with one int64 timestep and, when conditional, one int64 label per image; no labels otherwise"
                             "images" x "timesteps" t "labels" y))
    (define temb
      (let ([te (time t)])
        (if classes (+ te (classes y)) te)))
    (define x0 (in-conv x))
    (define-values (bottom stack)
      (for/fold ([down x0] [stack (list x0)]) ([layer (in-layers downs)])
        (define next (layer down temb))
        (values next (cons next stack))))
    (define middle (~> (mid1 bottom temb) mid-attn (mid2 temb)))
    (define-values (top _rest)
      (for/fold ([up middle] [rest stack]) ([layer (in-layers ups)])
        (if (upsample? layer)
            (values (layer up) rest)
            (values (layer (cat (list up (car rest)) 1) temb) (cdr rest)))))
    (~> top out-norm silu out-conv)))

(define/contract-out (unet-classes net) ;; noqa
  (-> unet? (or/c #f exact-positive-integer?))
  (define embedding (assoc "classes" (named-children net)))
  (and embedding (sub1 (car (shape (car (parameters (cdr embedding))))))))
