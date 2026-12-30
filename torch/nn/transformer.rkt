#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre expr keyword ~seq))
         (only-in racket/contract/base
                  -> ->i </c >=/c and/c any contract not/c or/c
                  procedure-arity-includes/c unsupplied-arg?)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../foreign.rkt" + gelu relu)
         (only-in "attention.rkt" MultiheadAttention)
         (only-in (submod "attention.rkt" private)
                  attention-mask/c attention-sequence/c attn-mask-shaped
                  padding-shaped rank same-batch wide)
         (only-in "copy.rkt" layer-copy)
         (only-in "dropout.rkt" Dropout)
         (only-in "layer-list.rkt" LayerList)
         (only-in "layer-norm.rkt" LayerNorm)
         (only-in "layer.rkt" define-layer in-layers layer?)
         (only-in "linear.rkt" Linear)
         (only-in "private/body-forms.rkt" define-field* define-forward))

(define probability/c (and/c real? (>=/c 0) (</c 1)))

(define activation/c
  (or/c 'relu 'gelu 'gelu-tanh (procedure-arity-includes/c 1)))

(define (gelu-tanh x)
  (gelu x #:approximate 'tanh))

(define (activation->procedure activation)
  (case activation
    [(relu) relu]
    [(gelu) gelu]
    [(gelu-tanh) gelu-tanh]
    [else activation]))

(define-syntax-parse-rule
  (transformer/c result:expr
                 ((~seq required-kw:keyword required:expr) ...)
                 ((~seq optional-kw:keyword optional:expr) ...))
  (->i ([d-model exact-positive-integer?]
        #:heads [heads exact-positive-integer?]
        (~@ required-kw required) ...)
       (#:ffn-width [ffn-width exact-positive-integer?]
        #:dropout [p probability/c]
        #:activation [activation activation/c]
        #:norm-first? [norm-first? boolean?]
        #:layer-norm-eps [eps (and/c real? positive?)]
        #:batch-first? [batch-first? boolean?]
        #:bias? [bias? boolean?]
        (~@ optional-kw optional) ...)
       #:pre/name (d-model heads)
       "#:heads divides the model width"
       (zero? (remainder d-model heads))
       [_ result]))

(define (checker who call/c)
  (contract call/c void who 'caller who #f))

(define (encoder-call/c d-model heads batch-first?)
  (->i ([src attention-sequence/c]
        [mask (or/c #f attention-mask/c)]
        [key-padding-mask (or/c #f attention-mask/c)]
        [causal? boolean?]
        [need-weights? boolean?]
        [average-attn-weights? boolean?])
       #:pre/desc (src) (wide "src" src d-model)
       #:pre/desc (src mask)
       (attn-mask-shaped "mask" mask src src heads batch-first?)
       #:pre/desc (src key-padding-mask)
       (padding-shaped "key-padding-mask" key-padding-mask src batch-first?)
       any))

(define (decoder-call/c d-model heads batch-first?)
  (->i ([tgt attention-sequence/c]
        [memory attention-sequence/c]
        [tgt-mask (or/c #f attention-mask/c)]
        [memory-mask (or/c #f attention-mask/c)]
        [tgt-key-padding-mask (or/c #f attention-mask/c)]
        [memory-key-padding-mask (or/c #f attention-mask/c)]
        [tgt-causal? boolean?]
        [memory-causal? boolean?])
       #:pre/desc (tgt) (wide "tgt" tgt d-model)
       #:pre/desc (memory) (wide "memory" memory d-model)
       #:pre/desc (tgt memory)
       (or (= (rank tgt) (rank memory))
           (string-append "tgt and memory are both batched (rank 3)"
                          " or both unbatched (rank 2)"))
       #:pre/desc (tgt memory)
       (same-batch "tgt" tgt "memory" memory batch-first?)
       #:pre/desc (tgt tgt-mask)
       (attn-mask-shaped "tgt-mask" tgt-mask tgt tgt heads batch-first?)
       #:pre/desc (tgt memory memory-mask)
       (attn-mask-shaped "memory-mask" memory-mask tgt memory heads
                         batch-first?)
       #:pre/desc (tgt tgt-key-padding-mask)
       (padding-shaped "tgt-key-padding-mask" tgt-key-padding-mask tgt
                       batch-first?)
       #:pre/desc (tgt memory memory-key-padding-mask)
       (padding-shaped "memory-key-padding-mask" memory-key-padding-mask
                       memory batch-first?)
       any))

(define (residual/weights x norm-first? norm sublayer)
  (define-values (y weights) (sublayer (if norm-first? (norm x) x)))
  (define sum (+ x y))
  (values (if norm-first? sum (norm sum)) weights))

(define (residual x norm-first? norm sublayer)
  (define-values (out _)
    (residual/weights x norm-first? norm
                      (lambda (x) (values (sublayer x) #f))))
  out)

(define (normed norm x)
  (if norm (norm x) x))

(define-layer (TransformerEncoderLayer d-model ;; noqa
                                       #:heads heads
                                       #:ffn-width [ffn-width 2048]
                                       #:dropout [p 0.1]
                                       #:activation [requested 'relu]
                                       #:norm-first? [norm-first? #f]
                                       #:layer-norm-eps [eps 1e-5]
                                       #:batch-first? [batch-first? #f]
                                       #:bias? [bias? #t])
  #:contract (transformer/c transformer-encoder-layer? () ())
  (define-field* [self-attn (MultiheadAttention d-model #:heads heads #:dropout p
                                                #:bias? bias?
                                                #:batch-first? batch-first?)]
                 [linear1 (Linear d-model ffn-width #:bias? bias?)]
                 [dropout (Dropout #:p p)]
                 [linear2 (Linear ffn-width d-model #:bias? bias?)]
                 [norm1 (LayerNorm d-model #:eps eps #:bias? bias?)]
                 [norm2 (LayerNorm d-model #:eps eps #:bias? bias?)]
                 [dropout1 (Dropout #:p p)]
                 [dropout2 (Dropout #:p p)]
                 [activation (activation->procedure requested)])
  (define check
    (checker 'TransformerEncoderLayer (encoder-call/c d-model heads batch-first?)))
  (define-forward (src
                   #:mask [mask #f]
                   #:key-padding-mask [padding #f]
                   #:causal? [causal? #f]
                   #:need-weights? [need-weights? #f]
                   #:average-attn-weights? [average? #t])
    (check src mask padding causal? need-weights? average?)
    (define (attend x weights?)
      (self-attn x x x
                 #:attn-mask mask
                 #:key-padding-mask padding
                 #:causal? causal?
                 #:need-weights? weights?
                 #:average-attn-weights? average?))
    (define (feed-forward x)
      (~> x linear1 activation dropout linear2 dropout2))
    (cond
      [need-weights?
       (define-values (attended weights)
         (residual/weights src norm-first? norm1
                           (lambda (x)
                             (define-values (y weights) (attend x #t))
                             (values (dropout1 y) weights))))
       (values (residual attended norm-first? norm2 feed-forward) weights)]
      [else
       (~> src
           (residual norm-first? norm1 (lambda (x) (dropout1 (attend x #f))))
           (residual norm-first? norm2 feed-forward))])))

(define-layer (TransformerDecoderLayer d-model ;; noqa
                                       #:heads heads
                                       #:ffn-width [ffn-width 2048]
                                       #:dropout [p 0.1]
                                       #:activation [requested 'relu]
                                       #:norm-first? [norm-first? #f]
                                       #:layer-norm-eps [eps 1e-5]
                                       #:batch-first? [batch-first? #f]
                                       #:bias? [bias? #t])
  #:contract (transformer/c transformer-decoder-layer? () ())
  (define (attention)
    (MultiheadAttention d-model #:heads heads #:dropout p #:bias? bias?
                        #:batch-first? batch-first?))
  (define (norm)
    (LayerNorm d-model #:eps eps #:bias? bias?))
  (define-field* [self-attn (attention)]
                 [multihead-attn (attention)]
                 [linear1 (Linear d-model ffn-width #:bias? bias?)]
                 [dropout (Dropout #:p p)]
                 [linear2 (Linear ffn-width d-model #:bias? bias?)]
                 [norm1 (norm)]
                 [norm2 (norm)]
                 [norm3 (norm)]
                 [dropout1 (Dropout #:p p)]
                 [dropout2 (Dropout #:p p)]
                 [dropout3 (Dropout #:p p)]
                 [activation (activation->procedure requested)])
  (define check
    (checker 'TransformerDecoderLayer (decoder-call/c d-model heads batch-first?)))
  (define-forward (tgt memory
                       #:tgt-mask [tgt-mask #f]
                       #:memory-mask [memory-mask #f]
                       #:tgt-key-padding-mask [tgt-padding #f]
                       #:memory-key-padding-mask [memory-padding #f]
                       #:tgt-causal? [tgt-causal? #f]
                       #:memory-causal? [memory-causal? #f])
    (check tgt memory tgt-mask memory-mask tgt-padding memory-padding
           tgt-causal? memory-causal?)
    (~> tgt
        (residual norm-first? norm1
                  (lambda (x)
                    (dropout1 (self-attn x x x
                                         #:attn-mask tgt-mask
                                         #:key-padding-mask tgt-padding
                                         #:causal? tgt-causal?))))
        (residual norm-first? norm2
                  (lambda (x)
                    (dropout2 (multihead-attn x memory memory
                                              #:attn-mask memory-mask
                                              #:key-padding-mask memory-padding
                                              #:causal? memory-causal?))))
        (residual norm-first? norm3
                  (lambda (x)
                    (~> x linear1 activation dropout linear2 dropout3))))))


(define (stack/c element? result?)
  (->i ([spec (or/c exact-positive-integer?
                    element?
                    (and/c (not/c layer?) (-> element?)))]
        #:layers [n exact-positive-integer?])
       (#:norm [norm (or/c boolean? layer?)]
        #:heads [heads exact-positive-integer?]
        #:ffn-width [ffn-width exact-positive-integer?]
        #:dropout [p probability/c]
        #:activation [activation activation/c]
        #:norm-first? [norm-first? boolean?]
        #:layer-norm-eps [eps (and/c real? positive?)]
        #:batch-first? [batch-first? boolean?]
        #:bias? [bias? boolean?])
       #:pre/name (spec heads)
       "a model width needs #:heads"
       (or (not (exact-integer? spec)) (not (unsupplied-arg? heads)))
       #:pre/name (spec heads)
       "#:heads divides the model width"
       (or (not (exact-integer? spec))
           (unsupplied-arg? heads)
           (zero? (remainder spec heads)))
       #:pre/desc (spec norm)
       (or (exact-integer? spec)
           (not (eq? norm #t))
           (string-append "#:norm #t makes a LayerNorm as wide as the model;"
                          " with a layer or a procedure, pass the norm layer"))
       #:pre/desc (spec heads ffn-width p activation norm-first? eps
                        batch-first? bias?)
       (or (exact-integer? spec)
           (andmap unsupplied-arg?
                   (list heads ffn-width p activation norm-first? eps
                         batch-first? bias?))
           (string-append "the layer keywords configure layers built from a"
                          " model width; a layer or a procedure brings its"
                          " own"))
       [_ result?]))

(define (stacked spec n build)
  (define (copies prototype)
    (for/list ([_ (in-range n)]) (layer-copy prototype)))
  (LayerList
   (cond
     [(exact-integer? spec) (copies (build))]
     [(layer? spec) (copies spec)]
     [else (for/list ([_ (in-range n)]) (spec))])))

(define (final-norm requested d-model eps bias?)
  (if (eq? requested #t)
      (LayerNorm d-model #:eps eps #:bias? bias?)
      requested))

(define-layer (TransformerEncoder spec ;; noqa
                                  #:layers n
                                  #:norm [requested #f]
                                  #:heads [heads #f]
                                  #:ffn-width [ffn-width 2048]
                                  #:dropout [p 0.1]
                                  #:activation [activation 'relu]
                                  #:norm-first? [norm-first? #f]
                                  #:layer-norm-eps [eps 1e-5]
                                  #:batch-first? [batch-first? #f]
                                  #:bias? [bias? #t])
  #:contract (stack/c transformer-encoder-layer? transformer-encoder?)
  (define (build)
    (TransformerEncoderLayer spec #:heads heads
                             #:ffn-width ffn-width
                             #:dropout p
                             #:activation activation
                             #:norm-first? norm-first?
                             #:layer-norm-eps eps
                             #:batch-first? batch-first?
                             #:bias? bias?))
  (define-field* [layers (stacked spec n build)]
                 [norm (final-norm requested spec eps bias?)])
  (define-forward (src
                   #:mask [mask #f]
                   #:key-padding-mask [padding #f]
                   #:causal? [causal? #f])
    (normed norm
            (for/fold ([x src]) ([layer (in-layers layers)])
              (layer x #:mask mask #:key-padding-mask padding
                     #:causal? causal?)))))

(define-layer (TransformerDecoder spec ;; noqa
                                  #:layers n
                                  #:norm [requested #f]
                                  #:heads [heads #f]
                                  #:ffn-width [ffn-width 2048]
                                  #:dropout [p 0.1]
                                  #:activation [activation 'relu]
                                  #:norm-first? [norm-first? #f]
                                  #:layer-norm-eps [eps 1e-5]
                                  #:batch-first? [batch-first? #f]
                                  #:bias? [bias? #t])
  #:contract (stack/c transformer-decoder-layer? transformer-decoder?)
  (define (build)
    (TransformerDecoderLayer spec #:heads heads
                             #:ffn-width ffn-width
                             #:dropout p
                             #:activation activation
                             #:norm-first? norm-first?
                             #:layer-norm-eps eps
                             #:batch-first? batch-first?
                             #:bias? bias?))
  (define-field* [layers (stacked spec n build)]
                 [norm (final-norm requested spec eps bias?)])
  (define-forward (tgt memory
                       #:tgt-mask [tgt-mask #f]
                       #:memory-mask [memory-mask #f]
                       #:tgt-key-padding-mask [tgt-padding #f]
                       #:memory-key-padding-mask [memory-padding #f]
                       #:tgt-causal? [tgt-causal? #f]
                       #:memory-causal? [memory-causal? #f])
    (normed norm
            (for/fold ([x tgt]) ([layer (in-layers layers)])
              (layer x memory
                     #:tgt-mask tgt-mask
                     #:memory-mask memory-mask
                     #:tgt-key-padding-mask tgt-padding
                     #:memory-key-padding-mask memory-padding
                     #:tgt-causal? tgt-causal?
                     #:memory-causal? memory-causal?)))))
