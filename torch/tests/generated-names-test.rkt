#lang racket/base

(module+ test
  (require (only-in racket/file file->lines)
           (only-in racket/match match)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/set list->seteq set-count set-empty? set-intersect set-subtract subset?)
           rackunit
           (only-in threading ~>>)
           (only-in torch/private/exports export-names)
           (only-in version/utils version<?)
           (only-in "private/parity-manifest.rkt" entry-name entry-no-retry?)
           (only-in "private/parity-tables.rkt" bound-ops))

  (define-runtime-path racket-base-names "../../codegen/racket-base-names.txt")
  (define names-written-by "9.3")

  (define (exports module)
    (list->seteq (export-names module)))

  (define manifest (bound-ops))

  (define names-before-the-denylist
    '(abs-tensor adaptive-avg-pool2d add-tensor add-tensor! addcdiv! addcmul!
      affine-grid-generator amp-foreach-non-finite-check-and-unscale! amp-update-scale! argsort
      avg-pool2d batch-norm binary-cross-entropy-with-logits broadcast-to cat clamp
      constant-pad-nd conv-transpose2d-input conv1d conv2d copy! cos-tensor cross-entropy-loss
      ctc-loss-intlist cudnn-rnn-flatten-weight div-scalar! div-tensor! dot dropout embedding
      eq-scalar eq-tensor fill-scalar! flip floor-tensor fmod-scalar foreach-add-list!
      foreach-add-scalar! foreach-addcdiv-scalar! foreach-addcdiv-scalarlist!
      foreach-addcmul-scalar! foreach-clamp-max-scalar! foreach-clamp-min-scalar! foreach-copy!
      foreach-div-scalarlist! foreach-lerp-scalar! foreach-mul-scalar! foreach-mul-tensor!
      foreach-norm-scalar foreach-sqrt! fused-adam! fused-adamw! fused-sgd! gather ge-scalar
      ge-tensor grid-sampler-2d group-norm gru-input gt-scalar gt-tensor huber-loss index-add!
      index-copy! index-fill-int-scalar! index-fill-int-tensor! index-select index-tensor l1-loss
      layer-norm le-scalar le-tensor leaky-relu lerp-scalar! lerp-tensor! linalg-vector-norm
      linear lstm-input lt-scalar lt-tensor masked-fill-scalar masked-fill-scalar!
      masked-fill-tensor! masked-scatter! masked-select matmul max-pool2d maximum mean-dim minimum
      mm mul-tensor! multinomial mv narrow ne-scalar ne-tensor nll-loss nonzero random-from!
      repeat-interleave-self-int reshape round-tensor scaled-dot-product-attention scatter-add!
      scatter-src! scatter-value! select-int silu sin-tensor slice-tensor sort-tensor
      sum-dim-intlist take take-along-dim topk tril triu upsample-bicubic2d upsample-bilinear2d
      upsample-bilinear2d-aa where-scalar where-scalarother where-scalarself where-self))

  (test-case "every name bound before the denylist is still exported"
    (check-equal? (set-count (list->seteq names-before-the-denylist)) 125)
    (check-equal? (set-subtract (list->seteq names-before-the-denylist) (exports 'torch/generated))
                  (list->seteq '())))

  (test-case "no generated name is one of racket/base's"
    (check-equal? (set-intersect (exports 'torch/generated) (exports 'racket/base))
                  (list->seteq '())))

  (test-case "the generator's list of racket/base names is this Racket's"
    (define listed (~>> racket-base-names file->lines (map string->symbol) list->seteq))
    (check-true (subset? (exports 'racket/base) listed))
    (check-true (or (version<? (version) names-written-by)
                    (set-empty? (set-subtract listed (exports 'racket/base))))))

  (test-case "torch exports no binding of the generated tier"
    (define torch-names (make-base-empty-namespace))
    (define (source name)
      (match (identifier-binding (namespace-symbol->identifier name))
        [(list* module _) (~>> module module-path-index-resolve resolved-module-path-name (format "~a"))]
        [_ ""]))
    (parameterize ([current-namespace torch-names])
      (namespace-require 'torch)
      (check-equal? (for/list ([name (in-list (export-names 'torch))]
                               #:when (regexp-match? #rx"/torch/generated/" (source name)))
                      name)
                    '())))

  (test-case "the manifest names what torch/generated exports"
    (check-equal? (list->seteq (map entry-name manifest)) (exports 'torch/generated)))

  (test-case "the ops the allowlist flagged no-retry are the computed ones"
    (define before (list->seteq names-before-the-denylist))
    (define computed (~>> manifest (filter entry-no-retry?) (map entry-name) list->seteq))
    (check-equal? (set-intersect computed before)
                  (list->seteq '(batch-norm dropout gru-input lstm-input multinomial
                                            scaled-dot-product-attention)))))
