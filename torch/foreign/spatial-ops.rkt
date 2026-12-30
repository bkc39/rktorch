#lang racket/base

(require (only-in racket/contract/base ->i and/c listof non-empty-listof or/c unsupplied-arg?)
         (only-in racket/match match)
         (prefix-in g: (only-in "../generated.rkt"
                                adaptive-avg-pool1d
                                adaptive-avg-pool2d
                                adaptive-avg-pool3d
                                avg-pool1d
                                cosine-similarity
                                elu
                                pad
                                pixel-shuffle
                                softplus
                                upsample-bicubic2d
                                upsample-bicubic2d-aa
                                upsample-bilinear2d
                                upsample-bilinear2d-aa
                                upsample-linear1d
                                upsample-nearest-exact1d
                                upsample-nearest-exact2d
                                upsample-nearest-exact3d
                                upsample-nearest1d
                                upsample-nearest2d
                                upsample-nearest3d
                                upsample-trilinear3d))
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "contracts.rkt"
                  feature-batch/c float-verdict index/c nonneg-size-1d/c pos-size-1d/c
                  scalar/c tolerance/c)
         (only-in "math-contracts.rkt"
                  cosine-verdict interpolate-verdict pad-verdict pool-verdict
                  resized-lengths shuffle-verdict)
         (only-in "size.rkt" ->1d)
         (only-in "structs.rkt" tensor?))

(define/contract-out (elu t #:alpha [alpha 1.0])
  (->i ([t tensor?])
       (#:alpha [alpha scalar/c])
       #:pre/desc (t) (float-verdict t #f)
       [result tensor?])
  (g:elu t alpha 1 1))

(define/contract-out (softplus t #:beta [beta 1] #:threshold [threshold 20])
  (->i ([t tensor?])
       (#:beta [beta scalar/c] #:threshold [threshold scalar/c])
       #:pre/desc (t) (float-verdict t #f)
       [result tensor?])
  (g:softplus t beta threshold))

(define/contract-out (cosine-similarity a b [dim 1] #:eps [eps 1e-8])
  (->i ([a tensor?] [b tensor?])
       ([dim index/c] #:eps [eps tolerance/c])
       #:pre/desc (a b dim) (cosine-verdict a b (supplied-or dim 1))
       [result tensor?])
  (g:cosine-similarity a b dim (real->double-flonum eps)))

(define/contract-out (pixel-shuffle t upscale-factor)
  (->i ([t tensor?] [upscale-factor exact-positive-integer?])
       #:pre/desc (t upscale-factor) (shuffle-verdict t upscale-factor)
       [result tensor?])
  (g:pixel-shuffle t upscale-factor))

(define/contract-out (avg-pool1d t kernel-size
                                 #:stride [stride #f]
                                 #:padding [padding 0]
                                 #:ceil-mode? [ceil-mode? #f]
                                 #:count-include-pad? [count-include-pad? #t])
  (->i ([t feature-batch/c] [kernel-size pos-size-1d/c])
       (#:stride [stride (or/c #f pos-size-1d/c)]
        #:padding [padding nonneg-size-1d/c]
        #:ceil-mode? [ceil-mode? boolean?]
        #:count-include-pad? [count-include-pad? boolean?])
       #:pre/desc (kernel-size padding)
       (pool-verdict (->1d kernel-size) (->1d (supplied-or padding 0)))
       [result tensor?])
  (g:avg-pool1d t
                (->1d kernel-size)
                (->1d (or stride kernel-size))
                (->1d padding) ceil-mode? count-include-pad?))

(define/contract-out (pad t padding #:mode [mode 'constant] #:value [value #f])
  (->i ([t tensor?] [padding (listof index/c)])
       (#:mode [mode (or/c 'constant 'reflect 'replicate 'circular)]
        #:value [value (or/c #f real?)])
       #:pre/desc (t padding mode value)
       (pad-verdict t padding (supplied-or mode 'constant) (supplied-or value))
       [result tensor?])
  (g:pad t padding (symbol->string mode) (and value (real->double-flonum value))))

(define positive-real/c (and/c rational? positive?))
(define output-size/c
  (or/c #f exact-positive-integer? (non-empty-listof exact-positive-integer?)))
(define scale-factor/c
  (or/c #f positive-real/c (non-empty-listof positive-real/c)))
(define resize-mode/c
  (or/c 'nearest 'nearest-exact 'area 'linear 'bilinear 'bicubic 'trilinear))

(define/contract-out (interpolate t
                                  #:size [size #f]
                                  #:scale-factor [scale-factor #f]
                                  #:mode [mode 'nearest]
                                  #:align-corners? [align-corners? #f]
                                  #:antialias? [antialias? #f])
  (->i ([t tensor?])
       (#:size [size output-size/c]
        #:scale-factor [scale-factor scale-factor/c]
        #:mode [mode resize-mode/c]
        #:align-corners? [align-corners? boolean?]
        #:antialias? [antialias? boolean?])
       #:pre/desc (t size scale-factor mode align-corners? antialias?)
       (interpolate-verdict t
                            (supplied-or size)
                            (supplied-or scale-factor)
                            (supplied-or mode 'nearest)
                            (not (unsupplied-arg? align-corners?))
                            (supplied-or antialias?))
       [result tensor?])
  (define lengths (resized-lengths t size scale-factor))
  (define scales
    (match scale-factor
      [#f (map (lambda (_) #f) lengths)]
      [(? list?) (map real->double-flonum scale-factor)]
      [_ (map (lambda (_) (real->double-flonum scale-factor)) lengths)]))
  (define (by-dims . ops)
    (list-ref ops (sub1 (length lengths))))
  (define (scaled op)
    (apply op t lengths scales))
  (define (cornered op)
    (apply op t lengths align-corners? scales))
  (match mode
    ['nearest (scaled (by-dims g:upsample-nearest1d g:upsample-nearest2d g:upsample-nearest3d))]
    ['nearest-exact
     (scaled (by-dims g:upsample-nearest-exact1d
                      g:upsample-nearest-exact2d
                      g:upsample-nearest-exact3d))]
    ['area
     ((by-dims g:adaptive-avg-pool1d g:adaptive-avg-pool2d g:adaptive-avg-pool3d) t lengths)]
    ['linear (cornered g:upsample-linear1d)]
    ['bilinear (cornered (if antialias? g:upsample-bilinear2d-aa g:upsample-bilinear2d))]
    ['bicubic (cornered (if antialias? g:upsample-bicubic2d-aa g:upsample-bicubic2d))]
    ['trilinear (cornered g:upsample-trilinear3d)]))
