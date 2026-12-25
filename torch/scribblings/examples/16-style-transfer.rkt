#lang scribble/lp2

@(require (only-in racket/format ~r)
          (only-in torch/scribblings/common photo)
          torch/scribblings/labels
          (for-label torch/vision/image torch/vision/transforms
                     torch/vision/vgg))

@title[#:tag "ex-style-transfer"]{Painting a photograph in the style of another}

Neural style transfer, after Gatys, Ecker and Bethge (@italic{A Neural
Algorithm of Artistic Style}, 2015), PyTorch's tutorial and ocaml-torch's
@tt{neural_transfer} example. Nothing here is trained: the network is
VGG-16's convolutional half with torchvision's ImageNet weights, frozen,
and what the optimizer changes is the pixels of an image. The image starts
as the photograph and is pushed two ways at once. Its activations deep in
the network should stay close to the photograph's, which keeps what the
picture shows; and the correlations between feature channels, their Gram
matrices, should match the painting's at five depths, which carries over
brush strokes, colour and texture while ignoring where things are.

@chunk[<r16-require>
(require (only-in racket/match match-define)
         torch torch/nn
         (only-in torch/vision/image read-image)
         (only-in torch/vision/transforms
                  convert-image-dtype imagenet-normalize resize)
         (only-in torch/vision/vgg vgg16-features))]

@chunk[<r16-provide>
(provide pick-device load-image frozen-vgg style-layers content-layer
         activations gram-matrix style-transfer)]

@bold{The images.} Each is decoded to RGB, scaled to floats in
@tt{[0, 1]}, resized so its shorter side is @racket[size], and given a
batch dimension of one.

@chunk[<r16-data>
(define (pick-device)
  (accelerator-if-available))

(define (load-image path size device)
  (~> (read-image path #:mode 'rgb #:device device)
      convert-image-dtype
      (resize size)
      (unsqueeze 0)))]

@bold{The network.} VGG-16's features are thirteen 3-by-3 convolutions
with a ReLU after each and a 2-by-2 max-pool after every stage. Its weights
never change, so none of them requires a gradient; the gradient still
flows through them to the image.

@chunk[<r16-network>
(define (frozen-vgg device #:pretrained? [pretrained? #t])
  (define net (to (vgg16-features #:pretrained? pretrained?) device))
  (for ([p (in-parameters net)])
    (requires-grad! p #f))
  net)]

@bold{Where to look.} The tutorial's choice, which is also ocaml-torch's:
style at the first five convolutions, indices 0, 2, 5, 7 and 10 of the
features, and content at the fourth, index 7. A convolution's output is
read before its ReLU, as the tutorial reads it.

@chunk[<r16-layers>
(define style-layers '(0 2 5 7 10))
(define content-layer 7)]

@bold{Activations.} The image is normalised with ImageNet's statistics,
as the network was trained, and run through the features step by step,
keeping the outputs at the wanted indices and stopping after the last.

@chunk[<r16-activations>
(define (activations net image layers)
  (define last-layer (apply max layers))
  (for/fold ([x (imagenet-normalize image)]
             [found (hash)]
             #:result found)
            ([(step i) (in-indexed (in-layers (child-ref net "features")))]
             #:break (> i last-layer))
    (define y (step x))
    (values y (if (memv i layers) (hash-set found i y) found))))]

@bold{Gram matrices.} A feature map of shape @tt{[N, C, H, W]} becomes a
@tt{C}-by-@tt{C} matrix of how strongly each pair of channels fires
together, summed over every position, so where a texture appears no
longer matters. Dividing by the number of entries keeps the five layers
on comparable scales. (The literate reader reserves a bare
@litchar["@"], so this file's source spells the matrix product
@tt["|@|"]; it renders, and is written in ordinary code, as
@racket[|@|].)

@chunk[<r16-gram>
(define (gram-matrix features)
  (match-define (list n c h w) (shape features))
  (define m (reshape features (* n c) (* h w)))
  (/ (|@| m (T m)) (* n c h w)))]

@bold{The losses.} How far an image is from the painting, summed over the
five style layers, and from the photograph.

@chunk[<r16-losses>
(define (image-losses net image style-grams content-target)
  (define found
    (activations net image (cons content-layer style-layers)))
  (values (for/fold ([total 0.0])
                    ([i (in-list style-layers)])
            (+ total (mse-loss (gram-matrix (hash-ref found i))
                               (hash-ref style-grams i))))
          (mse-loss (hash-ref found content-layer) content-target)))]

@bold{The optimisation.} The targets are computed once, without a
gradient. The image starts as a copy of the photograph, and every step
runs it through the network, weighs the style loss a million times more
heavily than the content loss, and takes an Adam step on the pixels, which
are then clamped back into @tt{[0, 1]}. Each step reports its step number
and both losses.

@bold{Which image to keep.} Adam overshoots now and then at this rate: both
losses jump, and take many steps to come back down. The last image can be
one of those, so @racket[style-transfer] returns the image with the lowest
weighted loss, the quantity being minimised. A step's losses belong to the
image before its update, so that is the image copied, and one more pass
scores the image after the last update. The third result says how many
updates the returned image has had, and its two losses.
@racket[#:keep 'last] returns the last image instead.

@chunk[<r16-transfer>
(define (style-transfer net content style
                        #:steps [steps 300]
                        #:lr [lr 0.02]
                        #:style-weight [style-weight 1e6]
                        #:content-weight [content-weight 1.0]
                        #:keep [keep 'best])
  (define-values (style-grams content-target)
    (with-no-grad
      (define s (activations net style style-layers))
      (values (for/hash ([i (in-list style-layers)])
                (values i (gram-matrix (hash-ref s i))))
              (hash-ref (activations net content (list content-layer))
                        content-layer))))
  (define (weigh style-loss content-loss)
    (+ (* style-loss style-weight) (* content-loss content-weight)))
  (define image (zeros-like content))
  (copy! image content)
  (requires-grad! image #t)
  (define kept-image (zeros-like content))
  (define (keep-better kept record)
    (cond
      [(or (eq? keep 'last)
           (not kept)
           (< (apply weigh (cdr record)) (apply weigh (cdr kept))))
       (with-no-grad (copy! kept-image image))
       record]
      [else kept]))
  (define opt (adam (list image) #:lr lr))
  (define-values (losses kept)
    (for/fold ([losses '()]
               [kept #f]
               #:result (values (reverse losses) kept))
              ([updates (in-range steps)])
      (zero-grads! opt)
      (define-values (style-loss content-loss)
        (image-losses net image style-grams content-target))
      (backward! (weigh style-loss content-loss))
      (define both (list (item style-loss) (item content-loss)))
      (define now-kept (keep-better kept (cons updates both)))
      (step! opt)
      (with-no-grad
        (copy! image (clamp image #:min 0.0 #:max 1.0)))
      (values (cons (cons (add1 updates) both) losses) now-kept)))
  (define-values (style-loss content-loss)
    (with-no-grad (image-losses net image style-grams content-target)))
  (define last-record (list steps (item style-loss) (item content-loss)))
  (values kept-image losses (keep-better kept last-record)))]

@section{What it produces}

@(define results
   (call-with-input-file
     (collection-file-path "style-transfer.rktd" "torch" "scribblings" "results")
     read))

@(define (fixture . path)
   (apply collection-file-path (car (reverse path))
          "torch" "vision" "fixtures" (reverse (cdr (reverse path)))))

The honey bee from the library's fixtures, @italic{The Starry Night}, and
what @(number->string (hash-ref results 'steps)) steps make of them at
@(number->string (hash-ref results 'size)) pixels, as
@filepath{scripts/style-transfer-results.rkt} ran them on
@(hash-ref results 'device) in @(number->string (hash-ref results 'seconds))
seconds on @(hash-ref results 'date). The image is the one after
@(number->string (car (hash-ref results 'kept))) updates, whose weighted
loss was the lowest:

@tabular[#:sep @hspace[1]
         (list (list (photo (fixture "hymenoptera" "bees" "honey-bee.jpg")
                            #:scale 0.45)
                     (photo (fixture "style" "starry-night.jpg") #:scale 0.45)
                     (photo (collection-file-path "style-transfer.png" "torch"
                                                  "scribblings" "results")
                            #:scale 0.45)))]

The style loss falls by more than three orders of magnitude while the
content loss, zero while the image is still the photograph, climbs and
settles: the image gives up some of the photograph to take on the
painting.

@(define (loss-row heading losses)
   (list heading
         (~r (car losses) #:notation 'exponential #:precision 2)
         (~r (cadr losses) #:precision 1)))

@tabular[#:sep @hspace[2]
         (append
          (list (list @bold{step} @bold{style loss} @bold{content loss}))
          (for/list ([record (in-list (hash-ref results 'losses))]
                     #:when (or (= 1 (car record))
                                (zero? (modulo (car record) 200))))
            (loss-row (number->string (car record)) (cdr record)))
          (list (loss-row "kept" (cdr (hash-ref results 'kept)))))]

@chunk[<*>
<r16-require>
<r16-provide>
<r16-data>
<r16-network>
<r16-layers>
<r16-activations>
<r16-gram>
<r16-losses>
<r16-transfer>]
