#lang racket/base

(require (only-in racket/contract/base -> ->* list/c or/c)
         (only-in racket/string string-replace)
         (only-in threading ~>)
         (only-in "../foreign.rkt"
                  + adaptive-avg-pool2d flatten relu)
         (only-in "../foreign/contracts.rkt" image-batch/c rgb-image-batch/c)
         (only-in "../nn/batch-norm.rkt" BatchNorm2d)
         (only-in "../nn/conv.rkt" Conv2d MaxPool2d)
         (only-in "../nn/layer.rkt" define-layer)
         (only-in "../nn/linear.rkt" Linear)
         (only-in "../nn/private/body-forms.rkt" define-field* define-forward)
         (only-in "../nn/sequential.rkt" Sequential)
         (only-in "../nn/state-dict.rkt" load-state!)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "weights.rkt" pretrained-weights))

(define (projection in out stride)
  (and (or (not (= stride 1)) (not (= in out)))
       (Sequential (Conv2d in out 1 #:stride stride #:bias? #f)
                   (BatchNorm2d out))))

(define-layer (BasicBlock in out #:stride [stride 1]) ;; noqa
  #:contract (->* [exact-positive-integer? exact-positive-integer?]
                  [#:stride exact-positive-integer?]
                  basic-block?)
  (define-field* [conv1 (Conv2d in out 3 #:stride stride #:padding 1 #:bias? #f)]
                 [bn1 (BatchNorm2d out)]
                 [conv2 (Conv2d out out 3 #:padding 1 #:bias? #f)]
                 [bn2 (BatchNorm2d out)]
                 [shortcut (projection in out stride)])
  (define-forward ([x : image-batch/c])
    (relu (+ (~> x conv1 bn1 relu conv2 bn2)
             (if shortcut (shortcut x) x)))))

(define-layer (Bottleneck in width #:stride [stride 1]) ;; noqa
  #:contract (->* [exact-positive-integer? exact-positive-integer?]
                  [#:stride exact-positive-integer?]
                  bottleneck?)
  (define-field* [conv1 (Conv2d in width 1 #:bias? #f)]
                 [bn1 (BatchNorm2d width)]
                 [conv2 (Conv2d width width 3 #:stride stride #:padding 1 #:bias? #f)]
                 [bn2 (BatchNorm2d width)]
                 [conv3 (Conv2d width (* 4 width) 1 #:bias? #f)]
                 [bn3 (BatchNorm2d (* 4 width))]
                 [shortcut (projection in (* 4 width) stride)])
  (define-forward ([x : image-batch/c])
    (relu (+ (~> x conv1 bn1 relu conv2 bn2 relu conv3 bn3)
             (if shortcut (shortcut x) x)))))

(define four-stage-depths/c
  (list/c exact-positive-integer? exact-positive-integer?
          exact-positive-integer? exact-positive-integer?))

(define (expansion block) (if (eq? block 'basic) 1 4))

(define (stage block in width blocks stride)
  (define make (if (eq? block 'basic) BasicBlock Bottleneck))
  (define out (* (expansion block) width))
  (apply Sequential
         (make in width #:stride stride)
         (for/list ([_ (in-range (sub1 blocks))])
           (make out width))))

(define-layer (ResNet #:classes [classes 10] ;; noqa
                      #:base [base 64]
                      #:blocks [blocks '(2 2 2 2)])
  #:predicate resnet?
  #:contract (->* []
                  [#:classes exact-positive-integer?
                   #:base exact-positive-integer?
                   #:blocks four-stage-depths/c]
                  resnet?)
  (define-field* [stem (Conv2d 3 base 3 #:padding 1 #:bias? #f)]
                 [bn (BatchNorm2d base)]
                 [layer1 (stage 'basic base base (list-ref blocks 0) 1)]
                 [layer2 (stage 'basic base (* 2 base) (list-ref blocks 1) 2)]
                 [layer3 (stage 'basic (* 2 base) (* 4 base) (list-ref blocks 2) 2)]
                 [layer4 (stage 'basic (* 4 base) (* 8 base) (list-ref blocks 3) 2)]
                 [fc (Linear (* 8 base) classes)])
  (define-forward ([x : rgb-image-batch/c])
    (~> x stem bn relu layer1 layer2 layer3 layer4
        (adaptive-avg-pool2d 1) (flatten 1) fc)))

(define block/c (or/c 'basic 'bottleneck))

(define-layer (ImageNetResNet blocks ;; noqa
                              #:block [block 'basic]
                              #:classes [classes 1000])
  #:predicate imagenet-resnet?
  #:contract (->* [four-stage-depths/c]
                  [#:block block/c #:classes exact-positive-integer?]
                  imagenet-resnet?)
  (define e (expansion block))
  (define-field* [conv1 (Conv2d 3 64 7 #:stride 2 #:padding 3 #:bias? #f)]
                 [bn1 (BatchNorm2d 64)]
                 [maxpool (MaxPool2d 3 #:stride 2 #:padding 1)]
                 [layer1 (stage block 64 64 (list-ref blocks 0) 1)]
                 [layer2 (stage block (* 64 e) 128 (list-ref blocks 1) 2)]
                 [layer3 (stage block (* 128 e) 256 (list-ref blocks 2) 2)]
                 [layer4 (stage block (* 256 e) 512 (list-ref blocks 3) 2)]
                 [fc (Linear (* 512 e) classes)])
  (define-forward ([x : rgb-image-batch/c])
    (~> x conv1 bn1 relu maxpool layer1 layer2 layer3 layer4
        (adaptive-avg-pool2d 1) (flatten 1) fc)))

(define/contract-out (torchvision-key key) ;; noqa
  (-> string? string?)
  (string-replace (string-replace key ".downsample." ".shortcut.") "_" "-"))

(define (head-key? key) (regexp-match? #rx"^fc[.]" key))

(define (pretrained who blocks block checkpoint pretrained? classes)
  (define net (ImageNetResNet blocks #:block block #:classes classes))
  (when pretrained?
    (define path (pretrained-weights checkpoint))
    (cond
      [(= classes 1000) (load-state! net path #:rename torchvision-key)]
      [else
       (define-values (missing unexpected)
         (load-state! net path
                      #:strict? #f
                      #:rename (lambda (key)
                                 (and (not (head-key? key))
                                      (torchvision-key key)))))
       (define backbone-missing
         (filter (lambda (key) (not (head-key? key))) missing))
       (unless (and (null? backbone-missing) (null? unexpected))
         (raise-arguments-error who
                                "the checkpoint does not fit the backbone"
                                "missing" backbone-missing
                                "unexpected" unexpected))]))
  net)

(define builder/c
  (->* [] [#:pretrained? boolean? #:classes exact-positive-integer?]
       imagenet-resnet?))

(define/contract-out (resnet18 #:pretrained? [pretrained? #f] ;; noqa
                               #:classes [classes 1000])
  builder/c
  (pretrained 'resnet18 '(2 2 2 2) 'basic 'resnet18-imagenet1k-v1 pretrained?
              classes))

(define/contract-out (resnet34 #:pretrained? [pretrained? #f] ;; noqa
                               #:classes [classes 1000])
  builder/c
  (pretrained 'resnet34 '(3 4 6 3) 'basic 'resnet34-imagenet1k-v1 pretrained?
              classes))

(define/contract-out (resnet50 #:pretrained? [pretrained? #f] ;; noqa
                               #:classes [classes 1000])
  builder/c
  (pretrained 'resnet50 '(3 4 6 3) 'bottleneck 'resnet50-imagenet1k-v1
              pretrained? classes))
