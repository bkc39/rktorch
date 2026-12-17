#lang scribble/lp2

@(require torch/scribblings/labels
          (for-label (only-in torch/generated
                              foreach-lerp-scalar! linalg-vector-norm mean-dim)
                     torch/data/loader torch/vision/augment torch/vision/cifar10
                     torch/vision/vit))

@title[#:tag "ex-dino"]{DINO: a Vision Transformer trained without labels}

DINO (Caron et al., @italic{Emerging Properties in Self-Supervised Vision
Transformers}, ICCV 2021) trains a network to agree with itself. A student and
a teacher, two copies of one network, see different crops of the same images,
and the student learns to predict the teacher's output. The teacher is not
trained: it is a running average of the student. This chapter writes the method
as a @racket[define-trainer], with its logic in the trainer's hooks, around the
Vision Transformer of @secref["ex-vit"]. The twin,
@filepath{examples/python/19_dino.py}, is the same recipe in plain PyTorch, and
the tests hold the two to each other step for step: live where PyTorch is
installed, and elsewhere against a trace of the twin committed beside the tests.

@chunk[<r19-require>
(require (only-in racket/match match match-define)
         (only-in racket/math pi)
         torch torch/nn torch/data/loader torch/train
         (only-in torch/generated foreach-lerp-scalar! linalg-vector-norm mean-dim)
         (only-in torch/vision/augment crop-view multi-crop)
         (only-in torch/vision/cifar10 cifar10-dataset load-cifar10-fixture)
         (only-in torch/vision/vit VisionTransformer))]

@chunk[<r19-provide>
(provide Dino clip-val dino-config dino-curves dino-net dino-views fit-dino
         run-example small-config train-dino)]

@racket[dino-config] holds the sizes and the parts of the schedule that depend on
the run. @racket[small-config] is the one the tests train, with the same layers,
narrower.

@chunk[<r19-config>
(define dino-config
  (hasheq 'patch 4 'width 192 'depth 9 'heads 3
          'head-width 1024 'bottleneck 256 'prototypes 4096
          'batch 256 'lr 5e-4 'warmup-epochs 10 'temp-epochs 30))

(define small-config
  (hash-set* dino-config
             'width 8 'depth 2 'heads 2 'head-width 16 'bottleneck 8 'prototypes 16
             'batch 64 'lr 4e-2 'warmup-epochs 1 'temp-epochs 2))]

@section[#:tag "ex-dino-network"]{The network}

The backbone is a @racket[VisionTransformer] without a classifier, which answers
the class token. It reads 32-pixel and 16-pixel crops alike, resizing its
position embedding to the grid it is given. The head is a three-layer perceptron
into a narrow bottleneck, scaled to unit length, and then a linear layer onto the
prototypes, the classes DINO invents for itself.

That last layer is weight-normed with its gain fixed at 1, so each prototype is a
direction: only @racket[v] trains, and the layer uses its rows at unit length.
@racket[unit] works in float32 because a norm taken in half precision is too
coarse.

@chunk[<r19-network>
(define (unit x)
  (define y (to-dtype x 'float32))
  (/ y (clamp (linalg-vector-norm y 2.0 '(-1) #t #f) #:min 1e-12)))

(define-layer WeightNormed (v)
  #:init (in out)
  (set! v (Parameter (kaiming-uniform (list out in))))
  #:forward (x)
  (|@| x (T (unit v))))

(define (reinitialise! m)
  (with-no-grad
    (for ([p (in-list (parameters m))])
      (copy! p (match (shape p)
                 [(list width) (zeros width)]
                 [dims (trunc-normal-init dims #:std 0.02)]))))
  m)

(define-layer DinoHead (mlp last-layer)
  #:init (width hidden bottleneck prototypes)
  (set! mlp (reinitialise! (Sequential (Linear width hidden) gelu
                                       (Linear hidden hidden) gelu
                                       (Linear hidden bottleneck))))
  (set! last-layer (WeightNormed bottleneck prototypes))
  #:forward (x)
  (~> x mlp unit last-layer))

(define-layer DinoNet (backbone head)
  #:forward (x)
  (~> x backbone head))

(define (dino-net config)
  (match-define (hash-table ('patch patch) ('width width) ('depth depth) ('heads heads)
                            ('head-width head-width) ('bottleneck bottleneck)
                            ('prototypes prototypes))
    config)
  (DinoNet (VisionTransformer #:image-size 32 #:patch patch #:width width
                              #:depth depth #:heads heads)
           (DinoHead width head-width bottleneck prototypes)))]

@section[#:tag "ex-dino-views"]{The views}

Each image gives eight views: two global ones, 32-pixel crops of at least 40
percent of the area, and six local ones, 16-pixel crops of at most 40 percent.
The teacher sees the global views only, so the student has to predict from a
part what the teacher reads from most of the image. Every view is mirrored,
colour-jittered and grayscaled at random by @racket[crop-view]'s defaults, which
are DINO's, and the second global view may be solarized. @racket[multi-crop]
draws them on the device for the whole batch. CIFAR-10's loader gives pixels in
-1 to 1 and a view takes 0 to 1.

@chunk[<r19-views>
(define (cifar-view size scale #:solarize-p [solarize-p 0.0])
  (crop-view #:size size #:scale scale #:solarize-p solarize-p
             #:mean '(0.4914 0.4822 0.4465) #:std '(0.2470 0.2435 0.2616)))

(define global-scale '(0.4 1.0))
(define global-views
  (list (cifar-view 32 global-scale) (cifar-view 32 global-scale #:solarize-p 0.2)))
(define local-views
  (for/list ([_ (in-range 6)])
    (cifar-view 16 '(0.05 0.4))))

(define (dino-views images)
  (multi-crop (~> images (+ 1) (/ 2)) global-views local-views))]

@section[#:tag "ex-dino-loss"]{The loss}

Both outputs become distributions over the prototypes, and the loss is the
cross-entropy of each student view against each teacher view of the same image,
leaving out the pairs where both are the same view. Nothing here stops the two
networks from agreeing on one constant answer. Two changes to the teacher's
output do. Subtracting the centre, a running mean of the teacher's outputs, keeps
any one prototype from winning everywhere; a temperature lower than the
student's sharpens the distribution, which keeps it from going flat.

@chunk[<r19-loss>
(define student-temp 0.1)

(define (dino-loss predictions targets center teacher-temp)
  (define batch (quotient (numel targets) (* (length global-views) (numel center))))
  (define (by-view t)
    (in-tensor (reshape t -1 batch (numel center))))
  (define teacher-views (~> targets (- center) (/ teacher-temp) (softmax -1) by-view))
  (define student-views (~> predictions (/ student-temp) (log-softmax -1) by-view))
  (define terms
    (for*/list ([(t i) (in-indexed teacher-views)]
                [(s j) (in-indexed student-views)]
                #:unless (= i j))
      (/ (sum (* t s)) (- batch))))
  (/ (apply + terms) (length terms)))]

@section[#:tag "ex-dino-schedules"]{The schedules}

Four numbers move during the run. The learning rate rises linearly and then
follows a cosine down; the weight decay and the teacher's momentum follow a cosine
up, so the teacher changes less and less; and the teacher's temperature rises over
the first epochs, since a low one is needed early but a higher one trains better.
The first three are functions of the step and the last of the epoch.

@chunk[<r19-schedules>
(define weight-decay 0.04)

(define ((cosine start end steps #:warmup [warmup 0]) t)
  (cond
    [(< t warmup) (/ (* start t) warmup)]
    [else
     (define angle (/ (* pi (- t warmup)) (- steps warmup)))
     (+ end (* 0.5 (- start end) (+ 1 (cos angle))))]))

(define ((ramp start end epochs) epoch)
  (~> (- end start) (* (min epoch epochs)) (/ epochs) (+ start)))

(define (dino-curves config epochs epoch-steps)
  (match-define (hash-table ('batch batch) ('lr lr) ('warmup-epochs warmup-epochs)
                            ('temp-epochs temp-epochs))
    config)
  (define steps (* epochs epoch-steps))
  (hasheq 'lr (cosine (/ (* lr batch) 256) 1e-6 steps #:warmup (* warmup-epochs epoch-steps))
          'weight-decay (cosine weight-decay 0.4 steps)
          'momentum (cosine 0.996 1.0 steps)
          'teacher-temp (ramp 0.04 0.07 temp-epochs)))]

@section[#:tag "ex-dino-trainer"]{The trainer}

The teacher is a @racket[layer-copy] of the student that tracks no gradients.
The centre is a @racket[Buffer], so a checkpoint holds it as it holds the two
networks. @racket[define-hparams] names the two scheduled values that belong to the
method and not to the optimizer.

Each part of the method sits in the hook that runs at its moment.
@racket[define-callbacks] declares the four schedules: the trainer cannot work
without them, so it brings them itself. @racket[on-after-batch-transfer] turns the
batch into views once it is on the device and drops the labels.
@racket[on-after-backward] runs between the backward pass and the clip. In the
first epoch it clears the last layer's gradient, so that the clip does not count it
and AdamW passes over it, weight decay included: early on, the prototypes would
chase a teacher that knows nothing yet. Clearing a gradient is
@racket[zero-grads!]'s job, and it takes an optimizer, hence the one made for the
purpose. @racket[on-train-batch-end] runs after the optimizer step. There
@racket[follow!] moves the teacher toward the new student, and the centre toward
the mean of the outputs the teacher gave in this step.

A callback that saves inside an epoch does so in the same hook but ahead of the
trainer, so its file would pair a new student with an old teacher. The training
step therefore leaves its targets in @racket[owed] with the step count they were
made at, and @racket[on-save-checkpoint] calls @racket[follow!] too: whichever
hook comes first after the optimizer step makes the move, once.

AdamW decays the weights but, as @racket[weight-decay-param-groups] splits them,
not the biases, the norms, the class token or the position embedding, so the
weight-decay schedule is written to group 0 alone.

@chunk[<r19-trainer>
(define freeze-epochs 1)
(define center-momentum 0.9)

(define (teacher-of student)
  (define teacher (layer-copy student))
  (for ([p (in-list (parameters teacher))])
    (requires-grad! p #f))
  teacher)

(define (move-toward! averages values momentum)
  (with-no-grad
    (foreach-lerp-scalar! averages values (- 1.0 momentum))))

(define (clear-gradients! m)
  (~> (parameters m) (sgd #:lr 0.0) zero-grads!))

(define (follow! owed step teacher student momentum center)
  (match owed
    [(cons before targets)
     #:when (< before step)
     (move-toward! (parameters teacher) (parameters student) momentum)
     (move-toward! (list center) (list (mean-dim targets '(0) #t #f)) center-momentum)
     #f]
    [_ owed]))

(define-trainer Dino (student teacher center momentum teacher-temp curves views owed)
  (define-init (config #:epochs epochs #:epoch-steps epoch-steps #:views [make-views dino-views])
    (set! student (dino-net config))
    (set! teacher (teacher-of student))
    (set! center (Buffer (zeros 1 (hash-ref config 'prototypes))))
    (set! curves (dino-curves config epochs epoch-steps))
    (set! momentum ((hash-ref curves 'momentum) 0))
    (set! teacher-temp ((hash-ref curves 'teacher-temp) 0))
    (set! views make-views)
    (set! owed #f))
  (define-hparams momentum teacher-temp)
  (define-forward (x)
    ((child-ref teacher "backbone") x))
  (define-optimizers
    (adamw (weight-decay-param-groups student #:weight-decay weight-decay)))
  (define-callbacks
    (define (curve name) (hash-ref curves name))
    (list (param-group-scheduler 'lr (curve 'lr))
          (param-group-scheduler 'weight-decay (curve 'weight-decay) #:groups '(0))
          (hparam-scheduler 'momentum (curve 'momentum))
          (hparam-scheduler 'teacher-temp (curve 'teacher-temp) #:interval 'epoch)))
  (define-hook (on-after-batch-transfer images _labels)
    (views images))
  (define-training-step (globals locals)
    (define targets
      (with-no-grad (to-dtype (teacher globals) 'float32)))
    (define predictions
      (~> (list (student globals) (student locals)) cat (to-dtype 'float32)))
    (define loss (dino-loss predictions targets center teacher-temp))
    (log! 'train/loss loss #:on-epoch? #t)
    (set! owed (cons (run-global-step run) targets))
    loss)
  (define-hook (on-after-backward)
    (when (< (run-epoch run) freeze-epochs)
      (~> student (child-ref "head") (child-ref "last-layer") clear-gradients!)))
  (define-hook (on-train-batch-end _loss _extra . _views)
    (set! owed (follow! owed (run-global-step run) teacher student momentum center)))
  (define-hook (on-save-checkpoint _tree)
    (set! owed (follow! owed (run-global-step run) teacher student momentum center))))]

Applied to images, the trainer answers the teacher's backbone features, which are
what DINO is trained for; the student and both heads are scaffolding.

@section[#:tag "ex-dino-fit"]{The fit}

@racket[fit-dino] trains on a dataset of images and labels, though nothing reads
the labels: seeded shuffled batches, the last partial one dropped, and the gradient
norm clipped at @racket[clip-val]. It answers the run and the trainer.
@racket[run-example] is the offline entry the tests drive, the small network for
three epochs on the committed 256-image fixture.

@chunk[<r19-fit>
(define clip-val 3.0)

(define (fit-dino train-set config #:epochs epochs #:seed seed #:device device
                  #:precision [precision '32-true] #:logger [logger #f]
                  #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (with-default-device device
    (manual-seed! seed)
    (define loader
      (dataloader train-set #:batch-size (hash-ref config 'batch)
                  #:shuffle? #t #:drop-last? #t #:generator (make-generator seed)))
    (define dino (Dino config #:epochs epochs #:epoch-steps (dataloader-length loader)))
    (define run
      (fit dino loader #:max-epochs epochs #:gradient-clip-val clip-val
           #:precision precision #:logger logger #:callbacks callbacks
           #:ckpt-path ckpt-path))
    (values run dino)))

(define (run-example #:device [device (accelerator-if-available)]
                     #:precision [precision '32-true] #:callbacks [callbacks '()])
  (define-values (images labels) (load-cifar10-fixture))
  (fit-dino (tensor-dataset images labels) small-config #:epochs 3 #:seed 0
            #:device device #:precision precision #:callbacks callbacks))]

@racket[train-dino] is the full run: ViT-Tiny, nine blocks deep, on the 50,000
training images held on the device, in mixed precision.

@chunk[<r19-train>
(define (train-dino #:epochs [epochs 200] #:seed [seed 0]
                    #:device [device (accelerator-if-available)]
                    #:precision [precision 'bf16-mixed] #:logger [logger #f]
                    #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (fit-dino (cifar10-dataset 'train #:device device) dino-config
            #:epochs epochs #:seed seed #:device device #:precision precision
            #:logger logger #:callbacks callbacks #:ckpt-path ckpt-path))]

@chunk[<*>
  <r19-require>
  <r19-provide>
  <r19-config>
  <r19-network>
  <r19-views>
  <r19-loss>
  <r19-schedules>
  <r19-trainer>
  <r19-fit>
  <r19-train>]
