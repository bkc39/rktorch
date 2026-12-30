#lang scribble/lp2

@(require torch/scribblings/labels
          (for-label torch/data/loader torch/vision/augment
                     torch/vision/cifar10 torch/vision/transforms
                     torch/vision/vit))

@title[#:tag "ex-dino"]{DINO: a Vision Transformer trained without labels}

DINO (Caron et al., @italic{Emerging Properties in Self-Supervised Vision
Transformers}, ICCV 2021) trains a network to agree with itself. A student and
a teacher, two copies of one network, see different crops of the same images,
and the student learns to predict the teacher's output. The teacher is not
trained: it is a running average of the student. This chapter writes the method
as a @racket[define-trainer] around the Vision Transformer of
@secref["ex-vit"]. Its twin, @filepath{examples/python/19_dino.py}, is the same
recipe in plain PyTorch, and the tests hold the two to each other.

@chunk[<r19-require>
(require (only-in file/glob glob)
         (only-in racket/list first last list-prefix? make-list)
         (only-in racket/match match match-define)
         (only-in racket/math pi)
         torch torch/nn torch/data/loader torch/train
         (only-in torch/vision/augment crop-view multi-crop)
         (only-in torch/vision/cifar10 cifar10-dataset load-cifar10-fixture)
         (only-in torch/vision/transforms normalize)
         (only-in torch/vision/vit VisionTransformer))]

Two reductions over one dimension come from @racketidfont{torch/generated}, the
uncontracted bindings under @racketmodname[torch].

@chunk[<r19-generated>
(code:line (require (only-in torch/generated linalg-vector-norm mean-dim)))]

@chunk[<r19-provide>
(provide Dino clip-val dino-callbacks dino-config dino-curves dino-net
         dino-views fit-dino plain-features run-example seed-directory
         small-config train-dino)]

@racket[dino-config] holds the sizes and the parts of the schedule that depend
on the run. @racket[small-config] is the same network, narrower, for a CPU.

@chunk[<r19-config>
(define dino-config
  (hasheq 'patch 4 'width 192 'depth 9 'heads 3
          'head-width 1024 'bottleneck 256 'prototypes 4096
          'batch 256 'lr 5e-4 'warmup-epochs 10 'temp-epochs 30))

(define small-config
  (hash-set* dino-config
             'width 8 'depth 2 'heads 2
             'head-width 16 'bottleneck 8 'prototypes 16
             'batch 64 'lr 4e-2 'warmup-epochs 1 'temp-epochs 2))]

@section[#:tag "ex-dino-network"]{The network}

The backbone is a @racket[VisionTransformer] without a classifier, which answers
the class token. It reads 32-pixel and 16-pixel crops alike, resizing its
position embedding to the grid it is given. The head is a three-layer perceptron
into a narrow bottleneck, scaled to unit length, and then a linear layer onto
the prototypes, the classes DINO invents for itself.

That last layer is weight-normed with its gain fixed at 1, so each prototype is
a direction. @racket[unit] works in float32 because a norm taken in half
precision is too coarse.

@chunk[<r19-network>
(define (unit x)
  (define y (to-dtype x 'float32))
  (/ y (clamp (linalg-vector-norm y 2.0 '(-1) #t #f) #:min 1e-12)))

(define-layer (WeightNormed in out)
  (define-field v (Parameter (kaiming-uniform (list out in))))
  (define-forward (x)
    (|@| x (T (unit v)))))

(define (reinitialise! m)
  (with-no-grad
    (for ([p (in-list (parameters m))])
      (copy! p (match (shape p)
                 [(list width) (zeros width)]
                 [dims (trunc-normal-init dims #:std 0.02)]))))
  m)

(define-layer (DinoHead width hidden bottleneck prototypes)
  (define-field* [mlp (reinitialise! (Sequential (Linear width hidden) gelu
                                                 (Linear hidden hidden) gelu
                                                 (Linear hidden bottleneck)))]
                 [last-layer (WeightNormed bottleneck prototypes)])
  (define-forward (x)
    (~> x mlp unit last-layer)))

(define-layer (DinoNet backbone head)
  (define-field backbone)
  (define-field head)
  (define-forward (x)
    (~> x backbone head)))

(define (dino-net config)
  (match-define
    (hash-table ('patch patch) ('width width) ('depth depth) ('heads heads)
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
(define cifar-mean '(0.4914 0.4822 0.4465))
(define cifar-std '(0.2470 0.2435 0.2616))

(define (unit-range images)
  (~> images (+ 1) (/ 2)))

(define (cifar-view size scale #:solarize-p [solarize-p 0.0])
  (crop-view #:size size #:scale scale #:solarize-p solarize-p
             #:mean cifar-mean #:std cifar-std))

(define global-scale '(0.4 1.0))
(define global-views
  (list (cifar-view 32 global-scale)
        (cifar-view 32 global-scale #:solarize-p 0.2)))
(define local-views
  (for/list ([_ (in-range 6)])
    (cifar-view 16 '(0.05 0.4))))

(define (dino-views images)
  (multi-crop (unit-range images) global-views local-views))]

@section[#:tag "ex-dino-loss"]{The loss}

Both outputs become distributions over the prototypes, and the loss is the
cross-entropy of each student view against each teacher view of the same image,
leaving out the pairs where both are the same view.

Nothing there stops the two networks from agreeing on one constant answer. Two
changes to the teacher's output do: subtracting the centre, a running mean of
its outputs, keeps any one prototype from winning everywhere, and a temperature
lower than the student's keeps the distribution from going flat.

@chunk[<r19-loss>
(define student-temp 0.1)

(define (teacher-distribution targets center temp)
  (~> targets (- center) (/ temp) (softmax -1)))

(define (rows t)
  (first (shape t)))

(define (soft-cross-entropy p log-q)
  (/ (sum (* p log-q)) (- (rows p))))

(define (by-view t views)
  (in-tensor (reshape t views -1 (last (shape t)))))

(define (dino-loss predictions targets center teacher-temp)
  (define teacher-views (length global-views))
  (define student-views (+ teacher-views (length local-views)))
  (define p (teacher-distribution targets center teacher-temp))
  (define log-q (~> predictions (/ student-temp) (log-softmax -1)))
  (define terms
    (for*/list ([(t i) (in-indexed (by-view p teacher-views))]
                [(s j) (in-indexed (by-view log-q student-views))]
                #:unless (= i j))
      (soft-cross-entropy t s)))
  (/ (apply + terms) (length terms)))]

The loss alone does not tell progress from collapse, so the trainer logs three
numbers that do. When one prototype wins everywhere, the entropy of the
teacher's mean distribution falls to zero. When the distributions go flat, the
mean of their entropies rises to the logarithm of the number of prototypes. When
every image gets the same features, their standard deviation over the batch
falls to zero.

@chunk[<r19-collapse>
(define (entropy p)
  (soft-cross-entropy p (log (+ p 1e-12))))

(define (batch-mean t)
  (mean-dim t '(0) #t #f))

(define (batch-std t)
  (/ (linalg-vector-norm (- t (batch-mean t)) 2.0 '(0) #f #f)
     (~> (rows t) sub1 sqrt)))

(define (collapse-signs features targets center teacher-temp)
  (define p (teacher-distribution targets center teacher-temp))
  (hasheq 'train/teacher-entropy (entropy p)
          'train/mean-entropy (entropy (batch-mean p))
          'train/feature-std (~> features unit batch-std mean)))]

@section[#:tag "ex-dino-schedules"]{The schedules}

Four numbers move during the run. The learning rate rises linearly and then
follows a cosine down; the weight decay and the teacher's momentum follow a
cosine up, so the teacher changes less and less; and the teacher's temperature
rises over the first epochs, since a low one is needed early but a higher one
trains better. The first three are functions of the step and the last of the
epoch.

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
  (match-define
    (hash-table ('batch batch) ('lr lr) ('warmup-epochs warmup-epochs)
                ('temp-epochs temp-epochs))
    config)
  (define steps (* epochs epoch-steps))
  (define warmup (* warmup-epochs epoch-steps))
  (define peak (/ (* lr batch) 256))
  (hasheq 'lr (cosine peak 1e-6 steps #:warmup warmup)
          'weight-decay (cosine weight-decay 0.4 steps)
          'momentum (cosine 0.996 1.0 steps)
          'teacher-temp (ramp 0.04 0.07 temp-epochs)))]

@section[#:tag "ex-dino-trainer"]{The trainer}

The teacher is a @racket[layer-copy] of the student that tracks no gradients,
and the centre is a @racket[Buffer], so a checkpoint holds both. The trainer
brings its own schedules, since it cannot work without them; the weight decay's
is for group 0 alone, the weights that @racket[weight-decay-param-groups] lets
decay. Applied to images, the trainer answers the teacher's backbone features,
which are what DINO is trained for.

The prototypes do not train in the first epoch, when they would chase a teacher
that knows nothing yet. After each optimizer step @racket[follow!] moves the
teacher toward the student and the centre toward the teacher's last outputs. A
checkpoint saved inside an epoch is written before the trainer's
@racket[on-train-batch-end], so @racket[on-save-checkpoint] calls it too, and
the first call after the step does the work.

The training step does not read the labels. They travel beside the views, and
the step answers the teacher's features beside the loss, for a callback to score
one against the other.

@chunk[<r19-trainer>
(define freeze-epochs 1)
(define center-momentum 0.9)

(define (trainable! m on?)
  (for ([p (in-list (parameters m))])
    (requires-grad! p on?)))

(define (prototypes net)
  (~> net (child-ref "head") (child-ref "last-layer")))

(define-trainer (Dino config #:epochs epochs #:epoch-steps epoch-steps
                      #:views [make-views #f])
  (define curves (dino-curves config epochs epoch-steps))
  (define (curve name) (hash-ref curves name))
  (match-define (hash-table ('prototypes count)) config)
  (define-field* [student (dino-net config)]
                 [teacher (layer-copy student)]
                 [center (Buffer (zeros 1 count))]
                 [momentum ((curve 'momentum) 0)]
                 [teacher-temp ((curve 'teacher-temp) 0)]
                 [views (or make-views dino-views)]
                 [follow! void])
  (trainable! teacher #f)
  (define-hparams momentum teacher-temp)
  (define-forward (x)
    ((child-ref teacher "backbone") x))
  (define-optimizers
    (trainable! (prototypes student) #t)
    (adamw (weight-decay-param-groups student #:weight-decay weight-decay)))
  (define-callbacks
    (list (param-group-scheduler 'lr (curve 'lr))
          (param-group-scheduler 'weight-decay (curve 'weight-decay)
                                 #:groups '(0))
          (hparam-scheduler 'momentum (curve 'momentum))
          (hparam-scheduler 'teacher-temp (curve 'teacher-temp)
                            #:interval 'epoch)))
  (define-hook (on-after-batch-transfer images labels)
    (define-values (globals locals) (views images))
    (values globals locals labels))
  (define-hook (on-train-batch-start . _batch)
    (trainable! (prototypes student) (>= (run-epoch run) freeze-epochs)))
  (define-training-step (globals locals _labels)
    (define features
      (with-no-grad ((child-ref teacher "backbone") globals)))
    (define targets
      (with-no-grad (to-dtype ((child-ref teacher "head") features) 'float32)))
    (define predictions
      (~> (list (student globals) (student locals)) cat (to-dtype 'float32)))
    (define loss (dino-loss predictions targets center teacher-temp))
    (define next-center
      (+ (* center-momentum center)
         (* (- 1 center-momentum) (batch-mean targets))))
    (log! 'train/loss loss #:on-epoch? #t)
    (for ([(key sign) (in-hash (collapse-signs features targets next-center
                                               teacher-temp))])
      (log! key sign #:on-step? #f #:on-epoch? #t))
    (define step (run-global-step run))
    (set! follow!
          (lambda (now)
            (when (> now step)
              (define weight (tensor (- 1.0 momentum)))
              (with-no-grad
                (copy! center next-center)
                (for ([t (in-list (parameters teacher))]
                      [s (in-list (parameters student))])
                  (lerp! t s weight)))
              (set! follow! void))))
    (values loss features))
  (define-hook (on-train-batch-end _loss _features . _batch)
    (follow! (run-global-step run)))
  (define-hook (on-save-checkpoint _tree)
    (follow! (run-global-step run))))]

@section[#:tag "ex-dino-fit"]{The fit}

@racket[fit-dino] trains on a dataset of images and labels and answers the run
and the trainer. Given a checkpoint as @racket[#:ckpt-path], it goes on from
there. @racket[run-example] gives it the small network and the committed
256-image fixture.

@chunk[<r19-fit>
(define clip-val 3.0)

(define (fit-dino train-set config #:epochs epochs #:seed [seed 0]
                  #:device [device (accelerator-if-available)]
                  #:precision [precision 'bf16-mixed]
                  #:log-every-n-steps [log-every 50] #:logger [logger #f]
                  #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (match-define (hash-table ('batch batch)) config)
  (with-default-device device
    (manual-seed! seed)
    (define loader
      (dataloader train-set #:batch-size batch #:shuffle? #t #:drop-last? #t
                  #:generator (make-generator seed)))
    (define dino
      (Dino config #:epochs epochs #:epoch-steps (dataloader-length loader)))
    (define run
      (fit dino loader #:max-epochs epochs #:gradient-clip-val clip-val
           #:precision precision #:log-every-n-steps log-every #:logger logger
           #:callbacks callbacks #:ckpt-path ckpt-path))
    (values run dino)))

(define (run-example #:device [device (accelerator-if-available)]
                     #:precision [precision '32-true] #:logger [logger #f]
                     #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (define-values (images labels) (load-cifar10-fixture))
  (fit-dino (tensor-dataset images labels) small-config #:epochs 3
            #:device device #:precision precision #:logger logger
            #:callbacks callbacks #:ckpt-path ckpt-path))]

@section[#:tag "ex-dino-callbacks"]{Watching a long run}

The full run takes hours. @racket[dino-callbacks] lists what to watch on the
way. None of it changes a bit of what is trained.

The labels serve only here, to score features. An
@racket[ssl-online-evaluator] trains a linear classifier beside the run, on the
features the training step has just computed. It is the cheapest sign of life:
if the network collapses, it drops to one in ten, chance. It scores the cropped
and jittered global views, so its accuracy is not comparable to one on plain
images.

@chunk[<r19-online>
(define (features-and-labels features _globals _locals labels)
  (values features (~> (length global-views) (make-list labels) cat)))]

Every 20 epochs the @racket[probe-evaluator] takes the teacher's features of the
plain training images, fits a linear probe and a nearest-neighbour vote on
45,000 of them, and scores both on the other 5,000, the twin's split. Before the
first step it scores the untrained network and the raw pixels, as floors. It
never reads the test images.

@chunk[<r19-probe>
(define (plain-features dino images)
  (~> images unit-range (normalize cifar-mean cifar-std) dino))]

The @racket[hparam-monitor] logs the four schedules as the optimizer and the
trainer hold them. The @racket[update-monitor] logs the norms of the weights and
gradients of each block: one whose gradient falls to nothing has stopped
learning, and a leap in one shows where an instability starts. In the first
epoch the prototypes are frozen, so they have a weight norm and no gradient
norm. The update ratio is lr·‖grad‖/‖weight‖, the size of an SGD step, so under
AdamW it shows a trend and not the real step. The @racket[throughput-monitor]
counts images, not views; its rate includes the probes and saves between epochs,
unlike the twin's @tt{images_per_s}, and its totals restart at zero when a run
is resumed.

The @racket[model-checkpoint] saves at every epoch's end. There is no
@racket[spike-guard], because it reads the loss back to the host at every step,
and dropping a step would leave the twin's recipe.

@chunk[<r19-callbacks>
(define (dino-callbacks train-set config dirpath
                        #:probe-every-n-epochs [probe-every 20]
                        #:select-per-class
                        [select-per-class
                         (quotient (dataset-length train-set) 100)])
  (match-define (hash-table ('width width)) config)
  (define (image-count _globals _locals labels) (rows labels))
  (list (ssl-online-evaluator width #:classes 10
                              #:features features-and-labels)
        (probe-evaluator train-set #:forward plain-features #:pool #f
                         #:every-n-epochs probe-every
                         #:select-per-class select-per-class)
        (hparam-monitor #:logging-interval 'step #:log-weight-decay? #t)
        (update-monitor)
        (throughput-monitor #:batch-size-fn image-count)
        (model-checkpoint #:dirpath (checkpoint-directory dirpath)
                          #:save-last #t)))]

A run keeps its metrics and its checkpoints in one directory, by default one per
seed. Given @racket['last] or a checkpoint of that directory, it goes on there
and appends to the metrics. Any other start, even from another run's checkpoint,
refuses a directory that holds a run's files, before it writes anything.

@chunk[<r19-directory>
(define (seed-directory seed)
  (format "runs/dino-racket/seed-~a" seed))

(define (checkpoint-directory dirpath)
  (build-path dirpath "checkpoints"))

(define (run-files dirpath)
  (parameterize ([current-directory dirpath])
    (glob '("checkpoints/*.ckpt" "hparams.rktd" "metrics.jsonl"))))

(define (resumes? dirpath ckpt-path)
  (define (elements path)
    (~> path path->complete-path simplify-path explode-path))
  (match ckpt-path
    [(? path-string?) (~> (checkpoint-directory dirpath) elements
                          (list-prefix? (elements ckpt-path)))]
    [_ (eq? ckpt-path 'last)]))

(define (dino-logger dirpath ckpt-path)
  (match (if (resumes? dirpath ckpt-path) '() (run-files dirpath))
    ['() (jsonl-logger dirpath #:exists 'append)]
    [(cons file _)
     (raise-user-error
      'train-dino
      (string-append "~a already exists; resume its run with #:ckpt-path 'last"
                     " (CKPT=last), or give another directory")
      file)]))]

@racket[train-dino] is the full run: a nine-block ViT on the 50,000 training
images, held on the device, in mixed precision. The @racket[timer] ends the fit
at the first epoch's end past @racket[#:duration], ahead of the probe, which
scores the network a stopped run ends with. The same call with
@racket[#:ckpt-path 'last] and a longer duration, or none, goes on from there.
On the CPU the resumed run matches an uninterrupted one bit for bit. After a
crash inside an epoch, a step may appear twice in @tt{metrics.jsonl}; the later
row counts.

@chunk[<r19-train>
(define (train-dino #:epochs [epochs 200] #:seed [seed 0]
                    #:dirpath [dirpath (seed-directory seed)]
                    #:duration [duration #f] #:ckpt-path [ckpt-path #f]
                    #:callbacks [callbacks '()]
                    #:device [device (accelerator-if-available)]
                    #:config [config dino-config] #:dataset [dataset #f])
  (define time-limit (timer #:duration duration #:interval 'epoch))
  (define logger (dino-logger dirpath ckpt-path))
  (define train-set (or dataset (cifar10-dataset 'train #:device device)))
  (define watching (dino-callbacks train-set config dirpath))
  (fit-dino train-set config #:epochs epochs #:seed seed #:device device
            #:logger logger #:ckpt-path ckpt-path
            #:callbacks (cons time-limit (append watching callbacks))))]

@chunk[<*>
  <r19-require>
  <r19-generated>
  <r19-provide>
  <r19-config>
  <r19-network>
  <r19-views>
  <r19-loss>
  <r19-collapse>
  <r19-schedules>
  <r19-trainer>
  <r19-fit>
  <r19-online>
  <r19-probe>
  <r19-callbacks>
  <r19-directory>
  <r19-train>]
