#lang racket/base

(module+ main
  (require (only-in racket/format ~r)
           (only-in racket/match match)
           (only-in torch accelerator-if-available)
           (only-in torch/scribblings/examples/19-dino
                    seed-directory train-dino)
           (only-in torch/train lambda-callback run-epoch run-metric)
           (only-in "private/env.rkt" env-duration env-number))
  (printf "device: ~a\n" (accelerator-if-available))
  (define start (current-inexact-milliseconds))
  (define (print-epoch! r)
    (define (metric key)
      (~r (run-metric r key) #:precision '(= 4)))
    (printf "epoch ~a, ~as: loss ~a\n" (add1 (run-epoch r))
            (~r (/ (- (current-inexact-milliseconds) start) 1000.0)
                #:precision '(= 1))
            (metric 'train/loss))
    (printf "  teacher entropy ~a, mean entropy ~a, feature std ~a\n"
            (metric 'train/teacher-entropy)
            (metric 'train/mean-entropy)
            (metric 'train/feature-std)))
  (define seed (env-number "SEED" 0))
  (define ckpt-path
    (match (getenv "CKPT")
      ["last" 'last]
      [path path]))
  (define-values (_run _dino)
    (train-dino
     #:epochs (env-number "EPOCHS" 200) #:seed seed
     #:dirpath (or (getenv "OUT") (seed-directory seed))
     #:duration (env-duration "DURATION") #:ckpt-path ckpt-path
     #:callbacks (list (lambda-callback #:on-train-epoch-end print-epoch!)))))

(module+ test
  (require (only-in json read-json)
           (only-in racket/file
                    delete-directory/files display-to-file file->bytes
                    make-parent-directory*)
           (only-in racket/flonum flsingle)
           (only-in racket/list
                    append-map check-duplicates first last range
                    remove-duplicates rest split-at)
           (only-in racket/match match match-define)
           (only-in racket/path find-relative-path)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/sequence sequence->list)
           (only-in racket/string string-prefix?)
           (only-in racket/system system*)
           rackunit
           torch
           (only-in torch/data/loader
                    dataloader dataloader-length define-dataset tensor-dataset)
           (only-in torch/nn
                    buffers child-ref cross-entropy optimizer-param-groups
                    optimizer-state-dict param-group-params parameters
                    state-dict)
           (only-in torch/private/util with-temporary-directory)
           torch/scribblings/examples/19-dino
           (only-in torch/tests/private/child run-child)
           (only-in torch/tests/private/comparable comparable host-bytes)
           (only-in torch/tests/private/python-env
                    call-with-python-env python python-torch-available?)
           (only-in torch/tests/private/resume-harness check-resume world)
           (only-in torch/tests/private/trainer-kit
                    collecting-hparams collecting-logger collecting-metrics
                    collecting-steps failing-at)
           (only-in torch/train
                    fit jsonl-logger knn-accuracy lambda-callback linear-probe
                    load-from-checkpoint model-checkpoint
                    model-checkpoint-best-model-path probe-accuracy
                    probe-dataset probe-split run-batch-index run-epoch
                    run-global-step run-metric run-optimizers
                    ssl-online-evaluator? timer trainer-hparams)
           (only-in torch/vision/cifar10 load-cifar10-fixture)
           (only-in "private/dino-twin.rkt"
                    committed-twin dino-trace epoch-metrics network-parameters
                    read-twin))

  (define-runtime-path twin-script "../../torch/tests/python/dino_twin.py")

  (define committed (committed-twin))
  (define-values (ours dino) (dino-trace committed))
  (define-values (student-names _students) (network-parameters dino "student"))

  (define (widest t)
    (~> t abs max item))

  (define (gap a b)
    (define difference (- a b))
    (if (tensor? difference) (widest difference) (abs difference)))

  (define (relative-gap a b)
    (/ (gap a b) b))

  (define (widest-gap xs ys #:gap [gap-of gap])
    (check-equal? (length xs) (length ys) "length")
    (apply max 0.0 (map gap-of xs ys)))

  (define (check-gap label xs ys tolerance #:gap [gap-of gap])
    (define found (widest-gap xs ys #:gap gap-of))
    (printf "[19-dino] ~a: gap ~a, tolerance ~a\n" label found tolerance)
    (check-true (<= found tolerance)
                (format "~a: ~a over ~a" label found tolerance)))

  (define (rows t)
    (sequence->list (in-tensor t)))

  (define tolerances
    (case (system-type 'arch)
      [(x86_64)
       (hasheq 'loss 3e-5 'grad-norm 5e-5 'epoch-metrics 3e-5
               'students 1e-5 'teachers 3e-6 'centers 2e-6)]
      [else
       (hasheq 'loss 1e-4 'grad-norm 2e-4 'epoch-metrics 1e-4
               'students 2e-3 'teachers 1e-5 'centers 3e-6)]))

  (define (tolerance key)
    (hash-ref tolerances key))

  (define (check-trace label ours twin)
    (define (check key xs ys #:gap [gap-of gap] #:tolerance [named key])
      (check-gap (format "~a ~a" label key) xs ys (tolerance named)
                 #:gap gap-of))
    (check 'loss (hash-ref ours 'loss) (hash-ref twin 'loss))
    (check 'grad-norm (hash-ref ours 'grad-norm) (hash-ref twin 'grad-norm)
           #:gap relative-gap)
    (for ([key (in-list epoch-metrics)])
      (check key (hash-ref ours key) (hash-ref twin key)
             #:tolerance 'epoch-metrics))
    (check 'students (hash-ref ours 'students) (rows (hash-ref twin 'students)))
    (for ([key (in-list '(teachers centers))])
      (check key (rest (hash-ref ours key)) (rows (hash-ref twin key)))))

  (test-case "the recipe is the twin's: its sizes, clip and trained parameters"
    (check-equal? dino-config (hash-ref committed 'recipe))
    (check-equal? clip-val (hash-ref committed 'recipe-clip))
    (check-equal? (apply + (map numel (parameters (dino-net dino-config))))
                  (hash-ref committed 'recipe-parameters)))

  (test-case "the networks start equal, with the recipe's initialisation"
    (define fresh (Dino dino-config #:epochs 1 #:epoch-steps 1))
    (define-values (names students) (network-parameters fresh "student"))
    (define-values (_names teachers) (network-parameters fresh "teacher"))
    (check-equal? (widest-gap students teachers) 0.0)
    (for ([name (in-list names)] [p (in-list students)]
          #:when (string-prefix? name "head.mlp"))
      (match (shape p)
        [(list _) (check-equal? (widest p) 0.0 name)]
        [_ (check-= (~> (* p p) mean item sqrt) 0.02 5e-4 name)]))
    (define last-layer
      (~> fresh (child-ref "student") (child-ref "head")
          (child-ref "last-layer") parameters first))
    (check-= (widest last-layer) 1/16 1e-5))

  (test-case "the networks' parameters are the twin's, by name and by shape"
    (for ([network (in-list '("student" "teacher"))])
      (define-values (names ps) (network-parameters dino network))
      (check-equal? (map list names (map shape ps))
                    (hash-ref committed 'parameters)
                    network)))

  (test-case "the trace is the twin's, step for step"
    (check-trace "committed trace," ours committed))

  (test-case "the trace moves far past its tolerances"
    (define start (~> (hash-ref committed 'students) rows first))
    (define origin (~> (hash-ref ours 'centers) first zeros-like))
    (for ([key (in-list '(students teachers centers))]
          [from (in-list (list start start origin))])
      (define moved (~> (hash-ref committed key) rows last (gap from)))
      (check-true (> moved (* 5 (tolerance key))) (symbol->string key))))

  (define schedules '(lr weight-decay momentum teacher-temp))
  (define schedule-tolerance 1e-15)

  (test-case "the schedules are the twin's at every step"
    (for ([key (in-list schedules)])
      (check-gap (format "schedule ~a" key)
                 (flatten (hash-ref ours key))
                 (flatten (hash-ref committed key))
                 schedule-tolerance)))

  (define (check-full-schedules label twin)
    (define full (hash-ref twin 'schedules))
    (match-define
      (hash-table ('epochs epochs) ('epoch-steps epoch-steps) ('steps steps))
      full)
    (define curves (dino-curves dino-config epochs epoch-steps))
    (define epochs-at (map (lambda (t) (quotient t epoch-steps)) steps))
    (for ([key (in-list schedules)])
      (check-gap (format "~a ~a at ~a steps" label key (length steps))
                 (map (hash-ref curves key)
                      (if (eq? key 'teacher-temp) epochs-at steps))
                 (hash-ref full key)
                 schedule-tolerance)))

  (test-case "the 200-epoch schedules are the twin's"
    (check-full-schedules "200-epoch" committed))

  (test-case "the last layer has a gradient from the second epoch on"
    (define last-layer "head.last-layer.v")
    (check-not-false (member last-layer student-names))
    (define but-last-layer (remove last-layer student-names))
    (define learns (hash-ref committed 'last-layer-gradient?))
    (check-equal? learns '(#f #f #t #t #t #t))
    (check-equal? (hash-ref ours 'student-gradients)
                  (for/list ([learns? (in-list learns)])
                    (if learns? student-names but-last-layer))))

  (test-case "the teacher never has a gradient"
    (define-values (_names teachers) (network-parameters dino "teacher"))
    (check-true (andmap null? (hash-ref ours 'teacher-gradients)))
    (check-false (ormap values (hash-ref committed 'teacher-gradient?)))
    (check-false (ormap requires-grad? teachers)))

  (define-values (images labels) (load-cifar10-fixture))

  (define view-tolerance (/ 1e-5 0.2))

  (test-case "the views are the twin's, from the same seed"
    (define-values (big small)
      (parameterize ([current-generator (make-generator 0)])
        (dino-views (narrow images 0 0 4))))
    (define (sampled views)
      (define at (tensor (range 0 (last (shape views)) 8)))
      (~> views (index-select 2 at) (index-select 3 at)))
    (check-equal? (shape big) '(8 3 32 32))
    (check-equal? (shape small) '(24 3 16 16))
    (for ([key (in-list '(global-views local-views))]
          [views (in-list (list big small))])
      (check-gap key (list (sampled views)) (list (hash-ref committed key))
                 view-tolerance)))

  (define small-batches (hash-set small-config 'batch 16))

  (define (first-images count)
    (tensor-dataset (narrow images 0 0 count) (narrow labels 0 0 count)))

  (define (dino-world _dir)
    (define generator (make-generator 0))
    (define loader
      (dataloader (first-images 64) #:batch-size 16 #:shuffle? #t
                  #:drop-last? #t #:generator generator))
    (define drawn (box '()))
    (define (recorded-views images)
      (define corners (~> images (select 3 0) (select 2 0) tensor->list))
      (set-box! drawn (cons corners (unbox drawn)))
      (dino-views images))
    (world (Dino small-batches #:epochs 3
                 #:epoch-steps (dataloader-length loader)
                 #:views recorded-views)
           loader #f '() (list generator) drawn))

  (define resume-fit-args
    `((#:gradient-clip-val . ,clip-val) (#:log-every-n-steps . 1)))

  (test-case "a fit resumed at an epoch's end equals the straight one"
    (check-resume dino-world #:split '(1 2) #:total 3
                  #:fit-args resume-fit-args))

  (test-case "a fit resumed inside an epoch equals the straight one"
    (check-resume dino-world #:split-step '(2 6) #:total 3
                  #:fit-args resume-fit-args))

  (define (fit-on-cpu train-set #:epochs epochs #:callbacks [callbacks '()])
    (fit-dino train-set small-batches #:epochs epochs #:device (cpu-device)
              #:precision '32-true #:callbacks callbacks))

  (test-case "a checkpoint alone rebuilds the trainer"
    (with-temporary-directory (dir #:template "dino-checkpoint-~a")
      (define saver (model-checkpoint #:dirpath dir))
      (define-values (_run trained)
        (fit-on-cpu (first-images 32) #:epochs 1 #:callbacks (list saver)))
      (define loaded
        (load-from-checkpoint Dino (model-checkpoint-best-model-path saver)))
      (define-values (_names teachers) (network-parameters trained "teacher"))
      (define-values (_loaded-names loaded-teachers)
        (network-parameters loaded "teacher"))
      (check-equal? (widest-gap loaded-teachers teachers) 0.0)
      (check-equal? (widest-gap (buffers loaded) (buffers trained)) 0.0)))

  (test-case "a trainer that stopped in the frozen epoch can be fitted again"
    (define-values (_run trained) (fit-on-cpu (first-images 32) #:epochs 1))
    (define again
      (fit trained (dataloader (first-images 32) #:batch-size 16)
           #:max-epochs 1 #:logger #f))
    (check-equal? (for*/sum ([opt (in-list (run-optimizers again))]
                             [group (in-list (optimizer-param-groups opt))])
                    (length (param-group-params group)))
                  (length student-names)))

  (define-dataset recorded (drawn)
    #:length 40
    #:ref (i)
    (set-box! drawn (cons i (unbox drawn)))
    (values (select images 0 i) (select labels 0 i)))

  (test-case "fit-dino reshuffles every epoch and drops the partial batch"
    (define drawn (box '()))
    (define-values (run _trained) (fit-on-cpu (recorded drawn) #:epochs 2))
    (check-equal? (run-global-step run) 4)
    (define-values (first-epoch second-epoch)
      (~> (unbox drawn) reverse (split-at 32)))
    (check-equal? (length second-epoch) 32)
    (check-false (check-duplicates first-epoch))
    (check-not-equal? first-epoch (range 32))
    (check-not-equal? first-epoch second-epoch))

  (define (recorded-losses train)
    (define losses '())
    (define (record! _r loss . _)
      (check-equal? (dtype loss) 'float32)
      (set! losses (cons (item loss) losses)))
    (define-values (run trained)
      (train (list (lambda-callback #:on-train-batch-end record!))))
    (check-equal? (run-global-step run) 12)
    (check-equal? (length losses) 12)
    (check-true (andmap rational? losses) (format "~a" losses))
    (values (reverse losses) trained))

  (define (example-losses device precision)
    (recorded-losses (lambda (callbacks)
                       (run-example #:device device #:precision precision
                                    #:callbacks callbacks))))

  (define-values (reference-losses reference)
    (example-losses (cpu-device) '32-true))

  (test-case "run-example's trainer answers the teacher's features"
    (define x (randn 2 3 32 32))
    (define backbone
      (~> reference (child-ref "teacher") (child-ref "backbone")))
    (check-equal? (shape (reference x)) '(2 8))
    (check-equal? (tensor->list (reference x)) (tensor->list (backbone x))))

  (test-case "fit-dino trains in bf16 and keeps the centre in float32"
    (define-values (losses trained) (example-losses (cpu-device) 'bf16-mixed))
    (check-not-equal? losses reference-losses)
    (check-= (first losses) (first reference-losses) 0.05)
    (check-equal? (map dtype (buffers trained)) '(float32))
    (define-values (default-losses _trained)
      (recorded-losses (lambda (callbacks)
                         (fit-dino (tensor-dataset images labels) small-config
                                   #:epochs 3 #:device (cpu-device)
                                   #:callbacks callbacks))))
    (check-equal? default-losses losses))

  (define (rows-with logger key)
    (filter (lambda (row) (hash-has-key? row key)) (collecting-metrics logger)))

  (define (values-of logger key)
    (map (lambda (row) (hash-ref row key)) (rows-with logger key)))

  (define (epochs-with logger key)
    (~> (rows-with logger key) (map (lambda (row) (hash-ref row 'epoch)) _)
        remove-duplicates))

  (test-case "run-example logs its rows, and refuses a missing checkpoint"
    (define logger (collecting-logger))
    (run-example #:device (cpu-device) #:logger logger)
    (check-equal? (values-of logger 'epoch) '(0 1 2))
    (check-exn #rx"no-such[.]ckpt"
               (lambda ()
                 (run-example #:device (cpu-device)
                              #:ckpt-path "no-such.ckpt"))))

  (define watch-set (first-images 64))
  (define watch-steps 4)
  (define held-out 2)

  (define (watchers dir #:duration [duration #f])
    (append (dino-callbacks watch-set small-batches dir
                            #:probe-every-n-epochs 2
                            #:select-per-class held-out)
            (list (timer #:duration duration #:interval 'epoch))))

  (define (watched-fit callbacks #:precision [precision '32-true]
                       #:ckpt-path [ckpt-path #f]
                       #:logger [logger (collecting-logger)])
    (define-values (run trained)
      (fit-dino watch-set small-batches #:epochs 3 #:device (cpu-device)
                #:precision precision #:log-every-n-steps 1 #:logger logger
                #:callbacks callbacks #:ckpt-path ckpt-path))
    (define end
      (hasheq 'state (comparable (state-dict trained))
              'optimizer (~> (run-optimizers run) first
                             (optimizer-state-dict trained) comparable)
              'hparams (trainer-hparams trained)
              'rng (host-bytes (rng-state))))
    (values end logger trained))

  (define (row-keys logger)
    (~> (collecting-metrics logger) (append-map hash-keys _) remove-duplicates
        (sort symbol<?)))

  (define (steps-of logger keep?)
    (for*/list ([step (in-list (collecting-steps logger))]
                [kept (in-value (for/hasheq ([(key v) (in-hash (cdr step))]
                                             #:when (keep? key))
                                  (values key v)))]
                #:unless (hash-empty? (hash-remove kept 'epoch)))
      (cons (car step) kept)))

  (define blocks
    '("student.backbone" "student.backbone.blocks.0" "student.backbone.blocks.1"
      "student.backbone.norm" "student.backbone.patch-embed.proj"
      "student.head.last-layer"
      "student.head.mlp.0" "student.head.mlp.2" "student.head.mlp.4"))

  (define (prefixed prefixes names)
    (for*/list ([prefix (in-list prefixes)] [name (in-list names)])
      (string->symbol (format "~a~a" prefix name))))

  (define accuracies '(knn-train-acc knn-val-acc train-acc val-acc))

  (define watched-keys
    (append '(online/train-acc online/train-loss)
            (prefixed '("probe/" "probe/random-init/" "probe/pixels/")
                      accuracies)
            (prefixed '("probe/val-acc-over-" "probe/knn-val-acc-over-")
                      '(random-init pixels))
            (prefixed '("lr-AdamW/")
                      '(pg1 pg1-weight_decay pg2 pg2-weight_decay))
            (prefixed '("param-norm/" "grad-norm/" "update-ratio/") blocks)
            '(probe/weight-decay hparam/momentum hparam/teacher-temp train/time
              train/batches train/samples train/live_bytes train/gc_ms)))

  (define (watched-from-scratch precision)
    (with-temporary-directory (dir #:template "dino-watched-~a")
      (watched-fit (watchers dir) #:precision precision)))

  (define (check-only-watched watched log precision)
    (define-values (bare bare-log _bare-trainer)
      (watched-fit '() #:precision precision))
    (define bare-keys (row-keys bare-log))
    (for ([(part v) (in-hash bare)])
      (check-equal? (hash-ref watched part) v (symbol->string part)))
    (check-equal? (steps-of log (lambda (key) (memq key bare-keys)))
                  (collecting-steps bare-log))
    (check-equal? (remq* bare-keys (row-keys log))
                  (sort watched-keys symbol<?)))

  (define-values (watched-end watched-log watched)
    (watched-from-scratch '32-true))

  (test-case "the callbacks change nothing that is trained"
    (check-only-watched watched-end watched-log '32-true))

  (test-case "the callbacks change nothing that is trained, in bf16"
    (define-values (end log _trained) (watched-from-scratch 'bf16-mixed))
    (check-only-watched end log 'bf16-mixed))

  (test-case "the logged schedules are the ones the step uses"
    (define curves (dino-curves small-batches 3 watch-steps))
    (define (check-logged key curve ts)
      (check-equal? (values-of watched-log key)
                    (map (lambda (t) (~> t curve real->double-flonum flsingle))
                         ts)
                    (symbol->string key)))
    (define steps (range (* 3 watch-steps)))
    (check-logged 'lr-AdamW/pg1 (hash-ref curves 'lr) steps)
    (check-logged 'lr-AdamW/pg1-weight_decay (hash-ref curves 'weight-decay)
                  steps)
    (check-logged 'hparam/momentum (hash-ref curves 'momentum) steps)
    (check-logged 'hparam/teacher-temp (hash-ref curves 'teacher-temp)
                  (map (lambda (t) (quotient t watch-steps)) steps)))

  (test-case "the frozen prototypes have a weight norm and no gradient norm"
    (check-equal? (epochs-with watched-log 'param-norm/student.head.last-layer)
                  '(0 1 2))
    (check-equal? (epochs-with watched-log 'grad-norm/student.head.last-layer)
                  '(1 2)))

  (test-case "the throughput counts images, not views"
    (check-equal? (values-of watched-log 'train/samples)
                  (map (lambda (t) (* 16.0 (add1 t)))
                       (range (* 3 watch-steps)))))

  (define (normalised images)
    (define (channels vs) (reshape (tensor vs) 1 3 1 1))
    (~> images (+ 1.0) (/ 2.0) (- (channels '(0.4914 0.4822 0.4465)))
        (/ (channels '(0.2470 0.2435 0.2616)))))

  (define (backbone-features trainer network images)
    (define backbone (~> trainer (child-ref network) (child-ref "backbone")))
    (backbone (normalised images)))

  (test-case "the probes' features are the teacher's, not the student's"
    (define x (narrow images 0 0 64))
    (define-values (found teacher student)
      (with-no-grad
        (values (plain-features watched x)
                (backbone-features watched "teacher" x)
                (backbone-features watched "student" x))))
    (check-true (> (gap teacher student) 0.01))
    (check-true (<= (gap found teacher) 1e-5)))

  (test-case "the probes score the teacher on plain, normalised images"
    (define (plain images)
      (backbone-features watched "teacher" images))
    (define-values (fit-half select-half)
      (~> (probe-dataset watched watch-set #:forward plain #:pool #f)
          (probe-split #:select-per-class held-out)))
    (define probe (linear-probe fit-half select-half))
    (check-equal? (epochs-with watched-log 'probe/val-acc) '(1 2))
    (for ([key (in-list '(probe/train-acc probe/val-acc probe/knn-train-acc
                          probe/knn-val-acc))]
          [expected (in-list (list (probe-accuracy probe fit-half)
                                   (probe-accuracy probe select-half)
                                   (knn-accuracy fit-half)
                                   (knn-accuracy fit-half select-half)))])
      (check-= (last (values-of watched-log key)) expected 1e-6
               (symbol->string key))))

  (test-case "the online probe scores each view against its image's label"
    (define label-of
      (for/hash ([image (in-tensor (narrow images 0 0 64))]
                 [label (in-list (tensor->list labels))])
        (values (host-bytes image) label)))
    (define drawn (box #f))
    (define (recorded-views batch)
      (set-box! drawn batch)
      (dino-views batch))
    (define dino
      (Dino small-batches #:epochs 1 #:epoch-steps watch-steps
            #:views recorded-views))
    (define (labels-of batch)
      (for/list ([image (in-tensor batch)])
        (hash-ref label-of (host-bytes image))))
    (with-temporary-directory (dir #:template "dino-online-~a")
      (define (online-probe)
        (findf ssl-online-evaluator? (watchers dir)))
      (define untrained (child-ref (online-probe) "head"))
      (define (check-first-scores! r features)
        (define ys (labels-of (unbox drawn)))
        (define targets (tensor (append ys ys) #:dtype 'int64))
        (define logits (untrained features))
        (define right (~> (argmax logits 1) (eq targets) (to-dtype 'float32)))
        (check-= (run-metric r 'online/train-loss)
                 (item (cross-entropy logits targets)) 1e-6)
        (check-= (run-metric r 'online/train-acc) (item (mean right)) 1e-6))
      (define (check-step! r _loss features globals . _)
        (define backbone (~> dino (child-ref "teacher") (child-ref "backbone")))
        (check-equal? (host-bytes features) (host-bytes (backbone globals)))
        (when (zero? (run-batch-index r))
          (check-first-scores! r features)))
      (define run
        (fit dino (dataloader watch-set #:batch-size 16 #:shuffle? #t)
             #:max-epochs 1 #:logger #f
             #:callbacks
             (list (online-probe)
                   (lambda-callback #:on-train-batch-end check-step!))))
      (check-equal? (run-global-step run) watch-steps)))

  (define per-process-keys
    '(train/time train/batches train/samples train/live_bytes train/gc_ms))

  (define (trained-key? key)
    (not (memq key per-process-keys)))

  (test-case "a run the timer stopped resumes, bit for bit"
    (with-temporary-directory (root #:template "dino-resumed-~a")
      (define dir (build-path root "stopped"))
      (define (steady logger)
        (steps-of logger trained-key?))
      (define-values (_stopped stopped-log _half)
        (watched-fit (watchers dir #:duration 1e-9)))
      (check-equal? (epochs-with stopped-log 'train/loss-step) '(0))
      (define-values (resumed resumed-log _resumed-trainer)
        (watched-fit (watchers dir) #:ckpt-path 'last))
      (define-values (straight straight-log _straight-trainer)
        (~> (build-path root "straight") watchers watched-fit))
      (check-equal? resumed straight)
      (for ([run-dir (in-list '("stopped" "straight"))])
        (check-equal? (~> (build-path root run-dir "checkpoints") directory-list
                          (map path->string _))
                      '("epoch=2-step=12.ckpt" "last.ckpt")
                      run-dir))
      (check-equal? (append (steady stopped-log) (steady resumed-log))
                    (steady straight-log))
      (check-equal? (collecting-hparams stopped-log)
                    (collecting-hparams straight-log))))

  (define (json-rows dir)
    (call-with-input-file* (build-path dir "metrics.jsonl")
      (lambda (in) (sequence->list (in-port read-json in)))))

  (define (last-by-step-and-key rows)
    (for*/hash ([row (in-list rows)]
                [(key v) (in-hash row)]
                #:when (trained-key? key))
      (values (cons (hash-ref row 'step) key) v)))

  (test-case "after a crash inside an epoch, a step's last row is the run's"
    (with-temporary-directory (root #:template "dino-crashed-~a")
      (define crashed (build-path root "crashed"))
      (define straight (build-path root "straight"))
      (define (logged dir callbacks #:exists [exists 'error]
                      #:ckpt-path [ckpt-path #f])
        (watched-fit callbacks #:ckpt-path ckpt-path
                     #:logger (jsonl-logger dir #:exists exists)))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (logged crashed (cons (failing-at 1 2) (watchers crashed)))))
      (logged crashed (watchers crashed) #:exists 'append #:ckpt-path 'last)
      (logged straight (watchers straight))
      (define (steps-logged dir)
        (for/list ([row (in-list (json-rows dir))]
                   #:when (hash-has-key? row 'train/loss-step))
          (hash-ref row 'step)))
      (check-equal? (steps-logged straight) (range 12))
      (check-equal? (steps-logged crashed) (append (range 6) (range 4 12)))
      (check-equal? (last-by-step-and-key (json-rows crashed))
                    (last-by-step-and-key (json-rows straight)))))

  (define (contents dir)
    (for/hash ([file (in-directory dir)] #:when (file-exists? file))
      (values (path->string (find-relative-path dir file)) (file->bytes file))))

  (define (epochs-logged dir)
    (for/list ([row (in-list (json-rows dir))]
               #:when (hash-has-key? row 'train/loss-epoch))
      (hash-ref row 'epoch)))

  (define (probed-steps rows)
    (for/list ([row (in-list rows)] #:when (hash-has-key? row 'probe/val-acc))
      (hash-ref row 'step)))

  (define fixture (tensor-dataset images labels))

  (define (train-on-fixture dir #:dataset [dataset fixture] #:seed [seed 0]
                            #:duration [duration #f] #:ckpt-path [ckpt-path #f]
                            #:callbacks [callbacks '()])
    (train-dino #:dataset dataset #:config small-config #:device (cpu-device)
                #:epochs 2 #:seed seed #:dirpath dir #:duration duration
                #:ckpt-path ckpt-path #:callbacks callbacks))

  (define (check-refused dir file #:ckpt-path [ckpt-path #f])
    (define before (contents dir))
    (check-exn (regexp (format "~a already exists;.*'last.*CKPT=last"
                               (regexp-quote (path->string file))))
               (lambda () (train-on-fixture dir #:ckpt-path ckpt-path)))
    (check-equal? (contents dir) before))

  (define run-files '("checkpoints/last.ckpt" "hparams.rktd" "metrics.jsonl"))

  (test-case "train-dino stops, refuses to start over its files, and resumes"
    (with-temporary-directory (root #:template "dino-train-~a")
      (define dir (build-path root "seed-0"))
      (define checkpoints (build-path dir "checkpoints"))
      (define-values (stopped _half) (train-on-fixture dir #:duration 1e-9))
      (check-equal? (run-global-step stopped) 4)
      (check-equal? (epochs-logged dir) '(0))
      (check-equal? (sort (hash-keys (contents dir)) string<?)
                    (cons "checkpoints/epoch=0-step=4.ckpt" run-files))
      (check-refused dir (build-path checkpoints "epoch=0-step=4.ckpt"))
      (delete-file (build-path checkpoints "epoch=0-step=4.ckpt"))
      (check-refused dir (build-path checkpoints "last.ckpt"))
      (define first-rows (json-rows dir))
      (check-equal? (probed-steps first-rows) '(3))
      (define-values (resumed _trained)
        (train-on-fixture dir #:ckpt-path 'last))
      (check-equal? (run-global-step resumed) 8)
      (check-equal? (epochs-logged dir) '(0 1))
      (check-equal? (probed-steps (json-rows dir)) '(3 7))
      (check-equal? (take (json-rows dir) (length first-rows)) first-rows)
      (delete-directory/files checkpoints)
      (check-refused dir (build-path dir "hparams.rktd"))))

  (test-case "train-dino goes on from another run's checkpoint only afresh"
    (with-temporary-directory (root #:template "dino-forked-~a")
      (define source (build-path root "seed-0"))
      (define fork (build-path root "seed-1"))
      (define saved (build-path source "checkpoints" "last.ckpt"))
      (train-on-fixture source #:duration 1e-9)
      (define before (contents source))
      (define-values (forked _trained)
        (train-on-fixture fork #:seed 1 #:ckpt-path saved))
      (check-equal? (run-global-step forked) 8)
      (check-equal? (epochs-logged fork) '(1))
      (check-equal? (contents source) before)
      (define used (build-path fork "checkpoints" "epoch=1-step=8.ckpt"))
      (parameterize ([current-directory root])
        (for ([ckpt-path
               (in-list (list saved
                              (path->string saved)
                              "seed-0/checkpoints/last.ckpt"
                              (build-path fork "checkpoints" 'up 'up "seed-0"
                                          "checkpoints" "last.ckpt")))])
          (check-refused fork used #:ckpt-path ckpt-path))
        (train-on-fixture "seed-0"
                          #:ckpt-path "seed-1/../seed-0/checkpoints/last.ckpt")
        (check-equal? (epochs-logged source) '(0 1)))))

  (test-case "a run killed before its first checkpoint starts over with 'last"
    (with-temporary-directory (root #:template "dino-killed-~a")
      (define dir (build-path root "seed-0"))
      (check-exn #rx"planned failure"
                 (lambda ()
                   (train-on-fixture dir #:callbacks (list (failing-at 0 0)))))
      (check-equal? (hash-keys (contents dir)) '("hparams.rktd"))
      (check-refused dir (build-path dir "hparams.rktd"))
      (define-values (run _trained) (train-on-fixture dir #:ckpt-path 'last))
      (check-equal? (run-global-step run) 8)
      (check-equal? (epochs-logged dir) '(0 1))))

  (test-case "train-dino trains from its seed, under the callbacks it is given"
    (with-temporary-directory (root #:template "dino-seeds-~a")
      (define (trained-from seed)
        (define epochs (box '()))
        (define (note! r) (set-box! epochs (cons (run-epoch r) (unbox epochs))))
        (define-values (_run trained)
          (train-on-fixture
           (build-path root (number->string seed)) #:seed seed
           #:callbacks (list (lambda-callback #:on-train-epoch-end note!))))
        (check-equal? (unbox epochs) '(1 0))
        (comparable (state-dict trained)))
      (define ends (map trained-from '(0 1)))
      (check-not-equal? (first ends) (last ends))))

  (test-case "train-dino's probe holds out 500 images a class of CIFAR-10's"
    (define count 50000)
    (define one-class
      (tensor-dataset (zeros count 3 4 4) (ones count #:dtype 'int64)))
    (with-temporary-directory (dir #:template "dino-held-out-~a")
      (check-exn #rx"select-per-class: 500$"
                 (lambda () (train-on-fixture dir #:dataset one-class)))))

  (test-case "train-dino checks its duration before it writes anything"
    (with-temporary-directory (root #:template "dino-duration-~a")
      (define dir (build-path root "seed-0"))
      (check-exn #rx"timer-duration/c"
                 (lambda () (train-on-fixture dir #:duration "12h")))
      (check-false (directory-exists? dir))))

  (define-runtime-path runner "19-dino.rkt")

  (define (refusal root environment)
    (define-values (status _answer stderr)
      (run-child
       `(begin
          (current-directory ,(path->string root))
          (dynamic-require '(submod (file ,(path->string runner)) main) #f))
       #:environment environment #:within 300))
    (check-equal? status 1 stderr)
    stderr)

  (define (check-runner-refuses rx dir file #:environment [environment '()])
    (with-temporary-directory (root #:template "dino-runner-~a")
      (define kept (build-path root dir file))
      (make-parent-directory* kept)
      (display-to-file "kept" kept)
      (check-regexp-match rx (refusal root environment))
      (check-equal? (contents root) (hash (path->string (build-path dir file))
                                          #"kept"))))

  (test-case "the runner refuses a bad DURATION before it writes anything"
    (check-runner-refuses #rx"DURATION is not .*12h" "seed-1" "metrics.jsonl"
                          #:environment '(("OUT" . #"seed-1")
                                          ("DURATION" . #"12h"))))

  (test-case "the runner refuses a directory that holds a run's checkpoint"
    (check-runner-refuses #rx"seed-1/checkpoints/epoch=0-step=4[.]ckpt already"
                          "seed-1" "checkpoints/epoch=0-step=4.ckpt"
                          #:environment '(("OUT" . #"seed-1"))))

  (test-case "the runner's own directory is the seed's, and not the twin's"
    (check-runner-refuses #rx"dino-racket/seed-1/metrics[.]jsonl already exists"
                          "runs/dino-racket/seed-1" "metrics.jsonl"
                          #:environment '(("SEED" . #"1"))))

  (define accelerator (accelerator-if-available))
  (unless (eq? (device-type accelerator) 'cpu)
    (test-case "run-example trains on the accelerator"
      (define-values (_losses trained) (example-losses accelerator '32-true))
      (check-equal? (map device (buffers trained)) (list accelerator))))

  (define (regenerated dir)
    (define log (open-output-string))
    (define ok?
      (parameterize ([current-output-port log] [current-error-port log])
        (call-with-python-env
         (lambda ()
           (system* python twin-script (path->string dir)
                    "--schedule-stride" "1")))))
    (check-true ok? (get-output-string log))
    (read-twin dir))

  (define exact-facts
    '(recipe recipe-clip recipe-parameters config epochs epoch-steps corners
      parameters last-layer-gradient? teacher-gradient?))

  (cond
    [(python-torch-available?)
     (with-temporary-directory (dir #:template "dino-twin-~a")
       (define live (regenerated dir))
       (test-case "the live twin, step for step"
         (check-trace "live twin," ours live))
       (test-case "the live twin's 200-epoch schedules, at every step"
         (check-full-schedules "live 200-epoch" live))
       (test-case "the committed trace is the live twin's"
         (for ([key (in-list exact-facts)])
           (check-equal? (hash-ref committed key) (hash-ref live key)
                         (symbol->string key)))
         (for ([key (in-list '(students teachers centers))])
           (check-gap (format "committed against live, ~a" key)
                      (rows (hash-ref committed key)) (rows (hash-ref live key))
                      (tolerance key)))))]
    [else (displayln "[19-dino] live twin skipped: python3 has no torch")]))
