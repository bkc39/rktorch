#lang racket/base

(module+ main
  (require (only-in racket/format ~r)
           (only-in torch accelerator-if-available)
           (only-in torch/scribblings/examples/19-dino train-dino)
           (only-in torch/train lambda-callback run-epoch run-metric)
           (only-in "private/env.rkt" env-number))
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
  (define-values (_run _dino)
    (train-dino
     #:epochs (env-number "EPOCHS" 200) #:seed (env-number "SEED" 0)
     #:callbacks (list (lambda-callback #:on-train-epoch-end print-epoch!)))))

(module+ test
  (require (only-in racket/list
                    check-duplicates first last range rest split-at)
           (only-in racket/match match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/sequence sequence->list)
           (only-in racket/string string-prefix?)
           (only-in racket/system system*)
           rackunit
           torch
           (only-in torch/data/loader
                    dataloader dataloader-length define-dataset tensor-dataset)
           (only-in torch/nn
                    buffers child-ref optimizer-param-groups param-group-params
                    parameters)
           (only-in torch/private/util with-temporary-directory)
           torch/scribblings/examples/19-dino
           (only-in torch/tests/private/python-env
                    call-with-python-env python python-torch-available?)
           (only-in torch/tests/private/resume-harness check-resume world)
           (only-in torch/train
                    fit lambda-callback load-from-checkpoint model-checkpoint
                    model-checkpoint-best-model-path run-global-step
                    run-optimizers)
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
