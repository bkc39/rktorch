#lang racket/base

(module+ main
  (require (only-in racket/format ~r)
           (only-in torch accelerator-if-available)
           (only-in torch/scribblings/examples/19-dino train-dino)
           (only-in torch/train lambda-callback run-epoch run-metric)
           (only-in "private/env.rkt" env-number))
  (define device (accelerator-if-available))
  (printf "device: ~a\n" device)
  (define clock (current-inexact-milliseconds))
  (define (print-epoch! r)
    (define now (current-inexact-milliseconds))
    (printf "epoch ~a: loss ~a, ~as\n" (add1 (run-epoch r))
            (~r (run-metric r 'train/loss) #:precision '(= 4))
            (~r (/ (- now clock) 1000.0) #:precision '(= 1)))
    (set! clock now))
  (define-values (_run _dino)
    (train-dino #:epochs (env-number "EPOCHS" 200) #:seed (env-number "SEED" 0) #:device device
                #:callbacks (list (lambda-callback #:on-train-epoch-end print-epoch!)))))

(module+ test
  (require (only-in racket/list last rest)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/system system*)
           rackunit
           torch
           (only-in torch/data/loader dataloader dataloader-length tensor-dataset)
           (only-in torch/nn child-ref named-buffers parameters state-dict)
           (only-in torch/private/util with-temporary-directory)
           torch/scribblings/examples/19-dino
           (only-in torch/tests/private/python-env
                    call-with-python-env python python-torch-available?)
           (only-in torch/tests/private/resume-harness check-resume world)
           (only-in torch/train lambda-callback run-global-step)
           (only-in torch/vision/cifar10 load-cifar10-fixture)
           (only-in "private/dino-twin.rkt"
                    committed-twin dino-trace network-parameters read-twin))

  (define-runtime-path twin-script "../../torch/tests/python/dino_twin.py")

  (define committed (committed-twin))
  (define-values (ours dino) (dino-trace committed))

  (define (gap a b)
    (if (tensor? a)
        (~> (- a b) abs max item)
        (abs (- a b))))

  (define (widest-gap xs ys)
    (check-equal? (length xs) (length ys) "length")
    (for/fold ([widest 0.0]) ([x (in-list xs)] [y (in-list ys)])
      (max widest (gap x y))))

  (define (check-gap label xs ys tolerance)
    (define widest (widest-gap xs ys))
    (printf "[19-dino] ~a: gap ~a, tolerance ~a\n" label widest tolerance)
    (check-true (<= widest tolerance) (format "~a: ~a over ~a" label widest tolerance)))

  (define (rows t)
    (for/list ([row (in-tensor t)]) row))

  ;; On x86_64, about ten times the widest gap over six CPU-capability and
  ;; thread-count settings, and eighty times for the student, where AdamW turns
  ;; rounding in a near-zero gradient into a step. Elsewhere, about three times
  ;; what gradient noise of 1e-6 does to the twin itself.
  (define tolerances
    (case (system-type 'arch)
      [(x86_64)
       (hasheq 'loss 3e-5 'grad-norm 5e-5 'students 1e-5 'teachers 3e-6 'centers 2e-6)]
      [else
       (hasheq 'loss 1e-4 'grad-norm 2e-4 'students 2e-3 'teachers 1e-5 'centers 3e-6)]))

  (define (tolerance key)
    (hash-ref tolerances key))

  (define (check-trace label ours twin)
    (define (check key xs ys)
      (check-gap (format "~a ~a" label key) xs ys (tolerance key)))
    (define twin-norms (hash-ref twin 'grad-norm))
    (check 'loss (hash-ref ours 'loss) (hash-ref twin 'loss))
    (check 'grad-norm (map / (hash-ref ours 'grad-norm) twin-norms) (map (lambda (_) 1.0) twin-norms))
    (check 'students (hash-ref ours 'students) (rows (hash-ref twin 'students)))
    (for ([key (in-list '(teachers centers))])
      (check key (rest (hash-ref ours key)) (rows (hash-ref twin key)))))

  (test-case "the recipe is the twin's: its sizes, its clip, its trained parameters"
    (check-equal? dino-config (hash-ref committed 'recipe))
    (check-equal? clip-val (hash-ref committed 'recipe-clip))
    (check-equal? (for/sum ([p (in-list (parameters (dino-net dino-config)))]) (numel p))
                  (hash-ref committed 'recipe-parameters)))

  (test-case "the networks' parameters are the twin's, name for name and shape for shape"
    (for ([network (in-list '("student" "teacher"))])
      (check-equal? (for/list ([entry (in-list (network-parameters dino network))])
                      (list (car entry) (shape (cdr entry))))
                    (hash-ref committed 'parameters)
                    network)))

  (test-case "losses, gradient norms, both networks and the centre track the twin step for step"
    (check-trace "committed trace," ours committed))

  (test-case "the trace moves far past its tolerances"
    (define students (rows (hash-ref committed 'students)))
    (define start (car students))
    (define (moved key from)
      (~> (hash-ref committed key) rows last (gap from)))
    (check-true (> (moved 'students start) (* 5 (tolerance 'students))))
    (check-true (> (moved 'teachers start) (* 5 (tolerance 'teachers))))
    (check-true (> (moved 'centers (zeros-like (car (hash-ref ours 'centers))))
                   (* 5 (tolerance 'centers)))))

  (define schedule-tolerance 1e-15)

  (define (flat xs)
    (if (andmap list? xs) (apply append xs) xs))

  (test-case "every step's learning rates, weight decays, momentum and temperature are the twin's"
    (for ([key (in-list '(lr weight-decay momentum teacher-temp))])
      (check-gap (format "schedule ~a" key) (flat (hash-ref ours key)) (flat (hash-ref committed key))
                 schedule-tolerance)))

  (define (check-full-schedules label twin)
    (match-define (hash-table ('epochs epochs) ('epoch-steps epoch-steps) ('steps steps))
      (hash-ref twin 'schedules))
    (define curves (dino-curves dino-config epochs epoch-steps))
    (for ([key (in-list '(lr weight-decay momentum teacher-temp))])
      (define curve (hash-ref curves key))
      (define at (if (eq? key 'teacher-temp) (lambda (t) (quotient t epoch-steps)) values))
      (check-gap (format "~a ~a at ~a steps" label key (length steps))
                 (for/list ([t (in-list steps)]) (curve (at t)))
                 (hash-ref (hash-ref twin 'schedules) key)
                 schedule-tolerance)))

  (test-case "the 200-epoch schedules are the twin's"
    (check-full-schedules "200-epoch" committed))

  (test-case "the last layer has no gradient in the first epoch and one afterwards"
    (define names (map car (network-parameters dino "student")))
    (define last-layer "head.last-layer.v")
    (check-not-false (member last-layer names))
    (define frozen-steps (hash-ref committed 'epoch-steps))
    (for ([with-gradient (in-list (hash-ref ours 'student-gradients))]
          [twin-has? (in-list (hash-ref committed 'last-layer-gradient?))]
          [step (in-naturals)])
      (check-equal? (and (member last-layer with-gradient) #t) twin-has? (format "step ~a" step))
      (check-equal? with-gradient
                    (if (< step frozen-steps) (remove* (list last-layer) names) names)
                    (format "step ~a" step))))

  (test-case "the teacher never has a gradient"
    (check-true (andmap null? (hash-ref ours 'teacher-gradients)))
    (check-false (ormap values (hash-ref committed 'teacher-gradient?)))
    (check-false (for/or ([entry (in-list (network-parameters dino "teacher"))])
                   (requires-grad? (cdr entry)))))

  (define-values (images labels) (load-cifar10-fixture))

  ;; The augmentation parity test's 1e-5 on pixels in 0 to 1, over the smallest std.
  (define view-tolerance (/ 1e-5 0.2))

  (test-case "the views are the twin's, from the same seed"
    (define-values (big small)
      (parameterize ([current-generator (make-generator 0)])
        (dino-views (narrow images 0 0 4))))
    (define (sampled views)
      (define side (~> (shape views) last (quotient 8)))
      (define at (tensor (for/list ([i (in-range side)]) (* 8 i))))
      (~> views (index-select 2 at) (index-select 3 at)))
    (check-equal? (shape big) '(8 3 32 32))
    (check-equal? (shape small) '(24 3 16 16))
    (for ([key (in-list '(global-views local-views))] [views (in-list (list big small))])
      (check-gap key (list (sampled views)) (list (hash-ref committed key)) view-tolerance)))

  (define ((dino-world epochs) _dir)
    (define config (hash-set small-config 'batch 16))
    (define generator (make-generator 0))
    (define loader
      (dataloader (tensor-dataset (narrow images 0 0 64) (narrow labels 0 0 64))
                  #:batch-size 16 #:shuffle? #t #:drop-last? #t #:generator generator))
    (world (Dino config #:epochs epochs #:epoch-steps (dataloader-length loader))
           loader #f '() (list generator) (box '())))

  (define resume-fit-args `((#:gradient-clip-val . ,clip-val) (#:log-every-n-steps . 1)))

  (test-case "a checkpoint holds the teacher and the centre"
    (check-equal? (map car (named-buffers dino)) '("center"))
    (define saved (map car (state-dict dino)))
    (check-not-false (member "center" saved))
    (for ([entry (in-list (network-parameters dino "teacher"))])
      (check-not-false (member (string-append "teacher." (car entry)) saved))))

  (test-case "a fit resumed at an epoch's end equals the straight one, bit for bit"
    (check-resume (dino-world 3) #:split '(1 2) #:total 3 #:fit-args resume-fit-args))

  (test-case "a fit resumed inside the frozen epoch and after it equals the straight one"
    (check-resume (dino-world 3) #:split-step '(2 6) #:total 3 #:fit-args resume-fit-args))

  (define (example-losses device precision)
    (define losses '())
    (define (record! _r loss . _)
      (check-equal? (dtype loss) 'float32)
      (set! losses (cons (item loss) losses)))
    (define-values (run trained)
      (run-example #:device device #:precision precision
                   #:callbacks (list (lambda-callback #:on-train-batch-end record!))))
    (check-equal? (run-global-step run) 12)
    (check-equal? (length losses) 12)
    (check-true (andmap rational? losses) (format "~a" losses))
    (values (reverse losses) trained))

  (test-case "run-example trains the small network and answers the teacher's features"
    (define-values (_losses trained) (example-losses (cpu-device) '32-true))
    (define x (randn 2 3 32 32))
    (check-equal? (shape (trained x)) '(2 8))
    (check-equal? (tensor->list (trained x))
                  (tensor->list ((child-ref (child-ref trained "teacher") "backbone") x))))

  (test-case "under bf16 the loss and the centre stay in float32"
    (define-values (losses trained) (example-losses (cpu-device) 'bf16-mixed))
    (define-values (reference _) (example-losses (cpu-device) '32-true))
    (check-= (car losses) (car reference) 0.05)
    (check-equal? (dtype (cdar (named-buffers trained))) 'float32))

  (define accelerator (accelerator-if-available))
  (unless (eq? (device-type accelerator) 'cpu)
    (test-case "run-example trains on the accelerator"
      (define-values (_losses trained) (example-losses accelerator '32-true))
      (check-equal? (device (cdar (named-buffers trained))) accelerator)))

  (define (regenerated dir)
    (define log (open-output-string))
    (define ok?
      (parameterize ([current-output-port log] [current-error-port log])
        (call-with-python-env
         (lambda ()
           (system* python twin-script (path->string dir) "--schedule-stride" "1")))))
    (check-true ok? (get-output-string log))
    (read-twin dir))

  (cond
    [(python-torch-available?)
     (with-temporary-directory (dir #:template "dino-twin-~a")
       (define live (regenerated dir))
       (test-case "the live twin, step for step"
         (check-trace "live twin," ours live))
       (test-case "the live twin's 200-epoch schedules, at every step"
         (check-full-schedules "live 200-epoch" live))
       (test-case "the committed trace is the live twin's"
         (for ([key (in-list '(recipe recipe-clip recipe-parameters config epochs epoch-steps corners
                               parameters last-layer-gradient? teacher-gradient?))])
           (check-equal? (hash-ref committed key) (hash-ref live key) (symbol->string key)))
         (for ([key (in-list '(students teachers centers))])
           (check-gap (format "committed against live, ~a" key)
                      (rows (hash-ref committed key)) (rows (hash-ref live key)) (tolerance key)))))]
    [else (displayln "[19-dino] live twin skipped: python3 `torch` not available")]))
