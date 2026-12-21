#lang racket/base

(require (only-in json read-json)
         (only-in racket/list append-map)
         (only-in racket/match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         torch
         (only-in torch/data/loader dataloader tensor-dataset)
         (only-in torch/nn
                  buffers child-ref clip-grad-norm! named-parameters
                  optimizer-param-groups param-group-count param-group-params
                  param-group-ref)
         (only-in torch/scribblings/examples/19-dino Dino clip-val)
         (only-in torch/tests/private/safetensors-reader read-safetensors)
         (only-in torch/train fit hparam lambda-callback run-metric run-trainer)
         (only-in torch/vision/cifar10 load-cifar10-fixture))

(provide committed-twin
         dino-trace
         epoch-metrics
         network-parameters
         read-twin)

(define-runtime-path committed-dir "..")

(define epoch-metrics
  '(train/loss train/teacher-entropy train/mean-entropy train/feature-std))

(define (read-twin dir)
  (define facts
    (call-with-input-file* (build-path dir "19-dino-twin.json") read-json))
  (define tensors
    (read-safetensors (build-path dir "19-dino-twin.safetensors")))
  (for/fold ([twin facts]) ([(name t) (in-hash tensors)])
    (hash-set twin (string->symbol name) t)))

(define (committed-twin)
  (read-twin committed-dir))

(define (network-parameters dino network)
  (define by-name
    (~> dino (child-ref network) named-parameters make-immutable-hash))
  (define names (sort (hash-keys by-name) string<?))
  (values names (map (lambda (name) (hash-ref by-name name)) names)))

(define (snapshot ts)
  (~> ts (map (lambda (t) (reshape (detach t) -1)) _) cat))

(define (load-network! dino network flat)
  (define-values (_names ps) (network-parameters dino network))
  (with-no-grad
    (for/fold ([at 0] #:result (void)) ([p (in-list ps)])
      (copy! p (apply reshape (narrow flat 0 at (numel p)) (shape p)))
      (+ at (numel p)))))

(define (normalised views)
  (define (channels vs)
    (reshape (tensor vs) 1 3 1 1))
  (~> (cat views) (to-dtype 'float32) (/ 255.0)
      (- (channels '(0.4914 0.4822 0.4465)))
      (/ (channels '(0.2470 0.2435 0.2616)))))

(define ((fixed-views corners) images)
  (define crops
    (for/list ([corner (in-list corners)])
      (match-define (list top left) corner)
      (~> images (narrow 2 top 16) (narrow 3 left 16))))
  (values (normalised (list images (flip images '(-1)))) (normalised crops)))

(define (fixture-records count)
  (define-values (images labels) (load-cifar10-fixture))
  (tensor-dataset (~> images (narrow 0 0 count)
                      (+ 1) (* 127.5) (+ 0.5) (to-dtype 'uint8))
                  (narrow labels 0 0 count)))

(define (gradient-names dino network)
  (define-values (names ps) (network-parameters dino network))
  (for/list ([name (in-list names)] [p (in-list ps)] #:when (has-grad? p))
    name))

(define (trace-recorder)
  (define events (make-hasheq))
  (define (note! key v)
    (hash-update! events key (lambda (vs) (cons v vs)) '()))
  (define (note-state! r)
    (define dino (run-trainer r))
    (define-values (_students students) (network-parameters dino "student"))
    (define-values (_teachers teachers) (network-parameters dino "teacher"))
    (note! 'students (snapshot students))
    (note! 'teachers (snapshot teachers))
    (note! 'centers (snapshot (buffers dino))))
  (define (before-step! r opt)
    (define dino (run-trainer r))
    (for ([key (in-list '(momentum teacher-temp))])
      (note! key (hparam dino key)))
    (for ([key (in-list '(lr weight-decay))])
      (note! key (for/list ([g (in-range (param-group-count opt))])
                   (param-group-ref opt g key))))
    (note! 'student-gradients (gradient-names dino "student"))
    (note! 'teacher-gradients (gradient-names dino "teacher"))
    (note! 'grad-norm (~> (optimizer-param-groups opt)
                          (append-map param-group-params _)
                          (clip-grad-norm! +inf.0)
                          item)))
  (define (note-metrics! r)
    (for ([key (in-list epoch-metrics)])
      (note! key (run-metric r key))))
  (values (lambda-callback
           #:on-train-batch-start (lambda (r . _) (note-state! r))
           #:on-before-optimizer-step before-step!
           #:on-train-batch-end (lambda (_r loss . _) (note! 'loss (item loss)))
           #:on-train-epoch-end note-metrics!
           #:on-train-end note-state!)
          (lambda ()
            (for/hasheq ([(key vs) (in-hash events)])
              (values key (reverse vs))))))

(define (dino-trace twin)
  (match-define
    (hash-table ('config config) ('epochs epochs) ('epoch-steps epoch-steps)
                ('corners corners) ('students students))
    twin)
  (match-define (hash-table ('batch batch)) config)
  (define start (select students 0 0))
  (define dino
    (Dino config #:epochs epochs #:epoch-steps epoch-steps
          #:views (fixed-views corners)))
  (load-network! dino "student" start)
  (load-network! dino "teacher" start)
  (define-values (recorder trace) (trace-recorder))
  (define records (fixture-records (* batch epoch-steps)))
  (fit dino (dataloader records #:batch-size batch)
       #:max-epochs epochs #:gradient-clip-val clip-val #:logger #f
       #:callbacks (list recorder))
  (values (trace) dino))
