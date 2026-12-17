#lang racket/base

(require (only-in json read-json)
         (only-in racket/list append-map)
         (only-in racket/match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-prefix?)
         torch
         (only-in torch/data/loader dataloader tensor-dataset)
         (only-in torch/nn
                  buffers clip-grad-norm! named-parameters optimizer-param-groups
                  param-group-count param-group-params param-group-ref)
         (only-in torch/scribblings/examples/19-dino Dino clip-val)
         (only-in torch/tests/private/safetensors-reader read-safetensors)
         (only-in torch/train fit hparam lambda-callback run-trainer)
         (only-in torch/vision/cifar10 load-cifar10-fixture))

(provide committed-twin
         dino-trace
         network-parameters
         read-twin)

(define-runtime-path committed-dir "..")

(define (read-twin dir)
  (define facts
    (call-with-input-file* (build-path dir "19-dino-twin.json") read-json))
  (define tensors (read-safetensors (build-path dir "19-dino-twin.safetensors")))
  (for/fold ([twin facts]) ([(name t) (in-hash tensors)])
    (hash-set twin (string->symbol name) t)))

(define (committed-twin)
  (read-twin committed-dir))

(define (network-parameters dino network)
  (define prefix (string-append network "."))
  (~> (for/list ([entry (in-list (named-parameters dino))]
                 #:when (string-prefix? (car entry) prefix))
        (match-define (cons name p) entry)
        (cons (substring name (string-length prefix)) p))
      (sort string<? #:key car)))

(define (snapshot ts)
  (~> ts (map (lambda (t) (reshape (detach t) -1)) _) cat (+ 0)))

(define (load-network! dino network values)
  (with-no-grad
    (for/fold ([at 0] #:result (void)) ([entry (in-list (network-parameters dino network))])
      (match-define (cons _ p) entry)
      (copy! p (apply reshape (narrow values 0 at (numel p)) (shape p)))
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
  (tensor-dataset (~> images (narrow 0 0 count) (+ 1) (* 127.5) (+ 0.5) (to-dtype 'uint8))
                  (narrow labels 0 0 count)))

(define (gradient-names dino network)
  (for*/list ([entry (in-list (network-parameters dino network))]
              #:when (has-grad? (cdr entry)))
    (car entry)))

(define (trace-recorder)
  (define events (make-hasheq))
  (define (note! key v)
    (hash-update! events key (lambda (vs) (cons v vs)) '()))
  (define (note-state! r)
    (define dino (run-trainer r))
    (for ([key (in-list '(students teachers))] [network (in-list '("student" "teacher"))])
      (note! key (~> (network-parameters dino network) (map cdr _) snapshot)))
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
    (note! 'grad-norm (~> (optimizer-param-groups opt) (append-map param-group-params _)
                          (clip-grad-norm! +inf.0) item)))
  (values (lambda-callback #:on-train-batch-start (lambda (r . _) (note-state! r))
                           #:on-before-optimizer-step before-step!
                           #:on-train-batch-end (lambda (_r loss . _) (note! 'loss (item loss)))
                           #:on-train-end note-state!)
          (lambda ()
            (for/hasheq ([(key vs) (in-hash events)])
              (values key (reverse vs))))))

(define (dino-trace twin)
  (match-define (hash-table ('config config) ('epochs epochs) ('epoch-steps epoch-steps)
                            ('corners corners) ('students students))
    twin)
  (define batch (hash-ref config 'batch))
  (define dino
    (Dino config #:epochs epochs #:epoch-steps epoch-steps #:views (fixed-views corners)))
  (for ([network (in-list '("student" "teacher"))])
    (load-network! dino network (select students 0 0)))
  (define-values (recorder trace) (trace-recorder))
  (fit dino (dataloader (fixture-records (* batch epoch-steps)) #:batch-size batch)
       #:max-epochs epochs #:gradient-clip-val clip-val #:logger #f
       #:callbacks (list recorder))
  (values (trace) dino))
