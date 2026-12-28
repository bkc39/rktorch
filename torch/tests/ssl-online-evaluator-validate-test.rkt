#lang racket/base

(module+ test
  (require rackunit
           (only-in threading ~>)
           (only-in "../foreign.rkt" cpu-device native-memory-use)
           (only-in "../foreign/raw/collector.rkt" collect-and-wait!)
           (only-in "../main.rkt" current-generator generator-state make-generator rng-state)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" saving-callback)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/online-world.rkt"
                    classes featured head-of loader logged seed! val-pairs z-dim)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords callback-state collecting-logger collecting-steps)
           (only-in "private/within.rkt" bounded-test))

  (define epochs 3)

  (define (evaluator #:seed [seed 0] #:name [name 'online])
    (ssl-online-evaluator z-dim #:classes classes #:lr 0.05 #:seed seed #:name name
                          #:val-features val-pairs))

  (define (held-out) (loader 8 #:shuffle? #f))

  (define (fitted callbacks #:logger [logger #f])
    (seed! 0)
    (fit (featured) (loader 16) #:val (held-out) #:max-epochs epochs #:logger logger
         #:callbacks callbacks))

  (define (scores tr callbacks #:ckpt-path [path #f])
    (define r (validate tr (held-out) #:logger #f #:callbacks callbacks #:ckpt-path path))
    (list (run-metric r 'online/val-loss) (run-metric r 'online/val-acc)))

  (define (epoch-scores logger)
    (define rows (collecting-steps logger))
    (map list (logged rows 'online/val-loss) (logged rows 'online/val-acc)))

  (define (own-state cb r)
    (list (layer-bytes (head-of cb)) (comparable (callback-state cb r))))

  (define (call-with-fit proc)
    (with-temporary-directory (dir #:template "ssl-online-validated-~a")
      (define (file epoch) (build-path dir (format "epoch-~a.ckpt" epoch)))
      (define cb (evaluator))
      (define logger (collecting-logger))
      (define r
        (fitted (list cb (saving-callback (lambda (r) (file (run-epoch r))))) #:logger logger))
      (proc r cb file (epoch-scores logger))))

  (bounded-test "V1: a fresh callback scores each file's head as the fit logged it"
    (call-with-fit
     (lambda (_r _cb file expected)
       (check-equal? (for/list ([epoch (in-range epochs)])
                       (scores (featured) (list (evaluator #:seed 9)) #:ckpt-path (file epoch)))
                     expected))))

  (bounded-test "V2: the fit's own callback scores an earlier file's head and keeps its own"
    (call-with-fit
     (lambda (r cb file expected)
       (define before (own-state cb r))
       (check-equal? (scores (featured) (list cb) #:ckpt-path (file 0)) (car expected))
       (check-equal? (own-state cb r) before)
       (check-equal? (scores (run-trainer r) (list cb)) (list-ref expected (sub1 epochs))))))

  (define (raising hook)
    (apply-keywords lambda-callback (list (cons hook (lambda _ (error "planned"))))))

  (for ([raise-in (in-list '(#:on-validation-end #:teardown))])
    (bounded-test (format "V3: after a validate that raised in ~a, the callback scores its own head"
                          raise-in)
      (call-with-fit
       (lambda (r cb file expected)
         (check-exn #rx"planned"
                    (lambda ()
                      (scores (featured) (list (raising raise-in) cb) #:ckpt-path (file 0))))
         (check-equal? (scores (run-trainer r) (list cb)) (list-ref expected (sub1 epochs)))))))

  (bounded-test "V4: validates inside a fit score the file's head and leave the fit's alone"
    (call-with-fit
     (lambda (_r _cb file expected)
       (define other (featured))
       (define seen '())
       (define (outcome #:own? own?)
         (define cb (evaluator #:seed 9))
         (define scored (if own? cb (evaluator #:seed 9)))
         (define (validate-file! . before)
           (scores other (append before (list scored)) #:ckpt-path (file 0)))
         (define nested
           (lambda-callback
            #:on-train-epoch-end
            (lambda (_r)
              (set! seen (cons (validate-file!) seen))
              (check-exn #rx"planned" (lambda () (validate-file! (raising '#:teardown)))))))
         (define logger (collecting-logger))
         (define r (fitted (list cb nested) #:logger logger))
         (list (epoch-scores logger) (layer-bytes (run-trainer r)) (own-state cb r)))
       (check-equal? (outcome #:own? #t) (outcome #:own? #f))
       (check-equal? seen (for/list ([_ (in-range (* 2 epochs))]) (car expected))))))

  (define (streams)
    (list (host-bytes (rng-state))
          (host-bytes (generator-state (current-generator)))
          (pseudo-random-generator->vector (current-pseudo-random-generator))))

  (bounded-test "V5: scoring a file's head draws from no random stream"
    (call-with-fit
     (lambda (_r cb file _expected)
       (define (streams-after callbacks)
         (define tr (featured))
         (seed! 4)
         (parameterize ([current-generator (make-generator 6)])
           (void (validate tr (held-out) #:logger #f #:callbacks callbacks #:ckpt-path (file 0)))
           (streams)))
       (check-equal? (streams-after (list cb)) (streams-after '())))))

  (bounded-test "V6: a file without this callback's state leaves it scoring its own head"
    (call-with-fit
     (lambda (_r _cb file _expected)
       (define tr (featured))
       (define other (evaluator #:seed 9 #:name 'other))
       (define (other-loss #:ckpt-path [path #f])
         (~> tr
             (validate (held-out) #:logger #f #:callbacks (list other) #:ckpt-path path)
             (run-metric 'other/val-loss)))
       (define scored (other-loss #:ckpt-path (file 0)))
       (check-equal? scored (other-loss)))))

  (bounded-test "V7: without #:val-features a file of another width validates"
    (call-with-fit
     (lambda (_r _cb file _expected)
       (define unscored (ssl-online-evaluator z-dim #:classes (add1 classes)))
       (check-equal? (scores (featured) (list unscored) #:ckpt-path (file 0)) '(#f #f)))))

  (define (live-bytes)
    (check-true (collect-and-wait!) "collection drained")
    (cond
      [(assoc (cpu-device) (native-memory-use)) => cdr]
      [else 0]))

  (bounded-test "V8: a finished validate's run holds no copy of the file's head"
    (call-with-fit
     (lambda (_r cb file _expected)
       (define tr (featured))
       (define (run-of path)
         (validate tr (held-out) #:logger #f #:callbacks (list cb) #:ckpt-path path))
       (define (bytes-held-by path)
         (define before (live-bytes))
         (define r (run-of path))
         (begin0 (- (live-bytes) before) (run-metric r 'online/val-loss)))
       (~> (file 0) run-of void)
       (check-equal? (bytes-held-by (file 0)) (bytes-held-by #f))))))
