#lang racket/base

(module+ test
  (require rackunit
           (only-in "../main.rkt" + item ones tensor->bytes tensor->list)
           (only-in "private/op-calls.rkt" host-read-crossings-of)
           (only-in "private/wedge.rkt" exit-status-of))

  (define (with-one-reaper thunk)
    (define env (environment-variables-copy (current-environment-variables)))
    (environment-variables-set! env #"RKTORCH_REAPERS" #"1")
    (parameterize ([current-environment-variables env])
      (thunk)))

  (define (holding-the-reaper . body)
    `(begin
       (require (only-in torch finalizer-failures make-generator zeros)
                (only-in torch/foreign/raw/cas cas-claim!)
                (only-in torch/foreign/raw/fault with-crossing-hook)
                (only-in torch/foreign/raw/pressure-settings native-collect-at-troughs)
                (only-in torch/foreign/raw/race-points race-hook)
                (only-in torch/runtime/reaper
                         reap-after-collection! reap-when-dead! reaped wake-reapers!)
                (only-in (submod torch/runtime/reaper private)
                         reaper-statistics reaper-threads)
                (only-in torch/tests/private/op-calls crossings-of faulted-at? op-calls-of)
                (only-in torch/tests/private/race-harness with-race-hook)
                (only-in torch/tests/private/wedge call-with-process-deadline))
       (define holding (box #f))
       (define go (box #f))
       (set-box! race-hook
                 (lambda (name subject)
                   (when (and (eq? name 'reaper-taken)
                              (memq subject (reaper-threads))
                              (cas-claim! holding #f subject #:site 'gate))
                     (let spin () (unless (unbox go) (spin))))))
       (define kind (reaped 'held (lambda (_v) (void))))
       (define (released) (hash-ref (reaper-statistics) 'released))
       (define (settle!)
         (collect-garbage)
         (let reap ([seen (released)])
           (reap-after-collection!)
           (unless (= seen (released)) (reap (released)))))
       (call-with-process-deadline
        50
        (lambda ()
          (let hold ()
            (unless (unbox holding)
              (reap-when-dead! kind (make-vector 1 0))
              (collect-garbage)
              (wake-reapers!)
              (sleep 0.01)
              (hold)))
          ,@body))))

  (define dead-generator-program
    (holding-the-reaper
     '(define (op)
        (reap-after-collection!)
        (zeros 1))
     '(op-calls-of op)
     '(settle!)
     '(define alone (op-calls-of op))
     '(settle!)
     '(make-generator 1)
     '(collect-garbage)
     '(define before (released))
     '(define with-a-dead-generator (op-calls-of op))
     '(define freed (- (released) before))
     '(set-box! go #t)
     '(eprintf "op alone ~a, with a dead generator freed in its count ~a (~a released)\n"
               alone with-a-dead-generator freed)
     '(exit (if (and (= with-a-dead-generator alone) (= freed 1)) 0 1))))

  (define dead-tensors 20)

  (define dead-tensors-program
    (holding-the-reaper
     '(define (op)
        (zeros 1))
     '(define (every-crossing-of thunk)
        (define here (current-thread))
        (define crossings 0)
        (define frees 0)
        (parameterize ([native-collect-at-troughs #f])
          (with-crossing-hook (lambda ()
                                (when (eq? (current-thread) here)
                                  (set! crossings (add1 crossings))))
            (with-race-hook (lambda (name _subject)
                              (when (and (eq? name 'free-released) (eq? (current-thread) here))
                                (set! frees (add1 frees))))
              (thunk))))
        (list crossings frees))
     `(define (with-dead-tensors measure)
        (settle!)
        (for ([_ (in-range ,dead-tensors)])
          (zeros 1))
        (collect-garbage)
        (define before (released))
        (define counted (measure op))
        (list counted (- (released) before)))
     '(void (crossings-of op) (every-crossing-of op))
     '(settle!)
     '(define alone (crossings-of op))
     '(settle!)
     '(define every-alone (car (every-crossing-of op)))
     '(define shared (with-dead-tensors crossings-of))
     '(define old (with-dead-tensors every-crossing-of))
     '(set-box! go #t)
     '(eprintf "op alone ~a, every crossing ~a; reaping dead tensors inline ~a, every crossing ~a\n"
               alone every-alone shared old)
     `(exit (if (and (equal? shared (list alone ,dead-tensors))
                     (equal? old (list (list (+ every-alone ,dead-tensors) 0) ,dead-tensors)))
                0
                1))))

  (define fault-sweep-program
    (holding-the-reaper
     '(define (op)
        (zeros 1))
     '(void (crossings-of op))
     '(settle!)
     '(define alone (crossings-of op))
     `(define (sweep k)
        (settle!)
        (for ([_ (in-range ,dead-tensors)])
          (zeros 1))
        (collect-garbage)
        (define before (released))
        (define faulted? (faulted-at? k op))
        (define reaped (- (released) before))
        (if faulted? (cons reaped (sweep (add1 k))) (list reaped)))
     '(define failures (finalizer-failures))
     '(define reaped (sweep 1))
     '(define failed (- (finalizer-failures) failures))
     '(set-box! go #t)
     '(eprintf "op alone ~a; a sweep reaped ~a inline, ~a finalizer failures\n"
               alone reaped failed)
     `(exit (if (and (= (length reaped) (add1 alone))
                     (= (last reaped) ,dead-tensors)
                     (zero? failed))
                0
                1))))

  (test-case "op-calls-of counts no release a reaper batch on its thread makes"
    (check-equal? (with-one-reaper (lambda () (exit-status-of dead-generator-program #:within 60)))
                  0))

  (test-case "crossings-of counts none of the dead tensors an op reaps inline after a collection"
    (check-equal? (with-one-reaper (lambda () (exit-status-of dead-tensors-program #:within 60)))
                  0))

  (test-case "a fault sweep over an op that reaps inline faults each of the op's crossings, no release"
    (check-equal? (with-one-reaper (lambda () (exit-status-of fault-sweep-program #:within 60)))
                  0))

  (test-case "host-read-crossings-of counts a read's crossings and no op's"
    (define t (ones 1))
    (for ([read (in-list (list item tensor->list tensor->bytes))])
      (check-true (positive? (host-read-crossings-of (lambda () (read t)))) (format "~a" read))
      (check-true (positive? (host-read-crossings-of (lambda () (read (ones 1 #:dtype 'int64)))))
                  (format "~a, int64" read)))
    (check-equal? (host-read-crossings-of (lambda () (+ t t))) 0)))
