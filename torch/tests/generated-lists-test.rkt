#lang racket/base

(module+ test
  (require (only-in racket/list list-update)
           rackunit
           (prefix-in g:
                      (only-in "../generated.rkt"
                               add-scalar add-scalar! as-strided! chunk split-copy-tensor split-sizes
                               split-tensor split-with-sizes-copy tensor-split-indices
                               tensor-split-sections unbind-int))
           "../main.rkt"
           (only-in "../foreign/raw/fault.rkt" with-crossing-hook)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/native-heap.rkt" small-block-bytes)
           (only-in "private/op-calls.rkt" crossings-of)
           (only-in "private/race-harness.rkt"
                    check-ledger ledger-snapshot make-watch pools seeded-generator settle!
                    spawn stop-worker! stops-for watch-hook with-race-hook worker-thread)
           (only-in "private/within.rkt" bounded-test within))

  (define (contents t)
    (list (dtype t) (shape t) (tensor->list t)))

  (define-check (check-same actual expected)
    (with-check-info (['actual (contents actual)] ['expected (contents expected)])
      (unless (equal? (contents actual) (contents expected))
        (fail-check))))

  (define (random-tensor rng #:least least)
    (define dims
      (for/list ([_ (in-range (add1 (random 3 rng)))])
        (+ least (random (- 6 least) rng))))
    (apply reshape (arange (apply * dims) #:dtype 'int64) dims))

  (define (random-dim t rng)
    (define rank (length (shape t)))
    (~> (* 2 rank) (random rng) (- rank)))

  (define (size-at t d)
    (define dims (shape t))
    (list-ref dims (modulo d (length dims))))

  (define (random-parts total rng)
    (define part (random (add1 total) rng))
    (if (= part total)
        (list part)
        (cons part (random-parts (- total part) rng))))

  (define (random-indices n rng)
    (sort (for/list ([_ (in-range (random 4 rng))]) (random (add1 n) rng)) <))

  (define (for-random-tensors name check #:least [least 0])
    (define rng (seeded-generator 67 name))
    (for ([i (in-range 40)])
      (define t (random-tensor rng #:least least))
      (define d (random-dim t rng))
      (with-check-info (['splitting name] ['case i] ['shape (shape t)] ['dim d])
        (check t d rng))))

  (define splittings
    (hasheq 'split (lambda (t d rng) (g:split-tensor t (add1 (random 6 rng)) d))
            'chunk (lambda (t d rng) (g:chunk t (add1 (random 6 rng)) d))
            'split-sizes
            (lambda (t d rng) (g:split-sizes t (random-parts (size-at t d) rng) d))
            'tensor-split
            (lambda (t d rng) (g:tensor-split-sections t (add1 (random 6 rng)) d))
            'tensor-split-indices
            (lambda (t d rng) (g:tensor-split-indices t (random-indices (size-at t d) rng) d))))

  (test-case "the parts of a split concatenate to the tensor"
    (for ([(name split) (in-hash splittings)])
      (for-random-tensors name
                          (lambda (t d rng) (check-same (cat (split t d rng) d) t)))))

  (test-case "the slices of an unbind stack to the tensor"
    (for-random-tensors 'unbind #:least 1
                        (lambda (t d _rng) (check-same (stack (g:unbind-int t d) d) t))))

  (test-case "a chunk that does not divide leaves a short last one, and nothing unbinds to nothing"
    (check-equal? (map shape (g:chunk (zeros 5) 4 0)) '((2) (2) (1)))
    (check-equal? (g:unbind-int (zeros 0 3) 0) '())
    (check-equal? (map shape (g:unbind-int (zeros 0 3) 1)) '((0) (0) (0))))

  (define (check-only-part-moves! t parts join rng)
    (define i (random (length parts) rng))
    (define before (map (lambda (p) (+ p 0)) parts))
    (g:add-scalar! (list-ref parts i) 1 1)
    (check-same t (join (list-update before i (lambda (p) (+ p 1))))))

  (test-case "writing to one part writes those elements of the tensor and no others"
    (for ([(name split) (in-hash splittings)])
      (for-random-tensors name
                          (lambda (t d rng)
                            (check-only-part-moves! t (split t d rng)
                                                    (lambda (parts) (cat parts d)) rng))))
    (for-random-tensors 'unbind #:least 1
                        (lambda (t d rng)
                          (check-only-part-moves! t (g:unbind-int t d)
                                                  (lambda (parts) (stack parts d)) rng))))

  (test-case "a list of any length is one native call"
    (define x (zeros 4))
    (define crossings-of-a-result (sub1 (crossings-of (lambda () (g:add-scalar x 1 1)))))
    (for ([n (in-list '(0 1 2 16))])
      (define t (zeros n 4))
      (check-equal? (crossings-of (lambda () (g:unbind-int t 0)))
                    (add1 (* n crossings-of-a-result))
                    (format "~a parts" n))))

  (test-case "in place on a part of a tracked tensor is PyTorch's error, and writes nothing"
    (define x (tensor '((1.0 2.0) (3.0 4.0)) #:requires-grad? #t))
    (define y (* x 2.0))
    (check-exn #rx"add-scalar!.*Output 0 of Unbind"
               (lambda () (g:add-scalar! (car (g:unbind-int y 0)) 1 1)))
    (check-equal? (tensor->list y) '(2.0 4.0 6.0 8.0)))

  (test-case "gradients flow back through every part"
    (check-true (gradcheck (lambda (x) (cat (g:chunk x 3 0) 0)) (list (randn 5 2))))
    (check-true (gradcheck (lambda (x) (cat (cdr (g:chunk x 3 0)) 0)) (list (randn 5 2)))))

  (define (diagnostic name)
    (cdr (assq name (finalizer-diagnostics))))

  (define-check (check-nothing-stays calls thunk)
    (thunk)
    (settle!)
    (define entries (diagnostic 'ledger-entries))
    (define native (small-block-bytes))
    (define collections (diagnostic 'pressure-collections))
    (for ([_ (in-range calls)]) (thunk))
    (define collected (- (diagnostic 'pressure-collections) collections))
    (settle!)
    (define grown (if native (- (small-block-bytes) native) 0))
    (with-check-info (['pressure-collections collected]
                      ['ledger-entries (- (diagnostic 'ledger-entries) entries)]
                      ['native-bytes grown])
      (unless (and (= entries (diagnostic 'ledger-entries)) (< grown 262144))
        (fail-check))))

  (bounded-test "ten thousand lists return their handles and their arrays"
    (define t (zeros 16 4))
    (check-nothing-stays 10000 (lambda () (g:split-tensor t 1 0)))
    (check-equal? (shape t) '(16 4)))

  (test-case "ten thousand refused lists leave nothing"
    (define t (zeros 16 4))
    (within 300
            (lambda ()
              (check-nothing-stays
               10000
               (lambda ()
                 (check-exn #rx"^split-tensor: .*tr_gen_split_tensor"
                            (lambda () (g:split-tensor t -1 0)))))))
    (check-equal? (shape t) '(16 4)))

  (define absurd (expt 2 59))

  (define (repeating dims)
    (g:as-strided! (ones 1) dims '(0 0) #f))

  (define (call-shrinking-after-the-first t dims thunk)
    (define here (current-thread))
    (define crossings 0)
    (define retry-collects 3)
    (define parts
      (with-crossing-hook (lambda ()
                            (when (eq? (current-thread) here)
                              (set! crossings (add1 crossings))
                              (when (= crossings retry-collects)
                                (g:as-strided! t dims '(0 0) #f))))
        (thunk)))
    (check-equal? (shape t) dims "the first attempt did not run out of memory")
    parts)

  (bounded-test "a list that runs out of memory is asked for once more"
    (define t (repeating (list 2 absurd)))
    (define parts
      (call-shrinking-after-the-first t '(2 3) (lambda () (g:split-copy-tensor t 1 0))))
    (check-equal? (map contents parts)
                  '((float32 (1 3) (1.0 1.0 1.0)) (float32 (1 3) (1.0 1.0 1.0)))))

  (bounded-test "a list that runs out of memory twice raises, and no handle stays"
    (define t (repeating (list (add1 absurd) 1)))
    (define (split) (g:split-with-sizes-copy t (list 1 absurd) 0))
    (check-nothing-stays
     5
     (lambda ()
       (check-exn (lambda (e)
                    (and (exn:fail:rktorch:oom? e)
                         (regexp-match? #rx"^split-with-sizes-copy: " (exn-message e))))
                  split)))
    (check-equal? (shape t) (list (add1 absurd) 1)))

  (define (spin-until ready?)
    (unless (ready?)
      (spin-until ready?)))

  (define (after ms)
    (define then (+ (current-inexact-milliseconds) ms))
    (lambda () (> (current-inexact-milliseconds) then)))

  (bounded-test "a kill between the native call and the registration waits for every handle"
    (define t (zeros 16 4))
    (define arrived (box #f))
    (define killing (box #f))
    (define registered 0)
    (define (hook name _subject)
      (case name
        [(handles-taken)
         (set-box! arrived #t)
         (spin-until (lambda () (unbox killing)))
         (spin-until (after 50))]
        [(handle-registered) (set! registered (add1 registered))]
        [else (void)]))
    (settle!)
    (define entries (diagnostic 'ledger-entries))
    (with-race-hook hook
      (define w (spawn (lambda () (g:split-tensor t 1 0)) #:pool 'own))
      (let wait ()
        (unless (unbox arrived)
          (sleep 0.001)
          (wait)))
      (set-box! killing #t)
      (stop-worker! w 'kill))
    (check-equal? registered 16)
    (settle!)
    (check-equal? (diagnostic 'ledger-entries) entries)
    (check-equal? (shape t) '(16 4)))

  (bounded-test "a break between the native call and the registration waits for every handle"
    (define t (zeros 16 4))
    (define registered 0)
    (define (hook name _subject)
      (case name
        [(handles-taken) (break-thread (current-thread))]
        [(handle-registered) (set! registered (add1 registered))]
        [else (void)]))
    (settle!)
    (define entries (diagnostic 'ledger-entries))
    (with-race-hook hook
      (check-exn exn:break? (lambda () (g:split-tensor t 1 0))))
    (check-equal? registered 16)
    (settle!)
    (check-equal? (diagnostic 'ledger-entries) entries)
    (check-equal? (shape t) '(16 4)))

  (define stop-threads (hasheq 'kill kill-thread 'break break-thread))

  (define (stop-loops-of-lists! t pool stop! rng)
    (for ([_ (in-range 100)])
      (define looping (make-semaphore 0))
      (define w
        (spawn (lambda ()
                 (g:split-tensor t 1 0)
                 (semaphore-post looping)
                 (let loop ()
                   (g:split-tensor t 1 0)
                   (loop)))
               #:pool pool))
      (semaphore-wait looping)
      (~> (random rng) (/ 500) sleep)
      (stop! w)
      (~> (worker-thread w) thread-dead-evt sync))
    (settle!))

  (bounded-test "a thread stopped anywhere in a loop of lists leaves no handle"
    (define t (zeros 16 4))
    (for* ([pool (in-list pools)] [stop-by (in-list (stops-for pool))])
      (define rng (seeded-generator 67 (list pool stop-by)))
      (define (stop-loops! stop!) (stop-loops-of-lists! t pool stop! rng))
      (define stop-without-a-deadline! (compose1 (hash-ref stop-threads stop-by) worker-thread))
      (stop-loops! stop-without-a-deadline!)
      (define native (small-block-bytes))
      (stop-loops! stop-without-a-deadline!)
      (define grown (if native (- (small-block-bytes) native) 0))
      (define seen (make-watch))
      (define base (ledger-snapshot))
      (define entries (diagnostic 'ledger-entries))
      (with-race-hook (watch-hook seen)
        (stop-loops! (lambda (w) (stop-worker! w stop-by))))
      (with-check-info (['pool pool] ['stopped-by stop-by] ['native-bytes grown])
        (check-ledger base seen)
        (check-equal? (diagnostic 'ledger-entries) entries)
        (check-true (< grown 262144))))
    (check-equal? (shape t) '(16 4))))
