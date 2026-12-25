#lang racket/base

(module+ test
  (require (only-in ffi/unsafe
                    _fun _int _list _short _ulong _vector define-cstruct get-ffi-obj)
           (only-in racket/list range)
           (only-in racket/match match-define)
           rackunit
           "../data/results-queue.rkt"
           (only-in "../foreign/raw/cas.rkt" cas-claim!)
           (only-in "private/race-harness.rkt"
                    gate-hook make-gate release-gate! wait-for-arrival with-race-hook)
           (only-in "private/within.rkt" within))

  (define-cstruct _pollfd ([fd _int] [events _short] [revents _short]))
  (define POLLIN 1)

  (define (take q index [abandon never-evt])
    (within 10 (lambda () (results-queue-take! q index #:abandon abandon #:breakable? #f))))

  (test-case "a put result is taken"
    (define q (results-queue))
    (results-queue-put! q 3 'three)
    (check-equal? (take q 3) 'three))

  (test-case "take waits for a put from a parallel thread"
    (define q (results-queue))
    (define got #f)
    (define taker
      (thread (lambda ()
                (set! got (results-queue-take! q 0 #:abandon never-evt #:breakable? #f)))))
    (check-false (sync/timeout 0.1 taker))
    (define worker (thread (lambda () (results-queue-put! q 0 'zero)) #:pool 'own))
    (check-not-false (sync/timeout 10 worker))
    (check-not-false (sync/timeout 10 taker))
    (check-equal? got 'zero))

  (test-case "out-of-order puts are taken in index order"
    (define q (results-queue))
    (for ([index (in-list '(2 0 1))])
      (results-queue-put! q index (* 10 index)))
    (check-equal? (for/list ([index (in-range 3)]) (take q index)) '(0 10 20)))

  (test-case "take answers #f once the abandon event is ready and the result is absent"
    (define q (results-queue))
    (results-queue-put! q 1 'one)
    (check-false (take q 0 always-evt)))

  (test-case "a result put before the abandon event fires is still taken"
    (define q (results-queue))
    (results-queue-put! q 0 'zero)
    (check-equal? (take q 0 always-evt) 'zero)
    (define dropped
      (for/list ([index (in-range 1 201)]
                 #:unless (take q index (guard-evt (lambda ()
                                                     (results-queue-put! q index index)
                                                     always-evt))))
        index))
    (check-equal? dropped '()))

  (test-case "take removes the entry"
    (define q (results-queue))
    (results-queue-put! q 0 'zero)
    (check-equal? (take q 0) 'zero)
    (check-false (take q 0 always-evt)))

  (test-case "a closed queue lets go of its results and of any put after the close"
    (define q (results-queue))
    (define executor (make-will-executor))
    (define (registered v)
      (will-register executor v (lambda (_v) 'collected))
      v)
    (results-queue-put! q 0 (registered (list 'zero)))
    (results-queue-close! q)
    (results-queue-put! q 1 (registered (list 'one)))
    (results-queue-close! q)
    (check-equal? (for/fold ([run 0]) ([_ (in-range 20)] #:break (= run 2))
                    (collect-garbage 'major)
                    (+ run (for/sum ([_ (in-producer (lambda () (will-try-execute executor)) #f)])
                             1)))
                  2)
    (check-exn #rx"open[?]" (lambda () (take q 1 always-evt))))

  (test-case "a put that read the table before a close is let go once it writes"
    (define q (results-queue))
    (define executor (make-will-executor))
    (define handoff (box (list 'zero)))
    (will-register executor (unbox handoff) (lambda (_v) 'collected))
    (define g (make-gate 'results-table-read))
    (with-race-hook (gate-hook g)
      (define putter
        (thread (lambda ()
                  (define v (unbox handoff))
                  (set-box! handoff #f)
                  (results-queue-put! q 0 v))
                #:pool 'own))
      (check-equal? (wait-for-arrival g #:seconds 10) 'parked)
      (results-queue-close! q)
      (release-gate! g)
      (check-not-false (sync/timeout 10 putter)))
    (check-equal? (for/or ([_ (in-range 20)])
                    (collect-garbage 'major)
                    (will-try-execute executor))
                  'collected)
    (check-exn #rx"open[?]" (lambda () (take q 0 always-evt))))

  (test-case "a breakable take can be broken while it waits"
    (define q (results-queue))
    (define outcome #f)
    (define taker
      (thread (lambda ()
                (with-handlers ([exn:break? (lambda (e) (set! outcome e))])
                  (parameterize-break #f
                    (results-queue-take! q 0 #:abandon never-evt #:breakable? #t))))))
    (check-false (sync/timeout 0.1 taker))
    (break-thread taker)
    (check-not-false (sync/timeout 10 taker))
    (check-pred exn:break? outcome))

  (test-case "a non-breakable take keeps waiting through a break"
    (define q (results-queue))
    (define got #f)
    (define taker
      (thread (lambda ()
                (with-handlers ([exn:break? void])
                  (parameterize-break #f
                    (set! got (results-queue-take! q 0 #:abandon never-evt #:breakable? #f)))))))
    (check-false (sync/timeout 0.1 taker))
    (break-thread taker)
    (check-false (sync/timeout 0.1 taker))
    (results-queue-put! q 0 'zero)
    (check-not-false (sync/timeout 10 taker))
    (check-equal? got 'zero))

  (define pipe! (get-ffi-obj "pipe" #f (_fun (ends : (_vector o _int 2)) -> _int -> ends)))
  (define close-end! (get-ffi-obj "close" #f (_fun _int -> _int)))
  (define poll (get-ffi-obj "poll" #f (_fun (_list i _pollfd) _ulong _int -> _int)))

  (define (call-with-pipe proc)
    (match-define (vector read-end write-end) (pipe!))
    (define write-end-open? (box #t))
    (define (close-write-end!)
      (when (cas-claim! write-end-open? #t #f)
        (close-end! write-end)))
    (dynamic-wind void
                  (lambda () (proc read-end close-write-end!))
                  (lambda ()
                    (close-write-end!)
                    (close-end! read-end))))

  (test-case "puts complete while the main thread is inside a native call"
    (define safety-ms 60000)
    (call-with-pipe
     (lambda (read-end close-write-end!)
       (define q (results-queue))
       (define started (make-semaphore 0))
       (define deposited (box 0))
       (define watched (list (make-pollfd read-end POLLIN 0)))
       (collect-garbage 'minor)
       (define worker
         (thread (lambda ()
                   (semaphore-post started)
                   (for ([index (in-range 100)])
                     (results-queue-put! q index index)
                     (set-box! deposited (add1 index)))
                   (close-write-end!))
                 #:pool 'own))
       (check-not-false (sync/timeout 10 started))
       (define closed (poll watched 1 safety-ms))
       (check-equal? (list closed (unbox deposited)) '(1 100)
                     "the worker's last act ends the native call")
       (check-not-false (sync/timeout 10 worker))
       (check-equal? (for/list ([index (in-range 100)]) (take q index)) (range 100))))))
