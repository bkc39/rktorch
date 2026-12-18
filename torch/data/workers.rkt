#lang racket/base

(require (only-in ffi/unsafe register-finalizer)
         (only-in ffi/unsafe/custodian
                  make-custodian-at-root register-custodian-shutdown
                  unregister-custodian-shutdown)
         (only-in racket/contract/base -> any any/c or/c)
         (only-in racket/future futures-enabled?)
         (only-in racket/match match match-define)
         (only-in racket/vector vector-extend)
         (only-in "../foreign.rkt"
                  current-generator device device-type make-generator tensor?)
         (only-in "../foreign/raw/race-points.rkt" race-point)
         (only-in (submod "../foreign/switches.rkt" private) set-local-num-threads!)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "dataset.rkt" collate/c dataset-batch dataset? indices/c)
         (only-in "results-queue.rkt"
                  batch-index/c results-queue results-queue-close! results-queue-put!
                  results-queue-take!))

(provide (struct-out built)
         (struct-out raised))

(module+ private
  (provide (struct-out pool-guard) live-worker-count worker-custodian))

(struct built (values-list))
(struct raised (value))

(struct request (index indices))

(define batch-result/c (or/c built? raised?))

;; Workers never reach the pool, so its finalizer can stop them.
(struct worker-pool (guard results [joined? #:mutable]))

;; The guard's shutdown callback runs under the custodian lock, so it only posts.
(struct pool-guard ([threads #:mutable] stop kill))

(define worker-custodian (make-custodian-at-root))

(define worker-threads (make-weak-hasheq))

(define (live-worker-count #:wait [seconds 0])
  (define deadline (+ (current-inexact-milliseconds) (* 1000 seconds)))
  (for/sum ([t (in-list (hash-keys worker-threads))])
    (define left (max 0 (/ (- deadline (current-inexact-milliseconds)) 1000)))
    (if (sync/timeout left (thread-dead-evt t)) 0 1)))

(define (parts v)
  (match v
    [(cons a d) (list a d)]
    [(? vector?) (vector->list v)]
    [(box b) (list b)]
    [(? hash?) (append (hash-keys v) (hash-values v))]
    [(? struct?) (cdr (vector->list (struct->vector v)))]
    [_ '()]))

(define (on-host? v)
  (define seen (make-hasheq))
  (let walk ([v v])
    (cond
      [(tensor? v) (eq? (device-type (device v)) 'cpu)]
      [(hash-ref seen v #f) #t]
      [else
       (hash-set! seen v #t)
       (andmap walk (parts v))])))

(define (fails? v)
  (not (exn:break? v)))

(define (build ds collate index indices)
  (with-handlers ([fails? raised])
    (define values-list
      (call-with-values (lambda () (dataset-batch ds indices collate)) list))
    (cond
      [(on-host? values-list) (built values-list)]
      [else
       (raise-arguments-error
        'dataloader
        "workers build CPU tensors, but a batch holds one on an accelerator"
        "batch" index)])))

(define (worker-prng seed)
  (define prng (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator prng])
    (random-seed (bitwise-and seed #x7FFFFFFF)))
  prng)

(define (one-intra-op-thread)
  (with-handlers ([fails? raised])
    (race-point worker-serving (current-thread))
    (when (futures-enabled?)
      (set-local-num-threads! 1))
    #f))

(define (serve ds collate results stop)
  (define failed (one-intra-op-thread))
  (define stopped (semaphore-peek-evt stop))
  (define received (handle-evt (thread-receive-evt) (lambda (_) (thread-receive))))
  (let loop ()
    (match (and (not (sync/timeout 0 stopped)) (sync stopped received))
      [(request index indices)
       (define result (or failed (build ds collate index indices)))
       (define more? (built? result))
       (results-queue-put! results index result)
       (race-point batch-delivered index)
       (when more? (loop))]
      [_ (void)])))

(define (reap guard registration)
  (match-define (pool-guard threads _ kill) guard)
  (define killed?
    (for/or ([t (in-vector threads)])
      (eq? (sync kill (thread-dead-evt t)) kill)))
  (for ([t (in-vector threads)] #:when killed?)
    (kill-thread t))
  (unregister-custodian-shutdown guard registration))

(define (guard-with! caller guard)
  (or (register-custodian-shutdown guard
                                   (lambda (g)
                                     (semaphore-post (pool-guard-stop g))
                                     (semaphore-post (pool-guard-kill g)))
                                   caller)
      (raise-arguments-error 'dataloader "the custodian has been shut down"
                             "custodian" caller)))

(define (start-reaper! guard registration)
  (parameterize ([current-custodian worker-custodian])
    (void (thread (lambda () (reap guard registration))))))

(define (start-thread ds collate seed results stop breaks caller)
  (define t
    (thread (lambda ()
              (call-with-break-parameterization
               breaks
               (lambda ()
                 (parameterize ([current-custodian caller]
                                [current-generator (make-generator seed)]
                                [current-pseudo-random-generator (worker-prng seed)])
                   (serve ds collate results stop)))))
            #:pool 'own))
  (hash-set! worker-threads t #t)
  t)

(define/contract-out (call-with-abort abort! thunk) ;; noqa
  (-> (-> any/c any) (-> any) any)
  (with-handlers ([(lambda (_v) #t)
                   (lambda (v)
                     (abort! v)
                     (raise v))])
    (thunk)))

(define (start-threads! guard ds collate n base-seed results breaks)
  (define caller (current-custodian))
  (define stop (pool-guard-stop guard))
  (parameterize ([current-custodian worker-custodian])
    (for/fold ([made (vector)]) ([k (in-range n)])
      (race-point worker-starting (vector->list made))
      (define threads (vector-extend made (add1 k) #f))
      (vector-set! threads k (start-thread ds collate (+ base-seed k) results stop breaks caller))
      (set-pool-guard-threads! guard threads)
      threads)))

(define/contract-out (start-workers ds collate n base-seed) ;; noqa
  (-> dataset? collate/c exact-positive-integer? exact-nonnegative-integer?
      worker-pool?)
  (define breaks (current-break-parameterization))
  (parameterize-break #f
    (define results (results-queue))
    (define stop (make-semaphore 0))
    ;; Both ways to stop exist before the first worker does.
    (define guard (pool-guard (vector) stop (make-semaphore 0)))
    (define pool (worker-pool guard results #f))
    (register-finalizer pool (lambda (_pool) (semaphore-post stop)))
    (define registration (guard-with! (current-custodian) guard))
    (call-with-abort (lambda (_v)
                       (semaphore-post stop)
                       (reap guard registration))
                     (lambda ()
                       (define threads
                         (start-threads! guard ds collate n base-seed results breaks))
                       (race-point workers-started threads)
                       (start-reaper! guard registration)))
    pool))

(define (worker-pool-threads pool)
  (pool-guard-threads (worker-pool-guard pool)))

(define (worker-of pool index)
  (modulo index (vector-length (worker-pool-threads pool))))

(define/contract-out (request-batch! pool index indices) ;; noqa
  (-> worker-pool? batch-index/c indices/c void?)
  (thread-send (vector-ref (worker-pool-threads pool) (worker-of pool index))
               (request index indices)
               #f)
  (void (race-point batch-requested index)))

(define/contract-out (receive-batch pool index breakable?) ;; noqa
  (-> worker-pool? batch-index/c boolean? batch-result/c)
  (define k (worker-of pool index))
  (define dead (thread-dead-evt (vector-ref (worker-pool-threads pool) k)))
  (or (results-queue-take! (worker-pool-results pool) index
                           #:abandon dead
                           #:breakable? breakable?)
      (raised (make-exn:fail
               (format "dataloader: worker ~a exited before delivering batch ~a" k index)
               (current-continuation-marks)))))

(define/contract-out (stop-workers! pool) (-> worker-pool? void?) ;; noqa
  (semaphore-post (pool-guard-stop (worker-pool-guard pool))))

(define join-seconds 5)

(define/contract-out (join-workers! pool) (-> worker-pool? void?) ;; noqa
  (stop-workers! pool)
  (cond
    [(worker-pool-joined? pool) (void)]
    [else
     (set-worker-pool-joined?! pool #t)
     (define deadline (alarm-evt (+ (current-inexact-milliseconds) (* 1000 join-seconds))))
     (parameterize-break #f
       (for ([t (in-vector (worker-pool-threads pool))])
         (sync deadline (thread-dead-evt t))))]))

(define/contract-out (abort-workers! pool) (-> worker-pool? void?) ;; noqa
  (stop-workers! pool)
  (results-queue-close! (worker-pool-results pool)))
