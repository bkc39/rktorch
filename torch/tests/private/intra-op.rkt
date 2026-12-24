#lang racket/base

(require (for-syntax (only-in syntax/parse/pre ...+ expr))
         (only-in ffi/unsafe _fun _int get-ffi-obj)
         (only-in racket/list append* remove-duplicates)
         (only-in racket/match match)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader define-dataset in-epochs)
         (only-in "../../foreign/raw/native-library.rkt" native-library)
         (only-in "../../main.rkt" num-threads set-num-threads!)
         (only-in "child.rkt" run-child))

(provide intra-op-child
         linux-threads?
         loader-reads
         native-counts
         on-own-thread
         os-threads
         parked-threads
         start-collector-sweepers!
         with-num-threads)

(define (intra-op-child program #:omp [omp #"2"] #:mkl [mkl #f] #:within [seconds 240])
  (run-child program
             #:environment `(("OMP_NUM_THREADS" . ,omp) ("MKL_NUM_THREADS" . ,mkl))
             #:within seconds))

(define (call-with-num-threads n thunk)
  (define before (num-threads))
  (dynamic-wind (lambda () (set-num-threads! n))
                thunk
                (lambda () (set-num-threads! before))))

(define-syntax-parse-rule (with-num-threads n:expr body:expr ...+) ;; noqa
  (call-with-num-threads n (lambda () body ...)))

(define (on-own-thread thunk)
  (define result (box #f))
  (thread-wait (thread (lambda () (set-box! result (thunk))) #:pool 'own))
  (unbox result))

(define-dataset reading (read)
  #:length 8
  #:ref (_i) (read))

(define (distinct batches)
  (~> batches append* (map car _) remove-duplicates))

(define (loader-reads workers #:read [read num-threads])
  (define loader (dataloader (reading read) #:batch-size 2 #:workers workers #:collate values))
  (list (distinct (for*/list ([_ (in-range 2)] [batch loader]) batch))
        (distinct (for/list ([(_e batch) (in-epochs loader 2)]) batch))))

(define (native-query name)
  (get-ffi-obj name native-library (_fun -> _int) (lambda () #f)))

(define native-counts
  (match (map native-query '("mkl_get_max_threads" "omp_get_max_threads"))
    [(list (? procedure? mkl) (? procedure? omp)) (lambda () (list (mkl) (omp)))]
    [_ #f]))

(define (linux-threads?)
  (and (eq? (system-type 'os*) 'linux) (file-exists? "/proc/self/status")))

(define (os-threads)
  (call-with-input-file "/proc/self/status"
    (lambda (in)
      (for/or ([line (in-lines in)])
        (match (regexp-match #px"^Threads:\\s+([0-9]+)" line)
          [(list _ n) (string->number n)]
          [#f #f])))))

(define (settled-os-threads #:reads [reads 5] #:apart [seconds 0.02] #:within [limit 5])
  (define deadline (+ (current-inexact-monotonic-milliseconds) (* 1000 limit)))
  (let loop ([last (os-threads)] [same 1])
    (cond
      [(or (= same reads) (> (current-inexact-monotonic-milliseconds) deadline)) last]
      [else
       (sleep seconds)
       (define now (os-threads))
       (loop now (if (= now last) (add1 same) 1))])))

(define (collect-while-allocating! k)
  (define started (make-semaphore 0))
  (define stop? (box #f))
  (define spinners
    (for/list ([_ (in-range k)])
      (thread (lambda ()
                (define sink (box #f))
                (semaphore-post started)
                (let loop ()
                  (unless (unbox stop?)
                    (set-box! sink (make-vector 16))
                    (loop))))
              #:pool 'own)))
  (for ([_ (in-range k)])
    (semaphore-wait started))
  (collect-garbage 'major)
  (set-box! stop? #t)
  (for-each thread-wait spinners))

(define (start-collector-sweepers! #:threads [k 16] #:rounds [rounds 8])
  (define before (settled-os-threads))
  (let loop ([left rounds])
    (collect-while-allocating! k)
    (unless (or (>= (- (settled-os-threads) before) k) (zero? left))
      (loop (sub1 left)))))

(define-dataset parking (op arrived gate)
  #:length 8
  #:ref (_i)
  (op)
  (semaphore-post arrived)
  (semaphore-wait gate)
  0)

(define (parked-threads op #:workers [workers 4])
  (define arrived (make-semaphore 0))
  (define gate (make-semaphore 0))
  (define before (settled-os-threads))
  (define consumer
    (thread (lambda ()
              (for ([_batch (dataloader (parking op arrived gate) #:workers workers
                                        #:collate values)])
                (void)))))
  (for ([_ (in-range workers)])
    (semaphore-wait arrived))
  (define parked (settled-os-threads))
  (for ([_ (in-range 8)])
    (semaphore-post gate))
  (thread-wait consumer)
  (list before parked (threads-settled-to before)))

(define (threads-settled-to target #:within [seconds 5])
  (define deadline (+ (current-inexact-monotonic-milliseconds) (* 1000 seconds)))
  (let loop ()
    (define now (os-threads))
    (cond
      [(or (<= now (add1 target)) (> (current-inexact-monotonic-milliseconds) deadline)) now]
      [else
       (sleep 0.05)
       (loop)])))
