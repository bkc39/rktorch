#lang racket/base

(module+ test
  (require (only-in racket/list argmax)
           rackunit
           (only-in "../main.rkt" numel randn)
           (only-in "../nn.rkt" Linear Sequential load-state! parameters save-state! state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train/private/format.rkt" write-checkpoint!)
           (only-in "private/heap-allocation.rkt" settle-heap!))

  ;; Memory only falls at a collection, so the most the heap held during a
  ;; thunk is its use just before one of the collections it ran, or at its end.
  ;; The least of a few runs: a reaper releasing earlier garbage only adds.
  (define (peak-growth thunk)
    (for/fold ([least +inf.0]) ([_ (in-range 3)])
      (define receiver (make-log-receiver (current-logger) 'debug 'GC))
      (settle-heap! 'major)
      (define base (current-memory-use))
      (thunk)
      (define end (current-memory-use))
      (define before-each-collection
        (for/list ([event (in-producer (lambda () (sync/timeout 0 receiver)) #f)])
          (vector-ref (struct->vector (vector-ref event 2)) 2)))
      (min least (- (apply max end before-each-collection) base))))

  (define layers 32)
  (define (wide-model) (apply Sequential (for/list ([_ (in-range layers)]) (Linear 1024 512))))

  (define (largest-bytes tensors)
    (* 4 (numel (argmax numel tensors))))

  (define (check-bounded growth tensors what)
    (define largest (largest-bytes tensors))
    (define total (* 4 (for/sum ([t (in-list tensors)]) (numel t))))
    (check-true (< growth (* 4 largest))
                (format "~a grew the heap by ~a bytes; the largest tensor is ~a, all of them ~a"
                        what growth largest total)))

  (test-case "save-state! holds one tensor's bytes at a time, not the file's"
    (with-temporary-directory (dir #:template "memory-~a")
      (define net (wide-model))
      (define path (build-path dir "m.safetensors"))
      (check-bounded (peak-growth (lambda () (save-state! net path)))
                     (parameters net) "save-state!")))

  (test-case "load-state! holds one tensor's bytes at a time, not the file's"
    (with-temporary-directory (dir #:template "memory-~a")
      (define path (build-path dir "m.safetensors"))
      (save-state! (wide-model) path)
      (define net (wide-model))
      (check-bounded (peak-growth (lambda () (load-state! net path)))
                     (parameters net) "load-state!")))

  (test-case "a checkpoint is written one tensor at a time, the unnamed ones too"
    (with-temporary-directory (dir #:template "memory-~a")
      (define net (wide-model))
      (define moments (for/list ([_ (in-range 8)]) (randn 1024 512)))
      (define tree (hash "state_dict" (for/hash ([e (in-list (state-dict net))])
                                        (values (car e) (cdr e)))
                         "moments" moments))
      (define path (build-path dir "c.ckpt"))
      (check-bounded (peak-growth (lambda () (write-checkpoint! 'test path tree)))
                     (append (parameters net) moments) "write-checkpoint!"))))
