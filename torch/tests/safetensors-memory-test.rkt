#lang racket/base

(module+ test
  (require (only-in racket/list argmax)
           rackunit
           (only-in "../main.rkt" numel randn)
           (only-in "../nn.rkt" Linear Sequential load-state! parameters save-state! state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train/private/format.rkt" write-checkpoint!)
           (only-in "private/heap-allocation.rkt" peak-growth))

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
