#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../foreign.rkt" dtype tensor->bytes tensor->list tensor-shape)
           (only-in "../nn.rkt" Linear save-state!)
           (only-in "../nn/safetensors.rkt" read-safetensors safetensors-header safetensors-tensor)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train/private/format.rkt" read-checkpoint-file write-checkpoint!)
           (only-in "private/fixture-checkpoint.rkt" fixture-tree))

  (define-runtime-path master-file "master-checkpoint.ckpt")

  (define (same-tensor? a b)
    (and (equal? (dtype a) (dtype b))
         (equal? (tensor-shape a) (tensor-shape b))
         (equal? (tensor->bytes a) (tensor->bytes b))))

  (test-case "a checkpoint is the file master's writer wrote, byte for byte"
    (with-temporary-directory (dir #:template "stream-~a")
      (define path (build-path dir "c.ckpt"))
      (write-checkpoint! 'test path (fixture-tree))
      (check-equal? (file->bytes path) (file->bytes master-file))))

  (test-case "master's checkpoint reads back with every tensor, and shares as master's reader did"
    (define tree (read-checkpoint-file 'test master-file))
    (define model (hash-ref tree "state_dict"))
    (for ([(name t) (in-hash (hash-ref (fixture-tree) "state_dict"))])
      (check-true (same-tensor? (hash-ref model name) t) name))
    (match-define (list counts counts-again shared) (hash-ref tree "moments"))
    (check-eq? counts counts-again "a tensor outside the state dict is read once")
    (check-eq? (hash-ref model "a.weight") (hash-ref model "b.weight"))
    (check-eq? shared (hash-ref model "b.weight")))

  (test-case "an open file reads its own entries after its path is replaced"
    (with-temporary-directory (dir #:template "stream-~a")
      (define path (build-path dir "c.ckpt"))
      (write-checkpoint! 'test path (fixture-tree))
      (call-with-input-file* path
        (lambda (in)
          (define f (read-safetensors in))
          (save-state! (Linear 2 2) path)
          (define (entry name)
            (match-define (hash-table ('dtype tag) ('shape shape) ('data_offsets (list start end)))
              (hash-ref (safetensors-header f) name))
            (tensor->list (safetensors-tensor f tag shape start end)))
          (check-equal? (entry '|state_dict.a.weight|) '(1.5 -2.0 3.25 1.0))
          (check-equal? (entry '|state_dict.g.raw|) '(0 1 255) "a shorter entry after a longer")
          (check-equal? (entry '|state_dict.c.wide|) '(0.1) "a longer entry after a shorter"))))))
