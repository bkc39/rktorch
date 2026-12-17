#lang racket/base

(provide (struct-out source)
         fit-loop
         fit-loop-key
         full-checkpoint?
         tree-ref)

(struct source (path tree))

(define fit-loop-path '("loops" "fit_loop"))

(define (tree-ref tree keys)
  (for/fold ([v tree]) ([k (in-list keys)])
    (and (hash? v) (hash-ref v k #f))))

(define (fit-loop tree) (tree-ref tree fit-loop-path))

(define (fit-loop-key key) (append fit-loop-path (list key)))

(define (full-checkpoint? tree) (hash-has-key? tree "optimizer_states"))
