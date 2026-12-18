#lang racket/base

(require (only-in "../../foreign.rkt" bytes->tensor))

(provide fixture-tree)

;; Every dtype the format holds, one tensor under two state_dict names, and
;; one outside it reached twice: the tree master's writer wrote to
;; master-checkpoint.ckpt.
(define (fixture-tree)
  (define shared (bytes->tensor #"\0\0\300?\0\0\0\300\0\0P@\0\0\200?" 'float32 '(2 2)))
  (define counts (bytes->tensor #"\1\0\0\0\0\0\0\0\377\377\377\377\377\377\377\377" 'int64 '(2)))
  (hash "state_dict" (hash "a.weight" shared
                           "b.weight" shared
                           "c.wide" (bytes->tensor #"\232\231\231\231\231\231\271?" 'float64 '(1))
                           "d.half" (bytes->tensor #"\0<\0@\0\276" 'float16 '(3))
                           "e.brain" (bytes->tensor #"\200?\0@" 'bfloat16 '(2))
                           "f.mask" (bytes->tensor #"\1\0\1" 'bool '(3))
                           "g.raw" (bytes->tensor #"\0\1\377" 'uint8 '(3))
                           "h.empty" (bytes->tensor #"" 'float32 '(0 4))
                           "i.scalar" (bytes->tensor #"\0\0\200?" 'float32 '()))
        "moments" (list counts counts shared)
        "epoch" 3
        "ratio" 1/3
        "name" "fixture"))
