#lang racket/base

(provide memory-format->code
         string->utf-8)

(define (string->utf-8 who v #:optional? [optional? #f])
  (cond
    [(string? v) (string->bytes/utf-8 v)]
    [(and optional? (not v)) #f]
    [else (raise-argument-error who (if optional? "(or/c string? #f)" "string?") v)]))

(define (memory-format->code who v)
  (case v
    [(#f) -1]
    [(contiguous-format) 0]
    [(preserve-format) 1]
    [(channels-last) 2]
    [(channels-last-3d) 3]
    [else
     (raise-argument-error
      who
      "(or/c 'contiguous-format 'preserve-format 'channels-last 'channels-last-3d #f)"
      v)]))
