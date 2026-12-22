#lang racket/base

(provide current-clock)

(define current-clock (make-parameter current-inexact-monotonic-milliseconds))
