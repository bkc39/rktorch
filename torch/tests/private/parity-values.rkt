#lang racket/base

(require (only-in racket/list drop first)
         (only-in racket/match match)
         (only-in "../../generated.rkt" sum-dim-intlist)
         (only-in "../../main.rkt"
                  make-generator ne ones rand randn reshape tensor tensor->list ~>))

(provide spec->jsexpr
         spec->value
         spec-shape)

(define (nonfinite dims)
  (define finite (~> (apply randn dims) (reshape -1) tensor->list (drop 3)))
  (apply reshape (tensor (list* +inf.0 -inf.0 +nan.0 finite)) dims))

(define (spec->value spec)
  (match spec
    [`(randn ,dims ...) (apply randn dims)]
    [`(rand ,dims ...) (apply rand dims)]
    [`(ones ,dims ...) (apply ones dims)]
    [`(nonfinite ,dims ...) (nonfinite dims)]
    [`(generator ,seed) (make-generator seed)]
    [`(bool ,data) (~> data tensor (ne 0))]
    [`(int32 ,(? real? v)) (~> v exact->inexact tensor (sum-dim-intlist #f #f 'int32))]
    [`(,(and dtype (or 'float32 'float64 'int64 'uint8)) ,data) (tensor data #:dtype dtype)]
    [`(,(? symbol? form) ,_ ...) (error 'spec->value "no such tensor form: ~e" form)]
    [(? list? specs) (map spec->value specs)]
    [literal literal]))

(define (nested-shape data)
  (if (pair? data) (cons (length data) (nested-shape (first data))) '()))

(define (spec-shape spec)
  (match spec
    [`(,(or 'randn 'rand 'ones 'nonfinite) ,dims ...) dims]
    [`(,(or 'bool 'float32 'float64 'int32 'int64 'uint8) ,data) (nested-shape data)]
    [_ #f]))

(define (spec->jsexpr spec)
  (match spec
    [+inf.0 "+inf.0"]
    [-inf.0 "-inf.0"]
    [(? symbol? name) (symbol->string name)]
    [(? list? specs) (map spec->jsexpr specs)]
    [literal literal]))
