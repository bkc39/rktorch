#lang racket/base

(require (only-in racket/list first)
         (only-in racket/match match)
         (prefix-in g: (only-in "../../generated.rkt" complex conj imag))
         (only-in "../../main.rkt" make-generator ne ones rand randn reshape tensor ~>))

(provide holds-tensor?
         nameable-dtypes
         spec->jsexpr
         spec->value
         spec-dtype
         spec-shape)

(define nameable-dtypes
  '(float32 float64 int64 int32 int16 int8 uint8 bool float16 bfloat16))

(define (data-dtype? form)
  (memq form nameable-dtypes))

(define (tensor-of-dtype dtype data)
  (if (eq? 'bool dtype)
      (~> data tensor (ne 0))
      (tensor data #:dtype dtype)))

(define (cycled dtype period dims)
  (define data
    (for/list ([_ (in-range (apply * dims))] [v (in-cycle (in-list period))])
      v))
  (apply reshape (tensor-of-dtype dtype data) dims))

(define (spec->value spec)
  (match spec
    [`(randn ,dims ...) (apply randn dims)]
    [`(rand ,dims ...) (apply rand dims)]
    [`(ones ,dims ...) (apply ones dims)]
    [`(cycle ,dtype ,period ,dims ...) (cycled dtype period dims)]
    [`(generator ,seed) (make-generator seed)]
    [`(complex ,re ,im) (g:complex (spec->value re) (spec->value im))]
    [`(conj ,of) (g:conj (spec->value of))]
    [`(imag ,of) (g:imag (spec->value of))]
    [`(,(? data-dtype? dtype) ,data) (tensor-of-dtype dtype data)]
    [`(,(? symbol? form) ,_ ...) (error 'spec->value "no such tensor form: ~e" form)]
    [(? list? specs) (map spec->value specs)]
    [literal literal]))

(define (nested-shape data)
  (if (pair? data) (cons (length data) (nested-shape (first data))) '()))

(define (spec-shape spec)
  (match spec
    [`(,(or 'randn 'rand 'ones) ,dims ...) dims]
    [`(cycle ,_ ,_ ,dims ...) dims]
    [`(,(? data-dtype?) ,data) (nested-shape data)]
    [`(,(or 'complex 'conj 'imag) ,of ,_ ...) (spec-shape of)]
    [_ #f]))

(define (holds-tensor? spec)
  (and (or (spec-shape spec) (and (list? spec) (ormap spec-shape spec))) #t))

(define (spec-dtype spec)
  (match spec
    [`(,(or 'randn 'rand 'ones) ,_ ...) 'float32]
    [`(cycle ,dtype ,_ ...) dtype]
    [`(complex ,_ ...) 'complex64]
    [`(conj ,of) (spec-dtype of)]
    [`(imag ,_) 'float32]
    [`(,dtype ,_) dtype]))

(define (spec->jsexpr spec)
  (match spec
    [(or +inf.0 -inf.0 +nan.0) (number->string spec)]
    [(? symbol? name) (symbol->string name)]
    [(? list? specs) (map spec->jsexpr specs)]
    [literal literal]))
