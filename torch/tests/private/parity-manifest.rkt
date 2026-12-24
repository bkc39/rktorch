#lang racket/base

(require (only-in racket/match match-define match-lambda))

(provide read-manifest
         required?
         (struct-out argument)
         (struct-out entry))

(struct argument (name kind length default keyword-only?) #:transparent)

(struct entry (name aten arguments inplace? returns) #:transparent)

(define no-default 'no-default)

(define (required? arg)
  (eq? no-default (argument-default arg)))

(define (option options keyword)
  (define found (memq keyword options))
  (and found (cadr found)))

(define read-argument
  (match-lambda
    [(list* name kind options)
     (argument name
               kind
               (option options '#:length)
               (if (memq '#:default options) (option options '#:default) no-default)
               (and (memq '#:kw options) #t))]))

(define (read-manifest path)
  (for/list ([line (in-list (with-input-from-file path read))])
    (match-define (list name aten arguments inplace? returns) line)
    (entry name aten (map read-argument arguments) inplace? returns)))
