#lang racket/base

(require (only-in racket/match == match match-define match-lambda))

(provide find-entry
         read-manifest
         required?
         (struct-out argument)
         (struct-out swapped)
         (struct-out entry))

(struct argument (name kind length default keyword-only?) #:transparent)

(struct entry (name aten arguments inplace? returns no-retry?) #:transparent)

(struct swapped entry (positions) #:transparent)

(define no-default 'no-default)

(define (required? arg)
  (eq? no-default (argument-default arg)))

(define (option options keyword absent)
  (match options
    [(list _ ... (== keyword) value _ ...) value]
    [_ absent]))

(define read-argument
  (match-lambda
    [(list* name kind options)
     (argument name
               kind
               (option options '#:length #f)
               (option options '#:default no-default)
               (and (memq '#:kw options) #t))]))

(define (read-manifest path)
  (for/list ([line (in-list (with-input-from-file path read))])
    (match-define (list* name aten arguments inplace? returns flags) line)
    (entry name
           aten
           (map read-argument arguments)
           inplace?
           returns
           (and (memq '#:no-retry flags) #t))))

(define (find-entry manifest name)
  (or (findf (lambda (e) (eq? name (entry-name e))) manifest)
      (error 'find-entry "no op of the manifest is named ~a" name)))
