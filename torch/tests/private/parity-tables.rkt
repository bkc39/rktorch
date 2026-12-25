#lang racket/base

(require (only-in racket/match match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "parity-manifest.rkt" read-manifest))

(provide bound-ops
         lookalikes-of
         read-tables
         table-of
         tables-for
         (struct-out tables))

(define-runtime-path manifest-path "../generated-parity.rktd")
(define-runtime-path recipes-path "../generated-parity-recipes.rktd")
(define-runtime-path overrides-path "../generated-parity-overrides.rktd")
(define-runtime-path untested-path "../generated-parity-untested.rktd")
(define-runtime-path unshown-path "../generated-parity-unshown.rktd")
(define-runtime-path lookalikes-path "../generated-parity-lookalikes.rktd")

(struct tables (recipes overrides untested unshown lookalikes) #:transparent)

(define (read-datum path)
  (with-input-from-file path read))

(define (table-of lines)
  (for/fold ([table (hasheq)]) ([line (in-list lines)])
    (match-define (cons name rest) line)
    (when (hash-has-key? table name)
      (error 'generated-parity "~a has two lines in one table" name))
    (hash-set table name rest)))

(define (recorded-pairs line)
  (match line
    [(list (and aliases (list _ _ _ ...)) _)
     (for*/list ([name (in-list aliases)] [other (in-list (remq name aliases))])
       (cons name other))]
    [(list name others _) (map (lambda (other) (cons name other)) others)]))

(define (lookalikes-of lines)
  (for*/fold ([table (hasheq)]) ([line (in-list lines)] [pair (in-list (recorded-pairs line))])
    (match-define (cons name other) pair)
    (define others (hash-ref table name '()))
    (when (memq other others)
      (error 'generated-parity "~a is recorded twice as passing for ~a" other name))
    (hash-set table name (append others (list other)))))

(define (bound-ops)
  (read-manifest manifest-path))

(define (read-tables)
  (tables (table-of (read-datum recipes-path))
          (read-datum overrides-path)
          (table-of (read-datum untested-path))
          (for/hasheq ([(name lines) (in-hash (table-of (read-datum unshown-path)))])
            (values name (table-of lines)))
          (lookalikes-of (read-datum lookalikes-path))))

(define (tables-for name all)
  (define (row table)
    (if (hash-has-key? table name) (hasheq name (hash-ref table name)) (hasheq)))
  (match-define (tables recipes overrides untested unshown _) all)
  (tables (row recipes)
          (filter (lambda (override) (eq? name (car override))) overrides)
          (row untested)
          (row unshown)
          (hasheq)))
