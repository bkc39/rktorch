#lang racket/base

(require (only-in racket/list append* append-map first)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "parity-manifest.rkt" read-manifest))

(provide bound-ops
         lookalikes-of
         overrides-of
         read-tables
         table-of
         table-of-groups
         tables-for
         tables-with
         (struct-out tables))

(define-runtime-path manifest-path "../generated-parity.rktd")
(define-runtime-path recipes-path "../generated-parity-recipes.rktd")
(define-runtime-path overrides-path "../generated-parity-overrides.rktd")
(define-runtime-path untested-path "../generated-parity-untested.rktd")
(define-runtime-path unshown-path "../generated-parity-unshown.rktd")
(define-runtime-path lookalikes-path "../generated-parity-lookalikes.rktd")
(define-runtime-path symmetric-path "../generated-parity-symmetric.rktd")

(struct tables (recipes overrides untested unshown lookalikes symmetric) #:transparent)

(define (tables-with #:recipes [recipes (hasheq)]
                     #:overrides [overrides '()]
                     #:untested [untested (hasheq)]
                     #:unshown [unshown (hasheq)]
                     #:lookalikes [lookalikes (hasheq)]
                     #:symmetric [symmetric (hasheq)])
  (tables recipes overrides untested unshown lookalikes symmetric))

(define (read-datum path)
  (with-input-from-file path read))

(define (table-of lines)
  (for/fold ([table (hasheq)]) ([line (in-list lines)])
    (match-define (cons name rest) line)
    (when (hash-has-key? table name)
      (error 'generated-parity "~a has two lines in one table" name))
    (hash-set table name rest)))

(define (table-of-groups lines)
  (table-of (append-map (match-lambda
                          [(cons names rest) (map (lambda (name) (cons name rest)) names)])
                        lines)))

(define overrides-of
  (match-lambda
    [(list (? list? names) label specs) (map (lambda (name) (list name label specs)) names)]
    [override (list override)]))

(define (recorded-pairs line)
  (match line
    [(list (list (? list? classes) ...) _)
     (for*/list ([class (in-list classes)]
                 [name (in-list class)]
                 [other (in-list (append* (remq class classes)))])
       (cons name other))]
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
          (append-map overrides-of (read-datum overrides-path))
          (table-of-groups (read-datum untested-path))
          (for/hasheq ([(name lines) (in-hash (table-of-groups (read-datum unshown-path)))])
            (values name (table-of lines)))
          (lookalikes-of (read-datum lookalikes-path))
          (table-of-groups (read-datum symmetric-path))))

(define (tables-for names all)
  (define (rows table)
    (for/hasheq ([name (in-list names)] #:when (hash-has-key? table name))
      (values name (hash-ref table name))))
  (match-define (tables recipes overrides untested unshown _ symmetric) all)
  (tables (rows recipes)
          (filter (lambda (override) (memq (first override) names)) overrides)
          (rows untested)
          (rows unshown)
          (hasheq)
          (rows symmetric)))
