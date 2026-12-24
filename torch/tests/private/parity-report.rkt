#lang racket/base

(require (only-in racket/list append-map count partition remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-battery.rkt"
                  battery battery-bases resemblance trial trial-accepted? trial-entry trial-reply
                  variant variant-trials variant-unshown)
         (only-in "parity-check.rkt" disagreements nameable-dtypes)
         (only-in "parity-manifest.rkt" entry-name)
         (only-in "parity-oracle.rkt" answer-run answer-weak refusal refusal? run)
         (only-in "parity-tables.rkt" tables))

(provide findings
         rejected
         summary)

(define ((listed? table) t)
  (hash-has-key? table (entry-name (trial-entry t))))

(define (rejected b)
  (match-define (battery (tables _ _ untested _ _) bases _ _ _ _) b)
  (for/list ([t (in-list bases)]
             #:unless (or (trial-accepted? t) ((listed? untested) t)))
    t))

(define (trial-name t)
  (match-define (trial e label _) t)
  (format "~a~a" (entry-name e) label))

(define (trial-findings t op-of)
  (match-define (trial e _ reply) t)
  (define reasons
    (match reply
      [(refusal reason) (list (format "PyTorch rejects it: ~a" reason))]
      [_ (disagreements e (op-of (entry-name e)) (answer-run reply))]))
  (map (lambda (reason) (format "~a: ~a" (trial-name t) reason)) reasons))

(define (unknown-names b)
  (match-define (battery (tables recipes _ untested _ _) bases _ _ _ _) b)
  (define names (map (lambda (t) (entry-name (trial-entry t))) bases))
  (for*/list ([table (in-list (list recipes untested))]
              [name (in-hash-keys table #t)]
              #:unless (memq name names))
    (format "~a: a recipe or untested line names no op of the manifest" name)))

(define (variant-name v)
  (match-define (variant e argument _ _) v)
  (format "~a[~a]" (entry-name e) argument))

(define (recorded-unshown? unshown v)
  (match-define (variant e argument _ _) v)
  (hash-has-key? (hash-ref unshown (entry-name e) (hasheq)) argument))

(define (unrecorded-variants b)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _) b)
  (for/list ([v (in-list variants)]
             #:when (variant-unshown v)
             #:unless (recorded-unshown? unshown v))
    v))

(define (unshown-findings b)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _) b)
  (define names (map variant-name (filter variant-unshown variants)))
  (append
   (for/list ([v (in-list (unrecorded-variants b))])
     (format "~a: no variant shows that it matters, and no line says why: ~a"
             (variant-name v)
             (variant-unshown v)))
   (for*/list ([(name arguments) (in-hash unshown #t)]
               [argument (in-hash-keys arguments #t)]
               #:do [(define slot (format "~a[~a]" name argument))]
               #:unless (member slot names))
     (format "~a: recorded as an argument no variant shows to matter, but it isn't one; delete its line"
             slot))))

(define (recorded-lookalikes lookalikes e)
  (match (hash-ref lookalikes (entry-name e) #f)
    [(list names _) names]
    [#f '()]))

(define (unrecorded-lookalikes b)
  (match-define (battery (tables _ _ _ _ lookalikes) _ _ _ _ resemblances) b)
  (for/list ([r (in-list resemblances)]
             #:do [(match-define (resemblance e reply) r)
                   (define found (if (refusal? reply) '() (map entry-name reply)))
                   (define others (remq* (recorded-lookalikes lookalikes e) found))]
             #:unless (null? others))
    (cons (entry-name e) others)))

(define (lookalike-findings b)
  (match-define (battery (tables _ _ _ _ lookalikes) _ _ _ _ resemblances) b)
  (define found
    (for/hasheq ([r (in-list resemblances)])
      (match-define (resemblance e reply) r)
      (values (entry-name e) reply)))
  (append
   (for/list ([(name reply) (in-hash found #t)] #:when (refusal? reply))
     (match-define (refusal reason) reply)
     (format "~a: asking which ops answer alike fails: ~a" name reason))
   (for*/list ([pair (in-list (unrecorded-lookalikes b))]
               #:do [(match-define (cons name others) pair)]
               [other (in-list others)])
     (format "~a: ~a would pass for it on every input" name other))
   (for*/list ([(name row) (in-hash lookalikes #t)]
               #:do [(match-define (list others _) row)
                     (define reply (hash-ref found name '()))]
               [other (in-list others)]
               #:unless (or (refusal? reply) (memq other (map entry-name reply))))
     (format "~a: ~a is recorded as passing for it, but it doesn't; delete it" name other))))

(define (compared-trials b)
  (match-define (battery (tables _ _ untested _ _) bases edges overrides variants _) b)
  (append (filter (lambda (t) (not ((listed? untested) t))) bases)
          (filter trial-accepted? edges)
          overrides
          (append-map variant-trials variants)))

(define (findings b op-of)
  (match-define (battery (tables _ _ untested _ _) bases _ _ _ _) b)
  (append (unknown-names b)
          (for/list ([t (in-list bases)]
                     #:when (and ((listed? untested) t) (trial-accepted? t)))
            (format "~a: listed as untested, but PyTorch runs it; delete its line" (trial-name t)))
          (append-map (lambda (t) (trial-findings t op-of)) (compared-trials b))
          (unshown-findings b)
          (lookalike-findings b)))

(define (unnameable? t)
  (match-define (run _ results writes) (~> t trial-reply answer-run))
  (for/or ([described (in-list (append results (filter values writes)))])
    (not (memq (string->symbol (hash-ref described 'dtype)) nameable-dtypes))))

(define (listing descriptions)
  (if (null? descriptions)
      ""
      (format " (~a)" (string-join descriptions "; "))))

(define (summary b)
  (match-define (battery (tables recipes _ untested _ _) bases edges overrides variants resemblances) b)
  (define accepted (filter trial-accepted? bases))
  (define by-recipe (count (listed? recipes) accepted))
  (define weak (filter (lambda (t) (answer-weak (trial-reply t))) accepted))
  (define unrecorded (unrecorded-variants b))
  (define pairs (unrecorded-lookalikes b))
  (define unnamed
    (~> (filter trial-accepted? (compared-trials b))
        (filter unnameable? _)
        (map (lambda (t) (entry-name (trial-entry t))) _)
        remove-duplicates))
  (list (format "~a ops: ~a derived, ~a by recipe, ~a rejected, ~a listed as untested"
                (length bases)
                (- (length accepted) by-recipe)
                by-recipe
                (length (rejected b))
                (hash-count untested))
        (format "~a variants, ~a inputs with ties and NaN, ~a overrides"
                (count (lambda (v) (pair? (variant-trials v))) variants)
                (count trial-accepted? edges)
                (length overrides))
        (format "~a weak~a"
                (length weak)
                (listing (for/list ([t (in-list weak)])
                           (format "~a ~a" (trial-name t) (answer-weak (trial-reply t))))))
        (format "~a arguments no variant shows to matter, ~a unrecorded~a"
                (count variant-unshown variants)
                (length unrecorded)
                (listing (for/list ([v (in-list unrecorded)])
                           (format "~a: ~a" (variant-name v) (variant-unshown v)))))
        (format "~a ops for which another would pass, unrecorded~a"
                (length pairs)
                (listing (for/list ([pair (in-list pairs)])
                           (match-define (cons name others) pair)
                           (format "~a: ~a" name (string-join (map symbol->string others) " ")))))
        (format "~a ops answer in a dtype Racket cannot name~a"
                (length unnamed)
                (listing (map symbol->string unnamed)))))
