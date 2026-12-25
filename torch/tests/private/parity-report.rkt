#lang racket/base

(require (only-in racket/list append* append-map count index-where remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-battery.rkt"
                  battery battery-bases resemblance resemblance-reply trial trial-accepted?
                  trial-entry trial-reply trial-specs variant variant-entry variant-trials
                  variant-unshown)
         (only-in "parity-check.rkt" disagreements nameable-dtypes stuck-at)
         (only-in "parity-manifest.rkt" argument-kind argument-name entry-arguments entry-name)
         (only-in "parity-oracle.rkt" answer-run answer-weak refusal refusal? run)
         (only-in "parity-tables.rkt" tables)
         (only-in "parity-values.rkt" holds-tensor?))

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

(define (recorded-unshown unshown v)
  (match-define (variant e argument _ _) v)
  (~> unshown (hash-ref (entry-name e) (hasheq)) (hash-ref argument #f)))

(define (unrecorded-variants b)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _) b)
  (for/list ([v (in-list variants)]
             #:when (variant-unshown v)
             #:unless (recorded-unshown unshown v))
    v))

(define (accepted-trials-of b e)
  (for/list ([t (in-list (compared-trials b))]
             #:when (and (trial-accepted? t) (eq? e (trial-entry t))))
    t))

(define (passes? op t)
  (null? (disagreements (trial-entry t) op (~> t trial-reply answer-run))))

(define (values-that-pass-stuck v trials op)
  (match-define (variant e argument _ _) v)
  (define position
    (index-where (entry-arguments e) (lambda (arg) (eq? argument (argument-name arg)))))
  (define kind (~> e entry-arguments (list-ref position) argument-kind))
  (define seen
    (for*/list ([t (in-list trials)]
                [spec (in-value (~> t trial-specs (list-ref position)))]
                #:unless (holds-tensor? spec))
      spec))
  (for/list ([spec (in-list (remove-duplicates (if (eq? 'bool kind) (list* #f #t seen) seen)))]
             #:when (for/and ([t (in-list trials)])
                      (passes? (stuck-at op position spec) t)))
    spec))

(define (stuck-findings b op-of)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _) b)
  (for*/list ([v (in-list variants)]
              #:when (variant-unshown v)
              [recorded (in-value (recorded-unshown unshown v))]
              #:when recorded
              [op (in-value (~> v variant-entry entry-name op-of))]
              [trials (in-value (accepted-trials-of b (variant-entry v)))]
              #:when (andmap (lambda (t) (passes? op t)) trials)
              [passing (in-value (values-that-pass-stuck v trials op))]
              #:unless (equal? passing (cdr recorded)))
    (format "~a: a binding stuck at ~s passes, and its line says ~s"
            (variant-name v)
            passing
            (cdr recorded))))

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
     (format "~a: recorded as unshown, but a variant shows it or no op has it; delete its line"
             slot))))

(define (recorded-lookalikes lookalikes e)
  (hash-ref lookalikes (entry-name e) '()))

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
   (for*/list ([(name others) (in-hash lookalikes #t)]
               #:do [(define reply (hash-ref found name '()))]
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
          (stuck-findings b op-of)
          (lookalike-findings b)))

(define (unnameable? t)
  (match-define (run _ results writes) (~> t trial-reply answer-run))
  (for/or ([described (in-list (append results (filter values (append* writes))))])
    (~> (hash-ref described 'dtype) string->symbol (memq nameable-dtypes) not)))

(define (listing descriptions)
  (if (null? descriptions)
      ""
      (format " (~a)" (string-join descriptions "; "))))

(define (summary b)
  (match-define (battery (tables recipes _ untested _ _) bases edges overrides variants resemblances)
    b)
  (define refused-edges (filter (lambda (t) (refusal? (trial-reply t))) edges))
  (define refused-resemblances
    (filter (lambda (r) (refusal? (resemblance-reply r))) resemblances))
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
        (format "~a variants, ~a inputs with ties, NaN or infinities, ~a overrides"
                (count (lambda (v) (pair? (variant-trials v))) variants)
                (count trial-accepted? edges)
                (length overrides))
        (format "~a inputs with ties, NaN or infinities rejected~a"
                (length refused-edges)
                (listing (map trial-name refused-edges)))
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
        (format "~a questions of which ops answer alike refused~a"
                (length refused-resemblances)
                (listing (for/list ([r (in-list refused-resemblances)])
                           (match-define (resemblance e (refusal reason)) r)
                           (format "~a: ~a" (entry-name e) reason))))
        (format "~a ops answer in a dtype Racket cannot name~a"
                (length unnamed)
                (listing (map symbol->string unnamed)))))
