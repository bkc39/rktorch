#lang racket/base

(require (only-in racket/list append* append-map count remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-battery.rkt"
                  battery battery-bases battery-constants battery-resemblances battery-variants
                  constant-position constant-spec constant-variant recorded-unshown resemblance
                  resemblance-reply trial
                  trial-accepted? trial-entry trial-reply variant variant-entry variant-trials
                  variant-unshown)
         (only-in "parity-check.rkt" disagreements nameable-dtypes stuck-at)
         (only-in "parity-manifest.rkt" entry-inplace? entry-name entry-no-retry?)
         (only-in "parity-oracle.rkt"
                  answer-run answer-weak likeness refusal refusal-no-kernel? refusal-reason refusal?
                  run)
         (only-in "parity-tables.rkt" tables))

(provide aliases
         findings
         rejected
         summary)

(define ((listed? table) t)
  (hash-has-key? table (entry-name (trial-entry t))))

(define (rejected b)
  (match-define (battery (tables _ _ untested _ _) bases _ _ _ _ _) b)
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
  (match-define (battery (tables recipes _ untested _ _) bases _ _ _ _ _) b)
  (define names (map (lambda (t) (entry-name (trial-entry t))) bases))
  (for*/list ([table (in-list (list recipes untested))]
              [name (in-hash-keys table #t)]
              #:unless (memq name names))
    (format "~a: a recipe or untested line names no op of the manifest" name)))

(define (untested-findings b)
  (match-define (battery (tables _ _ untested _ _) bases _ _ _ _ _) b)
  (for*/list ([t (in-list bases)]
              [line (in-value (hash-ref untested (entry-name (trial-entry t)) #f))]
              #:when line
              [finding (in-value (untested-finding t (car line)))]
              #:when finding)
    (format "~a: ~a" (trial-name t) finding)))

(define (untested-finding t recorded)
  (define reply (trial-reply t))
  (define class
    (and (refusal? reply) (if (refusal-no-kernel? reply) 'no-cpu-kernel 'rejected)))
  (cond
    [(not class) "listed as untested, but PyTorch runs it; delete its line"]
    [(eq? class recorded) #f]
    [else
     (format "listed as ~a, but PyTorch answers ~a" recorded (refusal-reason reply))]))

(define (repeats-its-effect? t)
  (match-define (run _ _ writes _ draws?) (~> t trial-reply answer-run))
  (or draws? (ormap values (append* writes))))

(define (retry-findings b)
  (define careless
    (for/list ([t (in-list (compared-trials b))]
               #:do [(define e (trial-entry t))]
               #:unless (or (entry-inplace? e) (entry-no-retry? e))
               #:when (and (trial-accepted? t) (repeats-its-effect? t)))
      (entry-name e)))
  (for/list ([name (in-list (remove-duplicates careless))])
    (format "~a: a second run draws or writes again, and its form lacks #:no-retry" name)))

(define (variant-name v)
  (match-define (variant e argument _ _) v)
  (format "~a[~a]" (entry-name e) argument))

(define (unrecorded-variants b)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _ _) b)
  (for/list ([v (in-list variants)]
             #:when (variant-unshown v)
             #:unless (recorded-unshown unshown v))
    v))

(define (recorded-as-unshown? b v)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ _ _ _) b)
  (recorded-unshown unshown v))

(define (accepted-trials-of b e)
  (for/list ([t (in-list (compared-trials b))]
             #:when (and (trial-accepted? t) (eq? e (trial-entry t))))
    t))

(define (passes? op t)
  (null? (disagreements (trial-entry t) op (~> t trial-reply answer-run))))

(define (values-that-pass-stuck b v trials op)
  (for/list ([c (in-list (battery-constants b))]
             #:when (eq? v (constant-variant c))
             #:when (for/and ([t (in-list trials)])
                      (passes? (stuck-at op (constant-position c) (constant-spec c)) t)))
    (constant-spec c)))

(define (stuck-findings b op-of)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _ _) b)
  (for*/list ([v (in-list variants)]
              #:when (variant-unshown v)
              [recorded (in-value (recorded-unshown unshown v))]
              #:when recorded
              [op (in-value (~> v variant-entry entry-name op-of))]
              [trials (in-value (accepted-trials-of b (variant-entry v)))]
              #:when (andmap (lambda (t) (passes? op t)) trials)
              [passing (in-value (values-that-pass-stuck b v trials op))]
              #:unless (equal? passing (cdr recorded)))
    (format "~a: a binding stuck at ~s passes, and its line says ~s"
            (variant-name v)
            passing
            (cdr recorded))))

(define (unshown-findings b)
  (match-define (battery (tables _ _ _ unshown _) _ _ _ variants _ _) b)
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

(struct alike (answers kernels) #:transparent)

(define (alikes b)
  (for/hasheq ([r (in-list (battery-resemblances b))])
    (match-define (resemblance e reply) r)
    (values (entry-name e)
            (match reply
              [(likeness answers kernels)
               (alike (map entry-name answers) (map entry-name kernels))]
              [_ (alike '() '())]))))

(define ((alias-in found) name other)
  (define (reaches? from to)
    (~> found (hash-ref from) alike-kernels (memq to _)))
  (and (reaches? name other) (reaches? other name)))

(define (aliases b)
  (define found (alikes b))
  (define alias? (alias-in found))
  (for*/list ([(name a) (in-hash found #t)]
              [other (in-list (alike-kernels a))]
              #:when (symbol<? name other)
              #:when (alias? name other))
    (list name other)))

(define (unrecorded-lookalikes b)
  (match-define (battery (tables _ _ _ _ lookalikes) _ _ _ _ _ _) b)
  (define found (alikes b))
  (define alias? (alias-in found))
  (for*/list ([(name a) (in-hash found #t)]
              [others (in-value (for/list ([other (in-list (alike-answers a))]
                                           #:unless (memq other (hash-ref lookalikes name '()))
                                           #:unless (alias? name other))
                                  other))]
              #:unless (null? others))
    (cons name others)))

(define (lookalike-findings b)
  (match-define (battery (tables _ _ _ _ lookalikes) _ _ _ _ _ resemblances) b)
  (define refused
    (for*/hasheq ([r (in-list resemblances)] #:when (refusal? (resemblance-reply r)))
      (match-define (resemblance e (refusal reason)) r)
      (values (entry-name e) reason)))
  (define found (alikes b))
  (define alias? (alias-in found))
  (define (stale name other)
    (cond
      [(not (memq other (alike-answers (hash-ref found name (alike '() '())))))
       "is recorded as passing for it, but it doesn't"]
      [(alias? name other) "is recorded as passing for it, but both call the same kernels"]
      [else #f]))
  (append
   (for/list ([(name reason) (in-hash refused #t)])
     (format "~a: asking which ops answer alike fails: ~a" name reason))
   (for*/list ([pair (in-list (unrecorded-lookalikes b))]
               #:do [(match-define (cons name others) pair)]
               [other (in-list others)])
     (format "~a: ~a would pass for it on every input" name other))
   (for*/list ([(name others) (in-hash lookalikes #t)]
               #:unless (hash-has-key? refused name)
               [other (in-list others)]
               [why (in-value (stale name other))]
               #:when why)
     (format "~a: ~a ~a; delete it" name other why))))

(define (weak-bases b)
  (define telling
    (append (for/list ([t (in-list (compared-trials b))]
                       #:when (and (trial-accepted? t) (not (answer-weak (trial-reply t)))))
              (trial-entry t))
            (for/list ([v (in-list (battery-variants b))]
                       #:when (or (not (variant-unshown v)) (recorded-as-unshown? b v)))
              (variant-entry v))))
  (for/list ([t (in-list (battery-bases b))]
             #:when (and (trial-accepted? t) (answer-weak (trial-reply t)))
             #:unless (memq (trial-entry t) telling))
    t))

(define (weak-findings b)
  (for/list ([t (in-list (weak-bases b))])
    (format "~a: every answer is ~a; give it a recipe"
            (trial-name t)
            (answer-weak (trial-reply t)))))

(define (compared-trials b)
  (match-define (battery (tables _ _ untested _ _) bases edges overrides variants _ _) b)
  (append (filter (lambda (t) (not ((listed? untested) t))) bases)
          (filter trial-accepted? edges)
          overrides
          (append-map variant-trials variants)))

(define (findings b op-of)
  (append (unknown-names b)
          (untested-findings b)
          (retry-findings b)
          (weak-findings b)
          (append-map (lambda (t) (trial-findings t op-of)) (compared-trials b))
          (unshown-findings b)
          (stuck-findings b op-of)
          (lookalike-findings b)))

(define (unnameable? t)
  (match-define (run _ results writes _ _) (~> t trial-reply answer-run))
  (for/or ([described (in-list (append results (filter values (append* writes))))])
    (~> (hash-ref described 'dtype) string->symbol (memq nameable-dtypes) not)))

(define (listing descriptions)
  (if (null? descriptions)
      ""
      (format " (~a)" (string-join descriptions "; "))))

(define (summary b)
  (match-define
   (battery (tables recipes _ untested _ _) bases edges overrides variants _ resemblances)
   b)
  (define refused-edges (filter (lambda (t) (refusal? (trial-reply t))) edges))
  (define refused-resemblances
    (filter (lambda (r) (refusal? (resemblance-reply r))) resemblances))
  (define accepted (filter trial-accepted? bases))
  (define by-recipe (count (listed? recipes) accepted))
  (define weak (weak-bases b))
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
        (format "~a variants, ~a edge inputs, ~a overrides"
                (count (lambda (v) (pair? (variant-trials v))) variants)
                (count trial-accepted? edges)
                (length overrides))
        (format "~a edge inputs rejected~a"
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
        (format "~a pairs of ops call the same kernels" (length (aliases b)))
        (format "~a questions of which ops answer alike refused~a"
                (length refused-resemblances)
                (listing (for/list ([r (in-list refused-resemblances)])
                           (match-define (resemblance e (refusal reason)) r)
                           (format "~a: ~a" (entry-name e) reason))))
        (format "~a ops answer in a dtype Racket cannot name~a"
                (length unnamed)
                (listing (map symbol->string unnamed)))))
