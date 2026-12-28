#lang racket/base

(require (only-in racket/list append* append-map count first remove-duplicates)
         (only-in racket/match match match-define struct*)
         (only-in racket/string string-join)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-battery.rkt"
                  battery battery-bases battery-constants battery-resemblances battery-tables
                  battery-variants constant-position constant-spec constant-variant
                  recorded-unshown resemblance resemblance-reply trial trial-accepted?
                  trial-entry trial-reply variant variant-entry variant-trials variant-unshown)
         (only-in "parity-check.rkt" disagreements stuck-at)
         (only-in "parity-manifest.rkt"
                  argument-name entry-arguments entry-inplace? entry-name entry-no-retry?
                  swapped-positions swapped?)
         (only-in "parity-oracle.rkt"
                  answer-run answer-weak likeness likeness-answers likeness? refusal
                  refusal-no-kernel? refusal-reason refusal? run)
         (only-in "parity-tables.rkt"
                  tables tables-lookalikes tables-symmetric tables-unshown tables-untested)
         (only-in "parity-values.rkt" nameable-dtypes))

(provide aliases
         findings
         rejected
         summary)

(define ((listed? table) t)
  (hash-has-key? table (entry-name (trial-entry t))))

(define (rejected b)
  (define untested (tables-untested (battery-tables b)))
  (for/list ([t (in-list (battery-bases b))]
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
  (match-define (struct* tables ([recipes recipes] [untested untested])) (battery-tables b))
  (define names (map (lambda (t) (entry-name (trial-entry t))) (battery-bases b)))
  (for*/list ([table (in-list (list recipes untested))]
              [name (in-hash-keys table #t)]
              #:unless (memq name names))
    (format "~a: a recipe or untested line names no op of the manifest" name)))

(define (untested-findings b)
  (define untested (tables-untested (battery-tables b)))
  (for*/list ([t (in-list (battery-bases b))]
              [line (in-value (hash-ref untested (entry-name (trial-entry t)) #f))]
              #:when line
              [finding (in-value (untested-finding (trial-reply t) (first line)))]
              #:when finding)
    (format "~a: ~a" (trial-name t) finding)))

(define (untested-finding reply recorded)
  (cond
    [(not (refusal? reply)) "listed as untested, but PyTorch runs it; delete its line"]
    [(eq? recorded (if (refusal-no-kernel? reply) 'no-cpu-kernel 'rejected)) #f]
    [else (format "listed as ~a, but PyTorch answers ~a" recorded (refusal-reason reply))]))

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
  (for/list ([v (in-list (battery-variants b))]
             #:when (variant-unshown v)
             #:unless (recorded-as-unshown? b v))
    v))

(define (recorded-as-unshown? b v)
  (~> (battery-tables b) tables-unshown (recorded-unshown v)))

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
  (for*/list ([v (in-list (battery-variants b))]
              #:when (variant-unshown v)
              [recorded (in-value (recorded-as-unshown? b v))]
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
  (define unshown (tables-unshown (battery-tables b)))
  (define names (map variant-name (filter variant-unshown (battery-variants b))))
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

(define none-alike (alike '() '()))

(define (names-of-others peers)
  (map entry-name (filter (lambda (peer) (not (swapped? peer))) peers)))

(define (alikes b)
  (for/hasheq ([r (in-list (battery-resemblances b))])
    (match-define (resemblance e reply) r)
    (values (entry-name e)
            (match reply
              [(likeness answers kernels)
               (alike (names-of-others answers) (names-of-others kernels))]
              [_ none-alike]))))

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
  (define lookalikes (tables-lookalikes (battery-tables b)))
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
  (define lookalikes (tables-lookalikes (battery-tables b)))
  (define refused
    (for*/hasheq ([r (in-list (battery-resemblances b))] #:when (refusal? (resemblance-reply r)))
      (match-define (resemblance e (refusal reason)) r)
      (values (entry-name e) reason)))
  (define found (alikes b))
  (define alias? (alias-in found))
  (define (stale name other)
    (cond
      [(not (memq other (alike-answers (hash-ref found name none-alike))))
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

(define (swapped-names e)
  (define arguments (entry-arguments e))
  (map (lambda (position) (argument-name (list-ref arguments position))) (swapped-positions e)))

(define (unnoticed-swaps b)
  (for*/list ([r (in-list (battery-resemblances b))]
              #:when (likeness? (resemblance-reply r))
              [e (in-list (likeness-answers (resemblance-reply r)))]
              #:when (swapped? e))
    e))

(define (unrecorded-swaps b)
  (match-define (struct* tables ([unshown unshown] [symmetric symmetric])) (battery-tables b))
  (define (recorded? e)
    (define names (swapped-names e))
    (or (equal? names (symmetric-pair symmetric (entry-name e)))
        (let ([lines (hash-ref unshown (entry-name e) (hasheq))])
          (andmap (lambda (name) (hash-has-key? lines name)) names))))
  (filter (lambda (e) (not (recorded? e))) (unnoticed-swaps b)))

(define (symmetric-pair symmetric name)
  (match (hash-ref symmetric name #f)
    [(list one other _) (list one other)]
    [_ #f]))

(define (swap-findings b)
  (define symmetric (tables-symmetric (battery-tables b)))
  (define unnoticed
    (map (lambda (e) (cons (entry-name e) (swapped-names e))) (unnoticed-swaps b)))
  (append
   (for/list ([e (in-list (unrecorded-swaps b))])
     (format "~a could trade places in a binding and pass" (swap-name e)))
   (for*/list ([name (in-hash-keys symmetric #t)]
               [pair (in-value (symmetric-pair symmetric name))]
               #:unless (member (cons name pair) unnoticed))
     (match-define (list one other) pair)
     (format "~a: ~a and ~a are recorded as symmetric, but an input tells them apart; delete it"
             name one other))))

(define (swap-name e)
  (format "~a: ~a" (entry-name e) (string-join (map symbol->string (swapped-names e)) " and ")))

(define (weak-bases b)
  (define telling
    (append (for/list ([t (in-list (compared-trials b))]
                       #:when (and (trial-accepted? t) (~> t trial-reply answer-weak not)))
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
  (match-define
   (struct* battery ([bases bases] [edges edges] [overrides overrides] [variants variants]))
   b)
  (define untested (tables-untested (battery-tables b)))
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
          (lookalike-findings b)
          (swap-findings b)))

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
   (struct* battery
            ([tables (struct* tables ([recipes recipes] [untested untested]))]
             [bases bases]
             [edges edges]
             [overrides overrides]
             [variants variants]
             [resemblances resemblances]))
   b)
  (define refused-edges (filter (lambda (t) (refusal? (trial-reply t))) edges))
  (define refused-resemblances
    (filter (lambda (r) (refusal? (resemblance-reply r))) resemblances))
  (define accepted (filter trial-accepted? bases))
  (define by-recipe (count (listed? recipes) accepted))
  (define weak (weak-bases b))
  (define unrecorded (unrecorded-variants b))
  (define pairs (unrecorded-lookalikes b))
  (define swaps (map swap-name (unrecorded-swaps b)))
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
        (format "~a pairs of arguments that could trade places, unrecorded~a" (length swaps) (listing swaps))
        (format "~a pairs of ops call the same kernels" (length (aliases b)))
        (format "~a questions of which ops answer alike refused~a"
                (length refused-resemblances)
                (listing (for/list ([r (in-list refused-resemblances)])
                           (match-define (resemblance e (refusal reason)) r)
                           (format "~a: ~a" (entry-name e) reason))))
        (format "~a ops answer in a dtype Racket cannot name~a"
                (length unnamed)
                (listing (map symbol->string unnamed)))))
