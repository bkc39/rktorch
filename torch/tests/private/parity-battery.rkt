#lang racket/base

(require (only-in racket/list append-map count partition)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in "parity-check.rkt" disagreements nameable-dtypes)
         (only-in "parity-derive.rkt" alternates candidates variant-ladder)
         (only-in "parity-manifest.rkt" argument-name entry-arguments entry-name)
         (only-in "parity-oracle.rkt"
                  answer-moved? answer-results answer-specs answer-weak answer? group question
                  question-entry refusal-reason refusal?)
         (only-in "parity-tables.rkt" known known-recipes))

(provide findings
         pose
         rejected
         summary
         (struct-out battery)
         (struct-out trial))

(struct trial (entry label reply) #:transparent)

(struct battery (known bases overrides variants) #:transparent)

(define (trial-accepted? t)
  (answer? (trial-reply t)))

(define (put ask labels questions)
  (for/list ([label (in-list labels)] [q (in-list questions)] [reply (in-list (ask questions))])
    (trial (question-entry q) label reply)))

(define (base-question tables e)
  (define recipe (hash-ref (known-recipes tables) (entry-name e) #f))
  (question e (list (group #f (if recipe (list recipe) (candidates e))))))

(define (override-question manifest override)
  (match-define (list name label specs) override)
  (question (or (findf (lambda (e) (eq? name (entry-name e))) manifest)
                (error 'generated-parity "an override names an op outside the manifest: ~a" name))
            (list (group #f (list specs)))))

(struct slot (base position) #:transparent)

(define (slot-entry s)
  (trial-entry (slot-base s)))

(define (slot-label s)
  (format "[~a]" (argument-name (list-ref (entry-arguments (slot-entry s)) (slot-position s)))))

(define (slot-alternates s specs)
  (alternates (slot-entry s) specs (slot-position s)))

(define (slot-specs s)
  (answer-specs (trial-reply (slot-base s))))

(define (varied-slots bases)
  (for*/list ([base (in-list bases)]
              #:when (trial-accepted? base)
              [position (in-range (length (entry-arguments (trial-entry base))))]
              #:do [(define s (slot base position))]
              #:when (pair? (slot-alternates s (slot-specs s))))
    s))

(define (slot-question s bases)
  (question (slot-entry s)
            (for/list ([specs (in-list bases)])
              (group specs (slot-alternates s specs)))))

(define (moved? t)
  (match (trial-reply t)
    [(? answer? reply) (answer-moved? reply)]
    [_ #f]))

(define (pose-variants ask bases)
  (define slots (varied-slots bases))
  (define (put-slots slots bases-of)
    (put ask (map slot-label slots) (for/list ([s (in-list slots)]) (slot-question s (bases-of s)))))
  (define first-tries (put-slots slots (lambda (s) (list (slot-specs s)))))
  (define unmoved
    (for/list ([s (in-list slots)] [t (in-list first-tries)] #:unless (moved? t)) s))
  (define second-tries
    (put-slots unmoved (lambda (s) (candidates (slot-entry s) #:ladder variant-ladder))))
  (define better
    (for/hash ([s (in-list unmoved)] [t (in-list second-tries)] #:when (trial-accepted? t))
      (values s t)))
  (for/list ([s (in-list slots)] [t (in-list first-tries)])
    (define second (hash-ref better s #f))
    (if (and second (or (moved? second) (not (trial-accepted? t)))) second t)))

(define (pose ask manifest tables)
  (match-define (known _ overrides untested) tables)
  (define asked
    (put ask
         (append (map (lambda (_) "") manifest) (map cadr overrides))
         (append (for/list ([e (in-list manifest)]) (base-question tables e))
                 (for/list ([override (in-list overrides)]) (override-question manifest override)))))
  (define-values (bases driven)
    (partition (lambda (t) (string=? "" (trial-label t))) asked))
  (define tested
    (for/list ([t (in-list bases)]
               #:unless (hash-has-key? untested (entry-name (trial-entry t))))
      t))
  (battery tables bases driven (pose-variants ask tested)))

(define (rejected b)
  (for/list ([t (in-list (battery-bases b))] #:unless (trial-accepted? t)) t))

(define (named t text)
  (format "~a~a: ~a" (entry-name (trial-entry t)) (trial-label t) text))

(define (trial-findings t op-of)
  (match-define (trial e _ reply) t)
  (match reply
    [(? refusal?) (list (named t (format "PyTorch rejects it: ~a" (refusal-reason reply))))]
    [_ (map (lambda (reason) (named t reason)) (disagreements e (op-of (entry-name e)) reply))]))

(define (untested-findings t op-of)
  (if (null? (trial-findings t op-of))
      (list (named t "listed as untested, but it runs and agrees; delete its line"))
      '()))

(define (unknown-names b)
  (match-define (battery (known recipes _ untested) bases _ _) b)
  (define names (map (lambda (t) (entry-name (trial-entry t))) bases))
  (for*/list ([table (in-list (list recipes untested))]
              [name (in-hash-keys table #t)]
              #:unless (memq name names))
    (format "~a: a recipe or untested line names no op of the manifest" name)))

(define (findings b op-of)
  (match-define (battery (known _ _ untested) bases overrides variants) b)
  (define-values (listed tested)
    (partition (lambda (t) (hash-has-key? untested (entry-name (trial-entry t)))) bases))
  (append (unknown-names b)
          (append-map (lambda (t) (untested-findings t op-of)) listed)
          (append-map (lambda (t) (trial-findings t op-of))
                      (append tested overrides (filter trial-accepted? variants)))))

(define (unnameable? t)
  (for/or ([result (in-list (answer-results (trial-reply t)))])
    (not (memq (string->symbol (hash-ref result 'dtype)) nameable-dtypes))))

(define (listing trials describe)
  (if (null? trials)
      ""
      (format " (~a)" (string-join (map describe trials) ", "))))

(define (summary b)
  (match-define (battery (known recipes _ untested) bases overrides variants) b)
  (define (named-in? table)
    (lambda (t) (hash-has-key? table (entry-name (trial-entry t)))))
  (define accepted (filter trial-accepted? bases))
  (define by-recipe (count (named-in? recipes) accepted))
  (define weak (filter (lambda (t) (answer-weak (trial-reply t))) accepted))
  (define varied (filter trial-accepted? variants))
  (define still (filter (lambda (t) (not (moved? t))) variants))
  (define unnamed
    (filter unnameable? (append accepted (filter trial-accepted? overrides) varied)))
  (define (full-name t) (format "~a~a" (entry-name (trial-entry t)) (trial-label t)))
  (define (weak-name t) (format "~a ~a" (full-name t) (answer-weak (trial-reply t))))
  (list (format "~a ops: ~a derived, ~a by recipe, ~a rejected, ~a listed as untested"
                (length bases)
                (- (length accepted) by-recipe)
                by-recipe
                (- (length bases) (length accepted))
                (hash-count untested))
        (format "~a variants, ~a overrides" (length varied) (length overrides))
        (format "~a weak~a" (length weak) (listing weak weak-name))
        (format "~a arguments no variant shows to matter~a" (length still) (listing still full-name))
        (format "~a answers in a dtype Racket cannot name~a"
                (length unnamed)
                (listing unnamed full-name))))
