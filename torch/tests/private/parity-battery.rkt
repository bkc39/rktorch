#lang racket/base

(require (only-in racket/list append-map group-by index-where list-set remove-duplicates)
         (only-in racket/match match match-define)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-derive.rkt"
                  alternates candidates exact-scalars-ladder inexact-scalars-ladder infinity-ladder
                  large-scalars-ladder nan-ladder one-element-ladder scalar-kind? variant-ladder)
         (only-in "parity-manifest.rkt"
                  argument-kind argument-name entry-arguments entry-inplace? entry-name
                  entry-returns find-entry)
         (only-in "parity-oracle.rkt"
                  answer answer-moved? answer-run answer? group input-question lookalike-question
                  question-entry refusal refusal? run-specs)
         (only-in "parity-tables.rkt" tables)
         (only-in "parity-values.rkt" holds-tensor?))

(provide answered-battery
         recorded-unshown
         trial-accepted?
         trial-specs
         (struct-out battery)
         (struct-out constant)
         (struct-out resemblance)
         (struct-out trial)
         (struct-out variant))

(struct trial (entry label reply) #:transparent)
(struct variant (entry argument trials unshown) #:transparent)
(struct constant (variant position spec) #:transparent)
(struct resemblance (entry reply) #:transparent)
(struct battery (tables bases edges overrides variants constants resemblances) #:transparent)

(define (trial-accepted? t)
  (answer? (trial-reply t)))

(define (trial-specs t)
  (~> t trial-reply answer-run run-specs))

(define (ask-trials ask labels questions)
  (map trial (map question-entry questions) labels (ask questions)))

(define ((base-question recipes) e)
  (define inputs (hash-ref recipes (entry-name e) (lambda () (candidates e))))
  (input-question e (list (group #f (if (hash-has-key? recipes (entry-name e))
                                        (list inputs)
                                        inputs)))
                  #f))

(define ((edge-question ladder) base)
  (define e (trial-entry base))
  (input-question e (list (group #f (candidates e #:ladder ladder))) #t))

(define (takes-scalars? base)
  (ormap scalar-kind? (entry-arguments (trial-entry base))))

(define (ask-edges ask bases)
  (define (on-ladder label ladder bases)
    (ask-trials ask (map (lambda (_) label) bases) (map (edge-question ladder) bases)))
  (define scalar-bases (filter takes-scalars? bases))
  (append (on-ladder "[ties and NaN]" nan-ladder bases)
          (on-ladder "[infinities]" infinity-ladder bases)
          (on-ladder "[exact scalars]" exact-scalars-ladder scalar-bases)
          (on-ladder "[large exact scalars]" large-scalars-ladder scalar-bases)
          (on-ladder "[inexact scalars]" inexact-scalars-ladder scalar-bases)))

(define (ask-overrides ask manifest overrides)
  (define (override-question override)
    (match-define (list name _ specs) override)
    (input-question (find-entry manifest name) (list (group #f (list specs))) #f))
  (define (label override)
    (match-define (list _ label _) override)
    label)
  (ask-trials ask (map label overrides) (map override-question overrides)))

(struct slot (base position) #:transparent)

(define (slot-entry s)
  (trial-entry (slot-base s)))

(define (slot-argument s)
  (~> s slot-entry entry-arguments (list-ref (slot-position s)) argument-name))

(define (argument-slots bases)
  (for*/list ([base (in-list bases)]
              [position (in-range (length (trial-specs base)))])
    (slot base position)))

(define (int-array-slot? s)
  (~> s slot-entry entry-arguments (list-ref (slot-position s)) argument-kind
      (memq '(int-array optional-int-array))))

(define (empty-list-question s)
  (match-define (slot base position) s)
  (define e (slot-entry s))
  (define inputs
    (cons (trial-specs base) (candidates e #:ladder (append variant-ladder one-element-ladder))))
  (input-question e
                  (list (group #f
                               (for/list ([specs (in-list inputs)])
                                 (list-set specs position '()))))
                  #t))

(define (ask-empty-lists ask bases)
  (define slots (filter int-array-slot? (argument-slots bases)))
  (ask-trials ask
              (map (lambda (s) (format "[~a empty]" (slot-argument s))) slots)
              (map empty-list-question slots)))

(define (slot-question s bases)
  (define e (slot-entry s))
  (input-question e
                  (for/list ([specs (in-list bases)])
                    (group specs (alternates e specs (slot-position s))))
                  #f))

(define (own-base-question s)
  (slot-question s (list (trial-specs (slot-base s)))))

(define (other-bases-question s)
  (slot-question s (candidates (slot-entry s) #:ladder variant-ladder)))

(define (moved? reply)
  (and (answer? reply) (answer-moved? reply)))

(define (why-unshown reply)
  (match reply
    [(refusal reason) reason]
    [_ "no value tried changes the answer"]))

(define (why-both-unshown on-own-base on-other-bases)
  (define reason (why-unshown on-own-base))
  (define other-reason (why-unshown on-other-bases))
  (if (string=? reason other-reason)
      reason
      (format "~a; on other inputs: ~a" reason other-reason)))

(define (trials-of-slot s reply)
  (define (labelled suffix reply)
    (trial (slot-entry s) (format "[~a]~a" (slot-argument s) suffix) reply))
  (match reply
    [(? refusal?) '()]
    [(answer _ before _ _)
     #:when (equal? (run-specs before) (trial-specs (slot-base s)))
     (list (labelled "" reply))]
    [(answer _ before _ _)
     (list (labelled " unchanged" (answer before #f #f #f)) (labelled "" reply))]))

(define (variant-of s on-own-base on-other-bases)
  (define (tried reply unshown)
    (variant (slot-entry s) (slot-argument s) (trials-of-slot s reply) unshown))
  (cond
    [(moved? on-own-base) (tried on-own-base #f)]
    [(moved? on-other-bases) (tried on-other-bases #f)]
    [else (tried (if (answer? on-own-base) on-own-base on-other-bases)
                 (why-both-unshown on-own-base on-other-bases))]))

(define (ask-variants ask bases)
  (define slots (argument-slots bases))
  (define on-own-bases (ask (map own-base-question slots)))
  (define unmoved
    (for/list ([s (in-list slots)] [reply (in-list on-own-bases)] #:unless (moved? reply))
      s))
  (define on-other-bases
    (for/hasheq ([s (in-list unmoved)] [reply (in-list (ask (map other-bases-question unmoved)))])
      (values s reply)))
  (for/list ([s (in-list slots)] [reply (in-list on-own-bases)])
    (variant-of s reply (hash-ref on-other-bases s #f))))

(define (recorded-unshown unshown v)
  (match-define (variant e argument _ _) v)
  (~> unshown (hash-ref (entry-name e) (hasheq)) (hash-ref argument #f)))

(define (constants-of v trials)
  (match-define (variant e argument _ _) v)
  (define arguments (entry-arguments e))
  (define position (index-where arguments (lambda (arg) (eq? argument (argument-name arg)))))
  (define seen
    (for*/list ([t (in-list trials)]
                [spec (in-value (~> t trial-specs (list-ref position)))]
                #:unless (holds-tensor? spec))
      spec))
  (define both (if (~> arguments (list-ref position) argument-kind (eq? 'bool)) '(#f #t) '()))
  (for/list ([spec (in-list (remove-duplicates (append both seen)))])
    (constant v position spec)))

(define (constant-question c t)
  (match-define (constant _ position spec) c)
  (define specs (list-set (trial-specs t) position spec))
  (input-question (trial-entry t) (list (group #f (list specs))) #t))

(define (ask-constants ask unshown variants accepted)
  (define (trials-of v)
    (filter (lambda (t) (eq? (variant-entry v) (trial-entry t))) accepted))
  (define constants
    (for*/list ([v (in-list variants)]
                #:when (and (variant-unshown v) (recorded-unshown unshown v))
                [c (in-list (constants-of v (trials-of v)))])
      c))
  (define tries
    (for*/list ([c (in-list constants)] [t (in-list (trials-of (constant-variant c)))])
      (cons c t)))
  (define refused
    (for/list ([a-try (in-list tries)]
               [reply (in-list (ask (for/list ([a-try (in-list tries)])
                                      (constant-question (car a-try) (cdr a-try)))))]
               #:when (refusal? reply))
      (car a-try)))
  (remq* refused constants))

(define (signature e)
  (list (map argument-kind (entry-arguments e)) (entry-inplace? e) (entry-returns e)))

(define (ask-resemblances ask trials)
  (define inputs
    (for/fold ([inputs (hasheq)]) ([t (in-list trials)])
      (hash-update inputs (trial-entry t) (lambda (specs) (cons (trial-specs t) specs)) '())))
  (define questions
    (for*/list ([alike (in-list (~> (map trial-entry trials)
                                    (remove-duplicates eq?)
                                    (group-by signature _)))]
                #:when (> (length alike) 1)
                [e (in-list alike)])
      (lookalike-question e (hash-ref inputs e) (remq e alike))))
  (map resemblance (map question-entry questions) (ask questions)))

(define (answered-battery ask manifest hand-written)
  (match-define (tables recipes overrides untested unshown _) hand-written)
  (define bases
    (ask-trials ask (map (lambda (_) "") manifest) (map (base-question recipes) manifest)))
  (define varied
    (for/list ([t (in-list bases)]
               #:when (trial-accepted? t)
               #:unless (hash-has-key? untested (entry-name (trial-entry t))))
      t))
  (define edges (append (ask-edges ask varied) (ask-empty-lists ask varied)))
  (define overridden (ask-overrides ask manifest overrides))
  (define variants (ask-variants ask varied))
  (define accepted
    (filter trial-accepted?
            (append varied edges overridden (append-map variant-trials variants))))
  (battery hand-written
           bases
           edges
           overridden
           variants
           (ask-constants ask unshown variants accepted)
           (ask-resemblances ask accepted)))
