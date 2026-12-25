#lang racket/base

(require (only-in racket/contract/base
                  -> ->* ->i </c <=/c >/c >=/c and/c any/c contract-out contract? listof
                  non-empty-listof not/c or/c real-in recursive-contract rename-contract
                  unsupplied-arg?)
         (only-in racket/flonum ->fl flexpt)
         (only-in racket/generic define/generic)
         (only-in racket/list append* append-map count)
         (only-in racket/match match match* match-define match-lambda struct*)
         (only-in racket/math pi)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "optim-groups.rkt"
                  store-cycle-bounds store-cycle-gaps store-fill-cycle! store-initial-lrs
                  store-initial-lrs! store-set-cycle! store-set-each! store-update-each!
                  store-values)
         (only-in "optim.rkt"
                  gen:optimizer group-index? lr-optimizer/c optimizer-parameters
                  optimizer-root optimizer-store optimizer? param-group-count)
         (only-in (submod "optim.rkt" private) prop:wrapped-optimizer)
         (only-in "private/state-shape.rkt" record/c state-real/c))

(provide (contract-out [scheduler? (-> any/c boolean?)]))

(module+ private
  (provide closed-form-rates))

(struct scheduler (optimizer rule covered [last #:mutable] [last-rates #:mutable])
  #:constructor-name make-scheduler
  #:name scheduler-value ;; noqa
  #:property prop:wrapped-optimizer (lambda (s) (scheduler-optimizer s))
  #:methods gen:optimizer
  [(define/generic inner-parameters optimizer-parameters)
   (define (optimizer-parameters s) (inner-parameters (scheduler-optimizer s)))
   (define (optimizer-step! s) (advance! s))])

(define schedulable/c
  (and/c lr-optimizer/c (not/c scheduler?)))

(struct shape ([bases #:mutable] next closed))

(struct rated ([bases #:mutable] rate))

(struct restarts ([bases #:mutable] t-0 t-mult eta-min [t-cur #:mutable] [t-i #:mutable]))

(struct cycle ([bases #:mutable] [total #:mutable] [phases #:mutable]))

(struct chain (schedulers))

(struct sequence (schedulers milestones))

(define (current-lrs s)
  (store-values (optimizer-store s) 'lr))

(define (settle! s t rates)
  (set-scheduler-last! s t)
  (set-scheduler-last-rates! s rates))

(define (update-lrs! s t f xs)
  (settle! s t (store-update-each! (optimizer-store s) 'lr f xs)))

(define (absolute rate _lr)
  rate)

(define (write-rates! s t rates)
  (update-lrs! s t absolute rates))

(define (raise-joined who . fields)
  (apply raise-arguments-error who
         "a parameter group joined the optimizer after the schedule was built" fields))

(define (groups-scheduled s)
  (define rule (scheduler-rule s))
  (define bases (length (rule-bases rule)))
  (if (rated? rule) (min bases (scheduler-covered s)) bases))

(define (check-covers! who s)
  (define scheduled (groups-scheduled s))
  (define groups (param-group-count s))
  (unless (= scheduled groups)
    (raise-joined who "scheduled groups" scheduled "groups" groups)))

(define (write-shape! s bases next t initial?)
  (update-lrs! s t (lambda (base lr) (next base lr t initial?)) bases))

(define (write-rated! s bases rate t)
  (write-rates! s t (map (lambda (base) (rate base t)) bases)))

(define (restart-rate eta-min base cur period)
  (+ eta-min (/ (* (- base eta-min) (+ 1.0 (cos (/ (* pi (->fl cur)) (->fl period))))) 2.0)))

(define (restart-rates bases eta-min cur period)
  (map (lambda (base) (restart-rate eta-min base cur period)) bases))

(define (restart-step! s r)
  (match-define (restarts bases t-0 t-mult eta-min t-cur t-i) r)
  (check-covers! 'cosine-annealing-warm-restarts s)
  (define last (scheduler-last s))
  (define-values (epoch cur period)
    (cond
      [(negative? last) (values 0 0 t-0)]
      [(>= (add1 t-cur) t-i) (values (add1 last) (modulo (add1 t-cur) t-i) (* t-i t-mult))]
      [else (values (add1 last) (add1 t-cur) t-i)]))
  (define rates (restart-rates bases eta-min cur period))
  (set-restarts-t-cur! r cur)
  (set-restarts-t-i! r period)
  (write-rates! s epoch rates))

(define (anneal start end pct)
  (+ end (* (/ (- start end) 2.0) (+ 1.0 (cos (* pi pct))))))

(define (cycle-rate r t initial bounds)
  (match-define (cycle _ total phases) r)
  (when (> t total)
    (raise-arguments-error 'one-cycle-lr "stepped past the cycle" "total-steps" total "step" t))
  (match-define (list max-lr min-lr) bounds)
  (define lrs (hash "initial_lr" initial "max_lr" max-lr "min_lr" min-lr))
  (let walk ([start 0] [phases phases])
    (match-define (cons (hash* ["end_step" end] ["start_lr" from] ["end_lr" to]) later) phases)
    (if (or (<= t end) (null? later))
        (anneal (hash-ref lrs from) (hash-ref lrs to) (/ (- t start) (- end start)))
        (walk end later))))

(define (write-cycle! s r t #:who [who 'one-cycle-lr])
  (define st (optimizer-store s))
  (define gaps (store-cycle-gaps st))
  (unless (null? gaps)
    (raise-arguments-error who "a parameter group has no cycle" "groups" gaps))
  (store-fill-cycle! st)
  (write-rates! s t (map (lambda (initial bounds) (cycle-rate r t initial bounds))
                         (store-initial-lrs st)
                         (store-cycle-bounds st))))

(define (milestones-reached milestones t)
  (count (lambda (m) (<= m t)) milestones))

(define (bisect-right milestones t)
  (let search ([lo 0] [hi (vector-length milestones)])
    (define mid (quotient (+ lo hi) 2))
    (cond
      [(>= lo hi) lo]
      [(< t (vector-ref milestones mid)) (search lo mid)]
      [else (search (add1 mid) hi)])))

(define (sequence-step! s subs milestones)
  (define t (add1 (scheduler-last s)))
  (define i (bisect-right milestones t))
  (define sub (vector-ref subs i))
  (define crossed? (and (positive? i) (= (vector-ref milestones (sub1 i)) t)))
  (if crossed? (start-at-zero! sub) (advance! sub))
  (settle! s t (scheduler-last-rates sub)))

(define (advance! s)
  (define t (add1 (scheduler-last s)))
  (match (scheduler-rule s)
    [(struct* shape ([bases bases] [next next])) (write-shape! s bases next t #f)]
    [(struct* rated ([bases bases] [rate rate]))
     (check-covers! 'lambda-lr s)
     (write-rated! s bases rate t)]
    [(and (struct* restarts ()) r) (restart-step! s r)]
    [(and (struct* cycle ()) r) (write-cycle! s r t)]
    [(struct* chain ([schedulers subs]))
     (for-each advance! subs)
     (settle! s t (current-lrs s))]
    [(struct* sequence ([schedulers subs] [milestones milestones]))
     (sequence-step! s subs milestones)]))

(define (initial-step! s)
  (match (scheduler-rule s)
    [(struct* shape ([bases bases] [next next]))
     (write-shape! s bases next (add1 (scheduler-last s)) #t)]
    [_ (advance! s)]))

(define (start-at-zero! s)
  (define rule (scheduler-rule s))
  (unless (or (cycle? rule) (inner-schedulers rule))
    (check-covers! 'sequential-lr s))
  (match rule
    [(struct* shape ([bases bases] [closed (? procedure? closed)]))
     (write-rates! s 0 (map (lambda (b) (closed b 0)) bases))]
    [(struct* shape ([bases bases] [next next])) (write-shape! s bases next 0 #f)]
    [(struct* rated ([bases bases] [rate rate])) (write-rated! s bases rate 0)]
    [(struct* restarts ([bases bases] [eta-min eta-min] [t-cur t-cur] [t-i t-i]))
     (write-rates! s 0 (restart-rates bases eta-min t-cur t-i))]
    [(and (struct* cycle ()) r) (write-cycle! s r 0 #:who 'sequential-lr)]
    [_ (raise-arguments-error 'sequential-lr
                              "a chained or sequential schedule cannot start at a milestone"
                              "schedule" s)]))

(define (step-back! s)
  (set-scheduler-last! s (sub1 (scheduler-last s))))

(define (undo! s)
  (match (scheduler-rule s)
    [(struct* chain ([schedulers subs]))
     (for-each undo! subs)
     (step-back! s)]
    [(struct* sequence ([schedulers subs])) (for ([sub (in-vector subs)]) (undo! sub))]
    [_ (step-back! s)]))

(define (build opt rule-of #:initial [initial #f])
  (define bases (store-initial-lrs! (optimizer-store opt) initial))
  (define s (make-scheduler opt (rule-of bases) (length bases) -1 #f))
  (initial-step! s)
  s)

(define (shaped-by opt next #:closed [closed #f])
  (build opt (lambda (bases) (shape bases next closed))))

(define (rated-by opt rate #:initial [initial #f])
  (build opt (lambda (bases) (rated bases rate)) #:initial initial))

(define (started opt rule rates)
  (define covered (apply max (map scheduler-covered (inner-schedulers rule))))
  (make-scheduler opt rule covered 0 rates))

(define (closed-form-rates s)
  (match (scheduler-rule s)
    [(struct* shape ([bases bases] [closed (? procedure? closed)]))
     (map (lambda (b) (real->double-flonum (closed b (scheduler-last s)))) bases)]
    [_ (scheduler-last-rates s)]))

(define/contract-out (scheduler-step-count s) ;; noqa
  (-> scheduler? exact-nonnegative-integer?)
  (max 0 (scheduler-last s)))

(define/contract-out (scheduler-rate s #:group [group 0]) ;; noqa
  (->i ([s scheduler?]) (#:group [group exact-nonnegative-integer?])
       #:pre/name (s group) "the optimizer has no parameter group with this index"
       (or (unsupplied-arg? group) (group-index? s group))
       #:pre/name (s group) "the group joined the optimizer since the schedule's last step!"
       (or (unsupplied-arg? group) (< group (length (scheduler-last-rates s))))
       [_ real?])
  (list-ref (scheduler-last-rates s) group))

(define/contract-out (step-lr opt #:step-size step-size #:gamma [gamma 0.1]) ;; noqa
  (->* [schedulable/c #:step-size exact-positive-integer?] [#:gamma real?]
       scheduler?)
  (let ([gamma (real->double-flonum gamma)])
    (shaped-by opt
               (lambda (_base lr t _initial?)
                 (if (or (zero? t) (positive? (modulo t step-size))) lr (* lr gamma)))
               #:closed (lambda (base t) (* base (flexpt gamma (->fl (quotient t step-size))))))))

(define/contract-out (multi-step-lr opt ;; noqa
                                    #:milestones milestones
                                    #:gamma [gamma 0.1])
  (->* [schedulable/c #:milestones (listof exact-nonnegative-integer?)]
       [#:gamma real?]
       scheduler?)
  (let ([gamma (real->double-flonum gamma)])
    (shaped-by opt
               (lambda (_base lr t _initial?)
                 (match (count (lambda (m) (= m t)) milestones)
                   [0 lr]
                   [n (* lr (flexpt gamma (->fl n)))]))
               #:closed (lambda (base t)
                          (* base (flexpt gamma (->fl (milestones-reached milestones t))))))))

(define/contract-out (exponential-lr opt #:gamma gamma) ;; noqa
  (-> schedulable/c #:gamma real? scheduler?)
  (let ([gamma (real->double-flonum gamma)])
    (shaped-by opt
               (lambda (_base lr _t initial?) (if initial? lr (* lr gamma)))
               #:closed (lambda (base t) (* base (flexpt gamma (->fl t)))))))

(define/contract-out (cosine-annealing-lr opt ;; noqa
                                          #:t-max t-max
                                          #:eta-min [eta-min 0.0])
  (->* [schedulable/c #:t-max exact-positive-integer?] [#:eta-min real?]
       scheduler?)
  (define (rises? t) (zero? (modulo (- t 1 t-max) (* 2 t-max))))
  (define (one-plus-cos t) (+ 1.0 (cos (/ (* pi (->fl t)) (->fl t-max)))))
  (let ([eta-min (real->double-flonum eta-min)])
    (shaped-by opt
               (lambda (base lr t initial?)
                 (cond
                   [initial? lr]
                   [(and (not base) (rises? t))
                    (raise-joined 'cosine-annealing-lr "t-max" t-max "step" t)]
                   [(rises? t)
                    (+ lr (/ (* (- base eta-min) (- 1.0 (cos (/ pi (->fl t-max))))) 2.0))]
                   [else
                    (+ (* (/ (one-plus-cos t) (one-plus-cos (sub1 t))) (- lr eta-min)) eta-min)]))
               #:closed (lambda (base t)
                          (+ eta-min (/ (* (- base eta-min) (one-plus-cos t)) 2.0))))))

(define/contract-out (linear-lr opt ;; noqa
                                #:start-factor [start-factor (/ 1.0 3.0)]
                                #:end-factor [end-factor 1.0]
                                #:total-iters [total-iters 5])
  (->* [schedulable/c]
       [#:start-factor (and/c (>/c 0) (<=/c 1)) #:end-factor (real-in 0 1)
        #:total-iters exact-positive-integer?]
       scheduler?)
  (define start (real->double-flonum start-factor))
  (define rise (- (real->double-flonum end-factor) start))
  (define total (->fl total-iters))
  (shaped-by opt
             (lambda (_base lr t initial?)
               (cond
                 [(zero? t) (* lr start)]
                 [(or initial? (> t total-iters)) lr]
                 [else (* lr (+ 1.0 (/ rise (+ (* total start) (* (->fl (sub1 t)) rise)))))]))
             #:closed (lambda (base t)
                        (* base (+ start (/ (* rise (->fl (min total-iters t))) total))))))

;; the two cosine phases of torch's OneCycleLR (anneal_strategy "cos",
;; three_phase False); momentum is left alone, cycle_momentum=False there
(define/contract-out (one-cycle-lr opt ;; noqa
                                   #:max-lr max-lr
                                   #:total-steps total-steps
                                   #:pct-start [pct-start 0.3]
                                   #:div-factor [div-factor 25.0]
                                   #:final-div-factor [final-div-factor 1e4])
  (->* [schedulable/c #:max-lr (>/c 0) #:total-steps exact-positive-integer?]
       [#:pct-start (and/c (>=/c 0) (</c 1)) #:div-factor (>/c 0)
        #:final-div-factor (>/c 0)]
       scheduler?)
  (define initial (/ max-lr div-factor))
  (define final (/ initial final-div-factor))
  (define (phase end-step from to momentum-from momentum-to)
    (hash "end_step" end-step "start_lr" from "end_lr" to
          "start_momentum" momentum-from "end_momentum" momentum-to))
  (define phases
    (list (phase (- (* pct-start total-steps) 1.0) "initial_lr" "max_lr"
                 "max_momentum" "base_momentum")
          (phase (sub1 total-steps) "max_lr" "min_lr" "base_momentum" "max_momentum")))
  (store-set-cycle! (optimizer-store opt) initial (list max-lr final))
  (build opt (lambda (bases) (cycle bases total-steps phases)) #:initial initial))

(define/contract-out (lambda-lr opt factor) ;; noqa
  (-> schedulable/c (-> exact-nonnegative-integer? real?) scheduler?)
  (rated-by opt (lambda (base t) (* base (real->double-flonum (factor t))))))

(define/contract-out (scheduler-optimizer-of s) ;; noqa
  (-> scheduler? any/c)
  (scheduler-optimizer s))

(define (wraps? s opt)
  (eq? (optimizer-root s) (optimizer-root opt)))

(define/contract-out (chained-scheduler schedulers) ;; noqa
  (->i ([schedulers (non-empty-listof scheduler?)])
       #:pre/name (schedulers) "every schedule in a chain wraps the same optimizer"
       (andmap (lambda (s) (wraps? s (car schedulers))) schedulers)
       [_ scheduler?])
  (define lead (car schedulers))
  (started (scheduler-optimizer lead) (chain schedulers) (current-lrs lead)))

(define (initial-rates-known? opt schedulers)
  (define groups (param-group-count opt))
  (or (andmap values (store-initial-lrs (optimizer-store opt)))
      (ormap (lambda (s) (= (scheduler-covered s) groups)) schedulers)))

(define/contract-out (sequential-lr opt schedulers #:milestones milestones) ;; noqa
  (->i ([opt schedulable/c] [schedulers (non-empty-listof scheduler?)]
        #:milestones [milestones (listof exact-nonnegative-integer?)])
       #:pre/name (opt schedulers) "every schedule wraps opt"
       (andmap (lambda (s) (wraps? s opt)) schedulers)
       #:pre/name (schedulers milestones) "sequential-lr takes one milestone fewer than schedules"
       (= (length milestones) (sub1 (length schedulers)))
       #:pre/name (opt schedulers) "a parameter group joined opt after the schedules were built"
       (initial-rates-known? opt schedulers)
       [_ scheduler?])
  (define st (optimizer-store opt))
  (store-set-each! st 'lr (store-initial-lrs! st #f))
  (for-each undo! schedulers)
  (match-define (and rule (sequence subs marks))
    (sequence (list->vector schedulers) (list->vector milestones)))
  (define lead (vector-ref subs (bisect-right marks 0)))
  (initial-step! lead)
  (started opt rule (scheduler-last-rates lead)))

(define/contract-out (cosine-annealing-warm-restarts opt ;; noqa
                                                     #:t-0 t-0
                                                     #:t-mult [t-mult 1]
                                                     #:eta-min [eta-min 0.0])
  (->* (schedulable/c #:t-0 exact-positive-integer?)
       (#:t-mult exact-positive-integer? #:eta-min real?)
       scheduler?)
  (build opt (lambda (bases) (restarts bases t-0 t-mult (real->double-flonum eta-min) -1 t-0))))

(define (bases-unless-chained? v)
  (not (eq? (hash-has-key? v "base_lrs") (hash-has-key? v "_schedulers"))))

(define (restarts-paired? v)
  (eq? (hash-has-key? v "T_cur") (hash-has-key? v "T_i")))

(define (cycle-paired? v)
  (eq? (hash-has-key? v "total_steps") (hash-has-key? v "_schedule_phases")))

(define phase-lr/c (or/c "initial_lr" "max_lr" "min_lr"))

(define phase/c
  (record/c (hash "end_step" state-real/c "start_lr" phase-lr/c "end_lr" phase-lr/c
                  "start_momentum" string? "end_momentum" string?)
            #:required '("end_step" "start_lr" "end_lr")))

(define/contract-out scheduler-state/c ;; noqa
  contract?
  (rename-contract
   (and/c (record/c (hash "last_epoch" exact-integer?
                          "base_lrs" (listof state-real/c)
                          "_last_lr" (listof state-real/c)
                          "T_cur" exact-nonnegative-integer?
                          "T_i" exact-positive-integer?
                          "total_steps" exact-positive-integer?
                          "_schedule_phases" (non-empty-listof phase/c)
                          "_schedulers" (listof (recursive-contract scheduler-state/c #:flat)))
                    #:required '("last_epoch" "_last_lr"))
          bases-unless-chained?
          restarts-paired?
          cycle-paired?)
   'scheduler-state/c))

(define (inner-schedulers rule)
  (match rule
    [(struct* chain ([schedulers subs])) subs]
    [(struct* sequence ([schedulers subs])) (vector->list subs)]
    [_ #f]))

(define (rule-bases rule)
  (match rule
    [(struct* shape ([bases bases])) bases]
    [(struct* rated ([bases bases])) bases]
    [(struct* restarts ([bases bases])) bases]
    [(struct* cycle ([bases bases])) bases]))

(define/contract-out (scheduler-state-dict s) ;; noqa
  (-> scheduler? scheduler-state/c)
  (define rule (scheduler-rule s))
  (define progress (hash "last_epoch" (scheduler-last s) "_last_lr" (scheduler-last-rates s)))
  (match rule
    [(app inner-schedulers (? list? subs))
     (hash-set progress "_schedulers" (map scheduler-state-dict subs))]
    [(struct* restarts ([bases bases] [t-cur t-cur] [t-i t-i]))
     (hash-set* progress "base_lrs" bases "T_cur" t-cur "T_i" t-i)]
    [(struct* cycle ([bases bases] [total total] [phases phases]))
     (hash-set* progress "base_lrs" bases "total_steps" total "_schedule_phases" phases)]
    [_ (hash-set progress "base_lrs" (rule-bases rule))]))

(define (state-problems s state where)
  (define rule (scheduler-rule s))
  (define groups (param-group-count s))
  (define (problem what) (list (cons where what)))
  (define (count-problems key)
    (define n (length (hash-ref state key)))
    (if (<= 1 n groups)
        '()
        (problem (format "~a has ~a rates, the optimizer ~a groups" key n groups))))
  (define subs (inner-schedulers rule))
  (define saved-subs (hash-ref state "_schedulers" #f))
  (append
   (count-problems "_last_lr")
   (cond
     [(and subs saved-subs (= (length subs) (length saved-subs)))
      (append* (for/list ([sub (in-list subs)] [saved (in-list saved-subs)] [i (in-naturals)])
                 (state-problems sub saved (format "~a._schedulers[~a]" where i))))]
     [(or subs saved-subs)
      (problem (format "the state wraps ~a schedules, the scheduler ~a"
                       (if saved-subs (length saved-subs) 0) (if subs (length subs) 0)))]
     [(not (eq? (restarts? rule) (hash-has-key? state "T_cur")))
      (problem (if (restarts? rule)
                   "warm restarts need T_cur and T_i"
                   "T_cur and T_i belong to warm restarts"))]
     [(and (hash-has-key? state "total_steps") (not (cycle? rule)))
      (problem "total_steps and _schedule_phases belong to one-cycle")]
     [else (count-problems "base_lrs")])))

(define (restore! s state)
  (define rule (scheduler-rule s))
  (match-define (hash* ["last_epoch" last] ["_last_lr" rates]) state)
  (settle! s last (map real->double-flonum rates))
  (match* (rule state)
    [((app inner-schedulers (? list? subs)) (hash* ["_schedulers" saved]))
     (for-each restore! subs saved)]
    [((? shape?) (hash* ["base_lrs" bases])) (set-shape-bases! rule bases)]
    [((? rated?) (hash* ["base_lrs" bases])) (set-rated-bases! rule bases)]
    [((? restarts?) (hash* ["base_lrs" bases] ["T_cur" t-cur] ["T_i" t-i]))
     (set-restarts-bases! rule bases)
     (set-restarts-t-cur! rule t-cur)
     (set-restarts-t-i! rule t-i)]
    [((? cycle?) (hash* ["base_lrs" bases] ["total_steps" total] ["_schedule_phases" phases]))
     (set-cycle-bases! rule bases)
     (set-cycle-total! rule total)
     (set-cycle-phases! rule phases)]
    [((? cycle?) (hash* ["base_lrs" bases])) (set-cycle-bases! rule bases)]))

(define/contract-out (load-scheduler-state! s state) ;; noqa
  (-> scheduler? scheduler-state/c void?)
  (match (state-problems s state "state")
    ['() (restore! s state)]
    [problems
     (apply raise-arguments-error 'load-scheduler-state! "the state does not fit the scheduler"
            (append-map (match-lambda [(cons label why) (list label why)]) problems))]))
