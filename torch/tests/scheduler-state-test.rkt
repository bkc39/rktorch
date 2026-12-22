#lang racket/base

(module+ test
  (require (only-in racket/match match-define match-lambda)
           rackunit
           (only-in "../nn.rkt"
                    Linear chained-scheduler cosine-annealing-lr cosine-annealing-warm-restarts
                    exponential-lr lambda-lr learning-rate linear-lr load-optimizer-state!
                    load-scheduler-state! multi-step-lr one-cycle-lr optimizer-state-dict
                    param-group parameters scheduler-rate scheduler-state-dict sequential-lr sgd
                    step! step-lr)
           (only-in "private/blame.rkt" blamed blames-caller? contract-violation?)
           (only-in "private/comparable.rkt" comparable)
           (only-in threading ~>))

  (define blames-this-test? (blames-caller? "scheduler-state-test"))

  (define kinds
    `(("step" ,(lambda (o) (step-lr o #:step-size 2 #:gamma 0.5)))
      ("multi-step" ,(lambda (o) (multi-step-lr o #:milestones '(2 4) #:gamma 0.5)))
      ("exponential" ,(lambda (o) (exponential-lr o #:gamma 0.9)))
      ("cosine" ,(lambda (o) (cosine-annealing-lr o #:t-max 5 #:eta-min 0.001)))
      ("linear" ,(lambda (o) (linear-lr o #:start-factor 0.5 #:total-iters 4)))
      ("one-cycle" ,(lambda (o) (one-cycle-lr o #:max-lr 0.1 #:total-steps 12)))
      ("lambda" ,(lambda (o) (lambda-lr o (lambda (t) (expt 0.95 t)))))
      ("chained" ,(lambda (o) (chained-scheduler (list (step-lr o #:step-size 2 #:gamma 0.5)
                                                       (exponential-lr o #:gamma 0.9)))))
      ("sequential" ,(lambda (o) (sequential-lr o (list (linear-lr o #:start-factor 0.5
                                                                   #:total-iters 2)
                                                        (cosine-annealing-lr o #:t-max 5))
                                                #:milestones '(2))))
      ("warm restarts" ,(lambda (o) (cosine-annealing-warm-restarts o #:t-0 3 #:t-mult 2)))
      ("nested" ,(lambda (o)
                   (sequential-lr o
                                  (list (chained-scheduler
                                         (list (linear-lr o #:start-factor 0.5 #:total-iters 2)
                                               (exponential-lr o #:gamma 0.9)))
                                        (cosine-annealing-warm-restarts o #:t-0 2))
                                  #:milestones '(3))))))

  (define (rates s n)
    (for/list ([_ (in-range n)])
      (step! s)
      (list (scheduler-rate s) (learning-rate s))))

  (test-case "T3-L12: k steps, save, rebuild with another lr, load optimizer then scheduler"
    (for* ([kind (in-list kinds)] [k (in-list '(0 1 3 5))])
      (match-define (list name make) kind)
      (define net (Linear 2 1))
      (define opt (sgd (parameters net) #:lr 0.1 #:momentum 0.9))
      (define s (make opt))
      (void (rates s k))
      (define opt-state (optimizer-state-dict opt net))
      (define state (scheduler-state-dict s))
      (define rebuilt-opt (sgd (parameters net) #:lr 0.7 #:momentum 0.9))
      (define rebuilt (make rebuilt-opt))
      (load-optimizer-state! rebuilt-opt net opt-state)
      (load-scheduler-state! rebuilt state)
      (check-equal? (comparable (optimizer-state-dict rebuilt-opt net)) (comparable opt-state)
                    (format "~a after ~a: the optimizer, initial_lr included" name k))
      (check-equal? (scheduler-state-dict rebuilt) state (format "~a after ~a: the state" name k))
      (check-equal? (rates rebuilt 6) (rates s 6) (format "~a after ~a: the rates" name k))))

  (test-case "T3-L12: a state that does not fit the scheduler raises, leaving it as it was"
    (define (fresh make) (make (sgd (parameters (Linear 2 1)) #:lr 0.1)))
    (define (step-of o) (step-lr o #:step-size 2))
    (define (restarts-of o) (cosine-annealing-warm-restarts o #:t-0 2))
    (define (chain-of o) (chained-scheduler (list (step-of o) (exponential-lr o #:gamma 0.9))))
    (define (check-refused label make state rx)
      (define s (fresh make))
      (define before (scheduler-state-dict s))
      (check-exn rx (lambda () (load-scheduler-state! s state)) label)
      (check-equal? (scheduler-state-dict s) before (format "~a: unchanged" label)))
    (define plain (scheduler-state-dict (fresh step-of)))
    (check-refused "two rates for one group" step-of (hash-set plain "_last_lr" '(0.1 0.1))
                   #rx"_last_lr")
    (check-refused "warm restarts without T_cur" restarts-of plain #rx"T_cur")
    (check-refused "T_cur on a step schedule" step-of (scheduler-state-dict (fresh restarts-of))
                   #rx"T_cur")
    (check-refused "a leaf state into a chain" chain-of plain #rx"schedules")
    (define chained (scheduler-state-dict (fresh chain-of)))
    (check-refused "an inner state that does not fit" chain-of
                   (hash-update chained "_schedulers"
                                (match-lambda
                                  [(list first _) (list first (hash-set plain "base_lrs" '()))]))
                   #rx"_schedulers\\[1\\].*base_lrs"))

  (test-case "T3-L12: an exact one-cycle base survives a state round trip exact"
    (define net (Linear 2 1))
    (define (cycle o max-lr) (one-cycle-lr o #:max-lr max-lr #:div-factor 25 #:total-steps 12))
    (define opt (sgd (parameters net) #:lr 0.1))
    (define s (cycle opt 1/10))
    (void (rates s 3))
    (define state (scheduler-state-dict s))
    (check-equal? (hash-ref state "base_lrs") '(1/250))
    (define (initial-lrs o)
      (map (lambda (grp) (hash-ref grp "initial_lr"))
           (hash-ref (optimizer-state-dict o net) "param_groups")))
    (check-equal? (initial-lrs opt) '(1/250))
    (define rebuilt-opt (sgd (parameters net) #:lr 0.7))
    (define rebuilt (cycle rebuilt-opt 1/5))
    (check-equal? (hash-ref (scheduler-state-dict rebuilt) "base_lrs") '(1/125) "before the load")
    (load-optimizer-state! rebuilt-opt net (optimizer-state-dict opt net))
    (load-scheduler-state! rebuilt state)
    (check-equal? (hash-ref (scheduler-state-dict rebuilt) "base_lrs") '(1/250))
    (check-equal? (initial-lrs rebuilt-opt) '(1/250)))

  (test-case "#623: one-cycle writes max_lr and min_lr into every group, and a load restores them"
    (define net (Linear 2 1))
    (define (two-groups o-lr)
      (match-define (list w b) (parameters net))
      (sgd (list (param-group (list w)) (param-group (list b) #:lr 0.3)) #:lr o-lr))
    (define opt (two-groups 0.1))
    (~> (one-cycle-lr opt #:max-lr 0.1 #:total-steps 10 #:final-div-factor 100.0) (rates 2) void)
    (define (bounds o)
      (for/list ([grp (in-list (hash-ref (optimizer-state-dict o net) "param_groups"))])
        (map (lambda (k) (hash-ref grp k #f)) '("initial_lr" "max_lr" "min_lr"))))
    (define saved (list 0.004 0.1 (/ 0.004 100.0)))
    (check-equal? (bounds opt) (list saved saved))
    (define rebuilt-opt (two-groups 0.7))
    (void (one-cycle-lr rebuilt-opt #:max-lr 0.5 #:total-steps 12))
    (load-optimizer-state! rebuilt-opt net (optimizer-state-dict opt net))
    (check-equal? (bounds rebuilt-opt) (list saved saved)))

  (test-case "#623: a one-cycle state saved without its bounds follows the rebuilt schedule"
    (define net (Linear 2 1))
    (define (cycle o max-lr total) (one-cycle-lr o #:max-lr max-lr #:total-steps total))
    (define opt (sgd (parameters net) #:lr 0.1))
    (define s (cycle opt 0.1 10))
    (void (rates s 4))
    (define opt-state
      (hash-update (optimizer-state-dict opt net) "param_groups"
                   (lambda (groups)
                     (map (lambda (g) (~> g (hash-remove "max_lr") (hash-remove "min_lr")))
                          groups))))
    (define state (~> (scheduler-state-dict s) (hash-remove "total_steps")
                      (hash-remove "_schedule_phases")))
    (define rebuilt-opt (sgd (parameters net) #:lr 0.1))
    (define rebuilt (cycle rebuilt-opt 0.5 12))
    (load-optimizer-state! rebuilt-opt net opt-state)
    (load-scheduler-state! rebuilt state)
    (define fresh (~> (Linear 2 1) parameters (sgd #:lr 0.1) (cycle 0.5 12)))
    (void (rates fresh 4))
    (check-equal? (rates rebuilt 8) (rates fresh 8)))

  (test-case "#623: a group's max_lr and min_lr without its initial_lr blame the caller"
    (define net (Linear 2 1))
    (define opt (sgd (parameters net) #:lr 0.1))
    (~> (one-cycle-lr opt #:max-lr 0.1 #:total-steps 10) (rates 2) void)
    (define saved (optimizer-state-dict opt net))
    (define (without . keys)
      (hash-update saved "param_groups"
                   (lambda (groups)
                     (for/list ([g (in-list groups)])
                       (for/fold ([g g]) ([k (in-list keys)]) (hash-remove g k))))))
    (define rebuilt-opt (sgd (parameters net) #:lr 0.1))
    (void (one-cycle-lr rebuilt-opt #:max-lr 0.5 #:total-steps 12))
    (check-exn blames-this-test?
               (lambda () (load-optimizer-state! rebuilt-opt net (without "initial_lr"))))
    (check-exn blames-this-test?
               (lambda () (load-optimizer-state! rebuilt-opt net (without "min_lr"))))
    (load-optimizer-state! rebuilt-opt net (without "max_lr" "min_lr")))

  (test-case "#623: a refused group's bounds are named, with the group, in the violation"
    (define net (Linear 2 1))
    (define (two-groups)
      (match-define (list w b) (parameters net))
      (sgd (list (param-group (list w)) (param-group (list b) #:lr 0.3)) #:lr 0.1))
    (define opt (two-groups))
    (void (one-cycle-lr opt #:max-lr 0.1 #:total-steps 10))
    (define saved (optimizer-state-dict opt net))
    (define (second-without key)
      (hash-update saved "param_groups"
                   (match-lambda [(list first second) (list first (hash-remove second key))])))
    (for ([key (in-list '("initial_lr" "min_lr" "max_lr"))]
          [why (in-list '("group 1: max_lr and min_lr need initial_lr" "group 1: max_lr needs min_lr"
                          "group 1: min_lr needs max_lr"))])
      (check-exn (contract-violation? (blamed "scheduler-state-test") (regexp (regexp-quote why)))
                 (lambda () (load-optimizer-state! (two-groups) net (second-without key)))
                 why))
    (define both-without
      (hash-update saved "param_groups"
                   (lambda (groups) (map (lambda (g) (hash-remove g "initial_lr")) groups))))
    (check-exn (contract-violation?
                (blamed "scheduler-state-test")
                (regexp (regexp-quote (string-append "group 0: max_lr and min_lr need initial_lr; "
                                                     "group 1: max_lr and min_lr need initial_lr"))))
               (lambda () (load-optimizer-state! (two-groups) net both-without))))

  (test-case "#623: a group loaded without its bounds takes the rebuilt schedule's at the next step"
    (define net (Linear 2 1))
    (define (cycle o max-lr total) (one-cycle-lr o #:max-lr max-lr #:total-steps total))
    (define (bounds o)
      (for/list ([grp (in-list (hash-ref (optimizer-state-dict o net) "param_groups"))])
        (map (lambda (k) (hash-ref grp k #f)) '("initial_lr" "max_lr" "min_lr"))))
    (define opt (sgd (parameters net) #:lr 0.1))
    (define s (cycle opt 0.1 10))
    (void (rates s 4))
    (define old-form
      (hash-update (optimizer-state-dict opt net) "param_groups"
                   (lambda (groups)
                     (map (lambda (g) (~> g (hash-remove "max_lr") (hash-remove "min_lr")))
                          groups))))
    (define rebuilt-opt (sgd (parameters net) #:lr 0.1))
    (define rebuilt (cycle rebuilt-opt 0.5 12))
    (load-optimizer-state! rebuilt-opt net old-form)
    (load-scheduler-state! rebuilt (scheduler-state-dict s))
    (check-equal? (bounds rebuilt-opt) '((0.004 #f #f)) "before the step")
    (void (rates rebuilt 1))
    (check-equal? (bounds rebuilt-opt) (list (list (/ 0.5 25.0) 0.5 (/ 0.5 25.0 1e4))))
    (define resumed-opt (sgd (parameters net) #:lr 0.1))
    (define resumed (cycle resumed-opt 0.9 10))
    (load-optimizer-state! resumed-opt net (optimizer-state-dict rebuilt-opt net))
    (load-scheduler-state! resumed (scheduler-state-dict rebuilt))
    (check-equal? (rates resumed 4) (rates rebuilt 4)))

  (test-case "#623: bounds missing from a state are the last one-cycle's, as in the unbroken run"
    (define net (Linear 2 1))
    (define (old-form o)
      (hash-update (optimizer-state-dict o net) "param_groups"
                   (lambda (groups)
                     (map (lambda (g) (~> g (hash-remove "max_lr") (hash-remove "min_lr")))
                          groups))))
    (define (two-cycles o)
      (list (one-cycle-lr o #:max-lr 0.1 #:total-steps 10)
            (one-cycle-lr o #:max-lr 0.5 #:total-steps 10)))
    (for ([kind (in-list `(("chained" ,(lambda (o) (chained-scheduler (two-cycles o))))
                           ("sequential"
                            ,(lambda (o) (sequential-lr o (two-cycles o) #:milestones '(5))))))])
      (match-define (list name make) kind)
      (define opt (sgd (parameters net) #:lr 0.1))
      (define s (make opt))
      (void (rates s 3))
      (define rebuilt-opt (sgd (parameters net) #:lr 0.1))
      (define rebuilt (make rebuilt-opt))
      (load-optimizer-state! rebuilt-opt net (old-form opt))
      (load-scheduler-state! rebuilt (scheduler-state-dict s))
      (check-equal? (rates rebuilt 3) (rates s 3) name)))

  (test-case "#623: a loaded one-cycle state overrides the rebuilt total-steps and pct-start"
    (define net (Linear 2 1))
    (define opt (sgd (parameters net) #:lr 0.1))
    (define s (one-cycle-lr opt #:max-lr 0.1 #:total-steps 10))
    (void (rates s 5))
    (define rebuilt-opt (sgd (parameters net) #:lr 0.1))
    (define rebuilt (one-cycle-lr rebuilt-opt #:max-lr 0.1 #:total-steps 12 #:pct-start 0.5))
    (load-optimizer-state! rebuilt-opt net (optimizer-state-dict opt net))
    (load-scheduler-state! rebuilt (scheduler-state-dict s))
    (check-equal? (rates rebuilt 5) (rates s 5))
    (check-exn #rx"stepped past the cycle" (lambda () (step! rebuilt))))

  (test-case "#623: one-cycle's total_steps is refused by another schedule"
    (define (fresh make) (~> (Linear 2 1) parameters (sgd #:lr 0.1) make))
    (define cycling (scheduler-state-dict (fresh (lambda (o) (one-cycle-lr o #:max-lr 0.1
                                                                          #:total-steps 5)))))
    (define s (fresh (lambda (o) (lambda-lr o (lambda (t) (expt 0.9 t))))))
    (check-exn #rx"total_steps" (lambda () (load-scheduler-state! s cycling)))
    (check-exn blames-this-test?
               (lambda () (load-scheduler-state! s (hash-remove cycling "_schedule_phases")))))

  (test-case "T3-L12: a warm-restarts T_cur that is not an exact count blames the caller"
    (define s (~> (Linear 2 1) parameters (sgd #:lr 0.1) (cosine-annealing-warm-restarts #:t-0 3)))
    (void (rates s 2))
    (define state (scheduler-state-dict s))
    (for ([t-cur (in-list '(1.5 2.0 -1))])
      (check-exn blames-this-test?
                 (lambda () (load-scheduler-state! s (hash-set state "T_cur" t-cur)))
                 (format "T_cur ~a" t-cur))
      (check-equal? (scheduler-state-dict s) state (format "T_cur ~a: unchanged" t-cur)))))
