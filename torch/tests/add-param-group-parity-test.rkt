#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" backward! cat manual-seed! randn relu reshape tensor->list zeros)
           (only-in "../nn.rkt"
                    Linear Parameter adam adamw add-param-group! cosine-annealing-lr
                    define-field* define-forward define-layer load-optimizer-state!
                    load-scheduler-state! mse-loss multi-step-lr optimizer-state-dict
                    param-group param-group-set! parameters rmsprop scheduler-state-dict
                    sequential-lr sgd step! zero-grads!)
           (only-in "private/joining-groups.rkt"
                    chained cosine-of cycle-of exponential-of lambda-of linear-of load-without!
                    mode-keywords rates-of restarts-of schedule-then-join schedule-together
                    sequential step-and-exponential step-of)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/trainer-kit.rkt" apply-keywords))

  (define-layer (mlp-twin)
    (define-field* [fc1 (Linear 4 8)]
                   [fc2 (Linear 8 2)])
    (define-forward (x) (~> x fc1 relu fc2)))

  (define configs
    `((sgd_momentum ,sgd ((#:lr . 0.1) (#:momentum . 0.9)) ((#:weight-decay . 0.1))
                    (loop foreach fused))
      (adam ,adam ((#:lr . 0.02) (#:weight-decay . 0.01)) ((#:beta1 . 0.8) (#:beta2 . 0.99))
            (loop foreach fused))
      (adamw ,adamw ((#:lr . 0.05)) ((#:lr . 2e-3)) (loop foreach fused))
      (rmsprop ,rmsprop ((#:lr . 0.01) (#:momentum . 0.5)) ((#:alpha . 0.9)) (loop foreach))))

  (define (trained make options group-options mode)
    (manual-seed! 0)
    (define net (mlp-twin))
    (define xs (randn 16 4))
    (define ys (randn 16 2))
    (match-define (list w1 b1 w2 b2) (parameters net))
    (define opt (apply-keywords make (append options (mode-keywords mode)) (list w1 b1)))
    (define everything (sgd (parameters net) #:lr 0.0))
    (for ([n (in-range 1 6)])
      (zero-grads! everything)
      (~> (net xs) (mse-loss ys) backward!)
      (step! opt)
      (when (= n 2)
        (param-group-set! opt 0 'lr 0.003)
        (param-group-set! opt 0 'weight-decay 0.2)
        (add-param-group! opt (apply-keywords param-group group-options (list w2 b2)))))
    (tensor->list (cat (for/list ([p (in-list (parameters net))]) (reshape p -1)))))

  (define schedulers
    (hasheq 'step step-of
            'multi_step (lambda (o) (multi-step-lr o #:milestones '(3 5) #:gamma 0.5))
            'exponential exponential-of
            'linear linear-of
            'cosine cosine-of
            'cosine_past_t_max (lambda (o) (cosine-annealing-lr o #:t-max 4))
            'lambda lambda-of
            'warm_restarts restarts-of
            'one_cycle cycle-of
            'chained (chained step-of exponential-of)
            'chained_lambda (chained step-of lambda-of)
            'sequential_crossed (sequential 1 linear-of cosine-of)
            'sequential_step (sequential 4 linear-of step-of)
            'sequential_restarts (sequential 4 step-of restarts-of)
            'sequential_one_cycle (sequential 4 step-of cycle-of)))

  (define (stepped-rates opt schedule steps #:after [after! void])
    (define (stepped)
      (with-handlers ([exn:fail:contract? (lambda (_) "raises")])
        (step! schedule)
        (rates-of opt)))
    (let walk ([n 1])
      (match (and (<= n steps) (stepped))
        [#f '()]
        ["raises" '("raises")]
        [row (after! n) (cons row (walk (add1 n)))])))

  (define (rates make)
    (define opt (sgd (list (Parameter (zeros 1))) #:lr 1.0))
    (define (join! n)
      (when (= n 2)
        (add-param-group! opt (param-group (list (Parameter (zeros 2))) #:lr 0.5))))
    (stepped-rates opt (make opt) 10 #:after join!))

  (define sources (hasheq 'joined schedule-then-join 'declared schedule-together))

  (define (resumed make source rebuild after optimizer?)
    (define-values (net opt schedule) ((hash-ref sources source) make 2))
    (define reached (stepped-rates opt schedule after))
    (define-values (twin-net twin-opt twin) ((hash-ref sources rebuild) make))
    (cond
      [(member "raises" reached) reached]
      [else
       (when optimizer?
         (load-optimizer-state! twin-opt twin-net (optimizer-state-dict opt net)))
       (load-scheduler-state! twin (scheduler-state-dict schedule))
       (stepped-rates twin-opt twin 4)]))

  (define (sequence-rates opt schedules)
    (with-handlers ([exn:fail:contract? (lambda (_) '("raises"))])
      (stepped-rates opt (sequential-lr opt schedules #:milestones '(3)) 4)))

  (define (late-sequential later!)
    (define-values (_net opt schedules) (schedule-then-join step-and-exponential))
    (later! opt)
    (sequence-rates opt schedules))

  (define (forgotten-sequential)
    (define-values (net opt schedules) (schedule-together step-and-exponential))
    (load-without! opt net "initial_lr")
    (sequence-rates opt schedules))

  (define (late-cycle)
    (define-values (_net opt early) (schedule-then-join cycle-of))
    (void (cycle-of opt))
    (stepped-rates opt early 12))

  (define (check-close got want relative absolute label)
    (check-true (<= (abs (- got want)) (max absolute (* relative (abs want))))
                (format "~a: ~a, torch ~a" label got want)))

  (define (check-rates name got want)
    (check-equal? (length got) (length want) (format "~a: steps taken" name))
    (for ([ours (in-list got)] [theirs (in-list want)] [n (in-naturals 1)])
      (define label (format "~a after step ~a" name n))
      (cond
        [(and (list? ours) (list? theirs))
         (check-equal? (length ours) (length theirs) label)
         (for ([a (in-list ours)] [b (in-list theirs)])
           (check-close a b 1e-12 1e-15 label))]
        [else (check-equal? ours theirs label)])))

  (cond
    [(not (python-torch-available?))
     (displayln "[add-param-group-parity-test] skipped: python3 `torch` not available")]
    [else
     (define oracle (python-check "add_param_group.py"))
     (test-case "A1: five steps with a group joining after step 2"
       (for* ([c (in-list configs)]
              #:do [(match-define (list name make options group-options modes) c)]
              [mode (in-list modes)])
         (define label (format "~a, ~a" name mode))
         (define got (trained make options group-options mode))
         (define want (~> oracle (hash-ref 'trained) (hash-ref name) (hash-ref mode)))
         (check-equal? (length got) (length want) label)
         (for ([a (in-list got)] [b (in-list want)] [i (in-naturals)])
           (check-close a b 1e-6 1e-7 (format "~a: parameter ~a" label i)))))
     (test-case "A2: every scheduler's rates after a group joins, or a raise"
       (define want (hash-ref oracle 'rates))
       (check-equal? (sort (hash-keys schedulers) symbol<?) (sort (hash-keys want) symbol<?))
       (for ([(name make) (in-hash schedulers)])
         (check-rates name (rates make) (hash-ref want name))))
     (test-case "A4: a schedule's state across builds, its groups joined or declared"
       (define cases (hash-ref oracle 'resumed))
       (check-equal? (length cases) (* (hash-count schedulers) 2 2 3 2))
       (for ([c (in-list cases)])
         (match-define (hash* ['name name] ['source source] ['rebuild rebuild] ['after after]
                              ['optimizer optimizer?] ['rates want])
           c)
         (define make (hash-ref schedulers (string->symbol name)))
         (define got
           (resumed make (string->symbol source) (string->symbol rebuild) after optimizer?))
         (check-rates (list name source rebuild after optimizer?) got want)))
     (test-case "A2: a sequence of schedules a group joined after"
       (check-rates "nothing built since" (late-sequential void) (hash-ref oracle 'late_sequential))
       (check-rates "a schedule built since" (late-sequential exponential-of)
                    (hash-ref oracle 'known_sequential)))
     (test-case "A2: a state without initial_lr starts a sequence here, where torch raises"
       (check-equal? (hash-ref oracle 'forgotten_sequential) '("raises"))
       (check-rates "initial_lr forgotten" (forgotten-sequential)
                    (hash-ref oracle 'declared_sequential)))
     (test-case "A2: a later one-cycle gives a joined group its cycle"
       (check-rates "one-cycle" (late-cycle) (hash-ref oracle 'late_cycle)))]))
