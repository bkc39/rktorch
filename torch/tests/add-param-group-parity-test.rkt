#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" backward! cat manual-seed! randn relu reshape tensor->list zeros)
           (only-in "../nn.rkt"
                    Linear Parameter adam adamw add-param-group! chained-scheduler
                    cosine-annealing-lr cosine-annealing-warm-restarts define-layer exponential-lr
                    lambda-lr learning-rate linear-lr mse-loss multi-step-lr one-cycle-lr
                    param-group param-group-count param-group-set! parameters rmsprop
                    sequential-lr sgd step! step-lr zero-grads!)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/trainer-kit.rkt" apply-keywords))

  (define-layer mlp-twin (fc1 fc2)
    #:init ()
    (set! fc1 (Linear 4 8))
    (set! fc2 (Linear 8 2))
    #:forward (x)
    (~> x fc1 relu fc2))

  (define (mode-keywords mode)
    (match mode
      ['loop '((#:foreach? . #f))]
      ['foreach '((#:foreach? . #t))]
      ['fused '((#:fused? . #t))]))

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

  (define (step-of o) (step-lr o #:step-size 2 #:gamma 0.5))
  (define (exponential-of o) (exponential-lr o #:gamma 0.5))
  (define (linear-of o) (linear-lr o #:start-factor 0.1 #:total-iters 6))
  (define (cosine-of o) (cosine-annealing-lr o #:t-max 12 #:eta-min 0.01))
  (define (lambda-of o) (lambda-lr o (lambda (t) (expt 0.5 t))))
  (define (restarts-of o) (cosine-annealing-warm-restarts o #:t-0 3))
  (define (cycle-of o) (one-cycle-lr o #:max-lr 1.0 #:total-steps 12))

  (define ((chained . makes) o)
    (chained-scheduler (map (lambda (make) (make o)) makes)))

  (define ((sequential milestone . makes) o)
    (sequential-lr o (map (lambda (make) (make o)) makes) #:milestones (list milestone)))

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

  (define (rates-of opt)
    (for/list ([i (in-range (param-group-count opt))])
      (learning-rate opt #:group i)))

  (define (rates make)
    (define opt (sgd (list (Parameter (zeros 1))) #:lr 1.0))
    (define schedule (make opt))
    (define (stepped n)
      (step! schedule)
      (define row (rates-of opt))
      (when (= n 2)
        (add-param-group! opt (param-group (list (Parameter (zeros 2))) #:lr 0.5)))
      row)
    (let walk ([n 1])
      (define row
        (with-handlers ([exn:fail:contract? (lambda (_) "raises")])
          (stepped n)))
      (cond
        [(equal? row "raises") '("raises")]
        [(= n 10) (list row)]
        [else (cons row (walk (add1 n)))])))

  (define (late-sequential)
    (define opt (sgd (list (Parameter (zeros 1))) #:lr 1.0))
    (define schedules (list (step-of opt) (exponential-of opt)))
    (add-param-group! opt (param-group (list (Parameter (zeros 2))) #:lr 0.5))
    (with-handlers ([exn:fail:contract? (lambda (_) "raises")])
      (sequential-lr opt schedules #:milestones '(2))
      "builds"))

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
     (test-case "A2: a sequence of schedules a group joined after"
       (check-equal? (late-sequential) (hash-ref oracle 'late_sequential)))]))
