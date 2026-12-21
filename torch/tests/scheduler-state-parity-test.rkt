#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in "../nn.rkt"
                    Linear chained-scheduler cosine-annealing-lr cosine-annealing-warm-restarts
                    exponential-lr lambda-lr learning-rate linear-lr load-optimizer-state!
                    load-scheduler-state! multi-step-lr one-cycle-lr optimizer-state-dict
                    param-group parameters scheduler-state-dict sequential-lr sgd step! step-lr)
           (only-in "private/optim-oracle.rkt" call-with-optim-oracle oracle-json))

  (define kinds
    `(("step" ,(lambda (o) (step-lr o #:step-size 2 #:gamma 0.5)))
      ("multi-step" ,(lambda (o) (multi-step-lr o #:milestones '(2 4) #:gamma 0.5)))
      ("exponential" ,(lambda (o) (exponential-lr o #:gamma 0.9)))
      ("cosine" ,(lambda (o) (cosine-annealing-lr o #:t-max 5 #:eta-min 0.001)))
      ("linear" ,(lambda (o) (linear-lr o #:start-factor 0.5 #:total-iters 4)))
      ("one-cycle" ,(lambda (o) (one-cycle-lr o #:max-lr 0.1 #:total-steps 10)))
      ("lambda" ,(lambda (o) (lambda-lr o (lambda (t) (expt 0.95 t)))))
      ("chained" ,(lambda (o) (chained-scheduler (list (step-lr o #:step-size 2 #:gamma 0.5)
                                                       (exponential-lr o #:gamma 0.9)))))
      ("sequential" ,(lambda (o) (sequential-lr o (list (linear-lr o #:start-factor 0.5
                                                                   #:total-iters 2)
                                                        (cosine-annealing-lr o #:t-max 5))
                                                #:milestones '(2))))
      ("warm-restarts" ,(lambda (o) (cosine-annealing-warm-restarts o #:t-0 3 #:t-mult 2)))))

  (define (keys-with-a-step-count torch)
    (define keys (map symbol->string (hash-keys torch)))
    (sort (if (member "last_epoch" keys) keys (cons "last_epoch" keys)) string<?))

  (define (check-state label ours torch)
    (check-equal? (sort (hash-keys ours) string<?) (keys-with-a-step-count torch)
                  (format "~a: the keys" label))
    (for ([(key v) (in-hash torch)] #:when (hash-has-key? ours (symbol->string key)))
      (define name (symbol->string key))
      (define mine (hash-ref ours name))
      (define where (format "~a: ~a" label name))
      (when (list? v)
        (check-equal? (length mine) (length v) (format "~a's length" where)))
      (cond
        [(equal? name "last_epoch") (check-equal? mine v where)]
        [(equal? name "_schedulers")
         (for ([o (in-list mine)] [t (in-list v)] [i (in-naturals)])
           (check-state (format "~a[~a]" where i) o t))]
        [(equal? name "_schedule_phases")
         (check-equal? mine
                       (for/list ([phase (in-list v)])
                         (for/hash ([(k x) (in-hash phase)]) (values (symbol->string k) x)))
                       where)]
        [(list? v) (for ([a (in-list mine)] [b (in-list v)]) (check-= a b 1e-12 where))]
        [else (check-= mine v 1e-12 where)])))

  (define (cycle o max-lr total)
    (one-cycle-lr o #:max-lr max-lr #:total-steps total))

  (define (cycle-optimizer net groups)
    (match groups
      [1 (sgd (parameters net) #:lr 0.1 #:momentum 0.9)]
      [2 (match-define (list w b) (parameters net))
         (sgd (list (param-group (list w)) (param-group (list b) #:lr 0.3))
              #:lr 0.1
              #:momentum 0.9)]))

  (define resumes
    `(("one-cycle-resume" 1 ,cycle)
      ("one-cycle-resume-groups" 2 ,cycle)
      ("one-cycle-resume-sequential" 1
       ,(lambda (o m n)
          (sequential-lr o (list (linear-lr o #:start-factor 0.5 #:total-iters 2) (cycle o m n))
                         #:milestones '(3))))
      ("one-cycle-resume-chained" 1
       ,(lambda (o m n) (chained-scheduler (list (cycle o m n) (exponential-lr o #:gamma 0.9)))))))

  (call-with-optim-oracle
   'scheduler-state-parity-test
   (lambda (dir)
     (test-case "T3-L30: scheduler state after each step equals torch's state_dict"
       (for ([kind (in-list kinds)])
         (match-define (list name make) kind)
         (define opt (sgd (parameters (Linear 3 2)) #:lr 0.1 #:momentum 0.9))
         (define s (make opt))
         (for ([torch (in-list (hash-ref (oracle-json dir name) 'states))] [t (in-naturals)])
           (unless (zero? t) (step! s))
           (check-state (format "~a, step ~a" name t) (scheduler-state-dict s) torch))))

     (test-case "#623: a one-cycle rebuilt with other arguments and loaded follows the saved cycle"
       (for ([resume (in-list resumes)])
         (match-define (list name groups make) resume)
         (define torch (oracle-json dir name))
         (define saved-at (hash-ref torch 'saved_at))
         (define net (Linear 3 2))
         (define opt (cycle-optimizer net groups))
         (define s (make opt 0.1 10))
         (for ([_ (in-range saved-at)]) (step! s))
         (define rebuilt-opt (cycle-optimizer net groups))
         (define rebuilt (make rebuilt-opt 0.5 12))
         (load-optimizer-state! rebuilt-opt net (optimizer-state-dict opt net))
         (load-scheduler-state! rebuilt (scheduler-state-dict s))
         (for ([rates (in-list (hash-ref torch 'rates))] [t (in-naturals (add1 saved-at))])
           (step! rebuilt)
           (check-equal? (for/list ([g (in-range groups)]) (learning-rate rebuilt-opt #:group g))
                         rates
                         (format "~a, step ~a" name t)))
         (check-true (hash-ref torch 'past_end_raises) (format "~a: torch raises past it" name))
         (check-exn #rx"stepped past the cycle" (lambda () (step! rebuilt)) name))))))
