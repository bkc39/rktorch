#lang racket/base

(require (only-in racket/match match match-define)
         (only-in "../../nn.rkt"
                  Linear Sequential add-param-group! chained-scheduler cosine-annealing-lr
                  cosine-annealing-warm-restarts exponential-lr lambda-lr learning-rate linear-lr
                  load-optimizer-state! one-cycle-lr optimizer-state-dict param-group
                  param-group-count parameters sequential-lr sgd step! step-lr))

(provide chained
         cosine-of
         cycle-of
         exponential-of
         fresh-net
         halves
         lambda-of
         linear-of
         load-without!
         mode-keywords
         rates-of
         restarts-of
         schedule-then-join
         schedule-together
         sequential
         step-and-exponential
         step-of)

(define (fresh-net) (Sequential (Linear 4 8) (Linear 8 2)))

(define (halves net)
  (match-define (list w1 b1 w2 b2) (parameters net))
  (values (list w1 b1) (list w2 b2)))

(define (mode-keywords mode)
  (match mode
    ['loop '((#:foreach? . #f))]
    ['foreach '((#:foreach? . #t))]
    ['fused '((#:fused? . #t))]))

(define (rates-of opt)
  (for/list ([i (in-range (param-group-count opt))])
    (learning-rate opt #:group i)))

(define (step-of o) (step-lr o #:step-size 2 #:gamma 0.5))
(define (exponential-of o) (exponential-lr o #:gamma 0.5))
(define (linear-of o) (linear-lr o #:start-factor 0.1 #:total-iters 6))
(define (cosine-of o) (cosine-annealing-lr o #:t-max 12 #:eta-min 0.01))
(define (lambda-of o) (lambda-lr o (lambda (t) (expt 0.5 t))))
(define (restarts-of o) (cosine-annealing-warm-restarts o #:t-0 3))
(define (cycle-of o) (one-cycle-lr o #:max-lr 1.0 #:total-steps 12))

(define (step-and-exponential o) (list (step-of o) (exponential-of o)))

(define ((chained . makes) o)
  (chained-scheduler (map (lambda (make) (make o)) makes)))

(define ((sequential milestone . makes) o)
  (sequential-lr o (map (lambda (make) (make o)) makes) #:milestones (list milestone)))

(define (schedule-then-join make [steps 0])
  (define net (fresh-net))
  (define-values (front back) (halves net))
  (define opt (sgd front #:lr 1.0))
  (define schedule (make opt))
  (for ([_ (in-range steps)]) (step! schedule))
  (add-param-group! opt (param-group back #:lr 0.5))
  (values net opt schedule))

(define (schedule-together make [steps 0])
  (define net (fresh-net))
  (define-values (front back) (halves net))
  (define opt (sgd (list (param-group front) (param-group back #:lr 0.5)) #:lr 1.0))
  (define schedule (make opt))
  (for ([_ (in-range steps)]) (step! schedule))
  (values net opt schedule))

(define (load-without! opt net . keys)
  (define (without h) (for/fold ([h h]) ([key (in-list keys)]) (hash-remove h key)))
  (define state (optimizer-state-dict opt net))
  (load-optimizer-state! opt net
                         (hash-update state "param_groups" (lambda (gs) (map without gs)))))
