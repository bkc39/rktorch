#lang racket/base

(require (only-in racket/dict in-dict)
         (only-in racket/match match)
         (only-in racket/string string-replace)
         (only-in threading ~>)
         (only-in "../../nn/optim.rkt" adam? adamw? optimizer-root rmsprop? sgd?)
         (only-in "state.rkt" run-optimizers run-scheduler-configs)
         (only-in "types.rkt" scheduler-config-interval scheduler-config-scheduler))

(provide (struct-out named-optimizer)
         named-optimizers
         struct-name)

(struct named-optimizer (name optimizer interval))

(define (class-name opt)
  (cond
    [(sgd? opt) "SGD"]
    [(adamw? opt) "AdamW"]
    [(adam? opt) "Adam"]
    [(rmsprop? opt) "RMSprop"]
    [else (struct-name opt)]))

(define (struct-name v)
  (~> (struct->vector v) (vector-ref 0) symbol->string (string-replace "struct:" "")))

(define (scheduled-optimizers r)
  (for/list ([c (in-list (run-scheduler-configs r))])
    (cons (optimizer-root (scheduler-config-scheduler c)) (scheduler-config-interval c))))

(define (named-optimizers r)
  (define scheduled (scheduled-optimizers r))
  (define unscheduled
    (for*/list ([opt (in-list (run-optimizers r))]
                [root (in-value (optimizer-root opt))]
                #:unless (assq root scheduled))
      (cons root #f)))
  (for/fold ([named '()] [seen (hash)] #:result (reverse named))
            ([(opt interval) (in-dict (append scheduled unscheduled))])
    (define class (class-name opt))
    (define name
      (match (hash-ref seen class 0)
        [0 class]
        [n (format "~a-~a" class n)]))
    (values (cons (named-optimizer name opt interval) named)
            (hash-update seen class add1 0))))
