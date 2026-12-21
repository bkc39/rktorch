#lang racket/base

(require (only-in racket/contract/base
                  -> ->i any any/c flat-named-contract flat-rec-contract list/c listof
                  or/c)
         (only-in racket/list append*)
         (only-in racket/match match)
         (only-in "../../nn/optim.rkt" optimizer?)
         (only-in "../../nn/scheduler.rkt" scheduler-optimizer-of scheduler?)
         (only-in "../../private/contract.rkt" define/contract-out)
         (only-in "../logging.rkt" loss/c)
         (only-in "../run.rkt" state-key/c)
         (only-in "types.rkt"
                  callback? make-scheduler-config scheduler-config-scheduler
                  scheduler-config?)
         (only-in "value.rkt" checkpoint-value?))

(provide captured-arguments
         checked-hparam
         checked-hparams!
         formal-name
         init-capture-kept
         init-capture-shapes
         readable-arguments)

(define (optimizer-only? v)
  (and (optimizer? v) (not (scheduler? v))))

(define (scheduler-of v)
  (cond
    [(scheduler-config? v) (scheduler-config-scheduler v)]
    [(scheduler? v) v]
    [else #f]))

(define ((optimizer-values? automatic?) vs)
  (define optimizers (filter optimizer-only? vs))
  (define schedulers (filter values (map scheduler-of vs)))
  (and (andmap (lambda (v) (or (optimizer? v) (scheduler-config? v))) vs)
       (if automatic? (= 1 (length optimizers)) (pair? optimizers))
       (for/and ([s (in-list schedulers)])
         (and (memq (scheduler-optimizer-of s) optimizers) #t))))

(define (optimizer-values/c automatic?)
  (flat-named-contract
   (if automatic?
       '(one-optimizer-and-its-schedulers/c)
       '(optimizers-and-their-schedulers/c))
   (optimizer-values? automatic?)))

(define (as-config v)
  (if (scheduler-config? v) v (make-scheduler-config v 'epoch 1)))

(define/contract-out (configured-optimizers automatic? vs)
  (->i ([automatic? boolean?] [vs (automatic?) (optimizer-values/c automatic?)])
       any)
  (values (filter optimizer-only? vs)
          (map as-config (filter scheduler-of vs))))

(define step-result/c
  (flat-named-contract
   'training-step-result/c
   (or/c (list/c #f) (list/c loss/c) (list/c loss/c any/c))))

(define/contract-out (training-step-result vs)
  (->i ([vs step-result/c]) any)
  (match vs
    [(list loss) (values loss #f)]
    [(list loss extra) (values loss extra)]))

(define callbacks/c
  (flat-rec-contract callbacks/c (or/c callback? (listof callbacks/c))))

(define (flatten-callbacks v)
  (if (callback? v) (list v) (append* (map flatten-callbacks v))))

(define/contract-out (configured-callbacks vs)
  (->i ([vs (listof callbacks/c)]) [result any/c])
  (flatten-callbacks vs))

(define (checked-hparam who name v)
  (unless (real? v)
    (raise-arguments-error who "an hparam must hold a real" "hparam" name "value" v))
  v)

(define (checked-hparams! who names vals)
  (for ([name (in-list names)] [v (in-list vals)])
    (checked-hparam who name v)))

(define (readable? v)
  (or (real? v) (string? v) (symbol? v) (boolean? v)
      (and (list? v) (andmap readable? v))))

(struct init-capture (shapes kept))

(define (formal-name shape)
  (match shape
    [(list _ name) name]
    [(list 'keyword _ name) name]))

(define (captured-arguments shapes vals)
  (init-capture shapes
                (for/hasheq ([shape (in-list shapes)]
                             [v (in-list vals)]
                             #:when (checkpoint-value? v))
                  (values (formal-name shape) v))))

(define (readable-arguments captured)
  (for/hasheq ([(name v) (in-hash (init-capture-kept captured))] #:when (readable? v))
    (values name v)))

(define/contract-out (checked-state-key key)
  (->i ([key state-key/c]) [result any/c])
  key)

(define/contract-out (checked-last-checkpoints paths)
  (-> (listof path-string?) any)
  (for/list ([p (in-list paths)])
    (if (path? p) (path->string p) p)))

(define/contract-out (checked-best-checkpoint path)
  (-> (or/c #f path-string?) any)
  path)

