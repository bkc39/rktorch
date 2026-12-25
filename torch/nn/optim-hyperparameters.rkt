#lang racket/base

(require (only-in racket/contract/base -> ->i >=/c listof or/c unsupplied-arg?)
         (only-in racket/list check-duplicates)
         (only-in racket/match match)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "optim-groups.rkt"
                  store-add! store-groups store-owns? store-ref store-set! store-set-all!)
         (only-in "optim.rkt"
                  group-index? has-hyperparameter? hyperparameter-keys hyperparameter-value/c
                  lr-optimizer/c optimizer-store optimizer?)
         (only-in "param-group.rkt" hyperparameter-key/c param-group?)
         (only-in (submod "param-group.rkt" private)
                  floating-group? groups-keys-within? groups-setting-holds?
                  param-group-tensors))

(define/contract-out (optimizer-param-groups opt) ;; noqa
  (-> optimizer? (listof param-group?))
  (store-groups (optimizer-store opt)))

(define/contract-out (param-group-ref opt i key) ;; noqa
  (->i ([opt optimizer?] [i exact-nonnegative-integer?] [key hyperparameter-key/c])
       #:pre/name (opt i) "the optimizer has no parameter group with this index"
       (group-index? opt i)
       #:pre/name (opt key) "this optimizer has no such hyperparameter"
       (has-hyperparameter? opt key)
       [_ (or/c real? boolean?)])
  (store-ref (optimizer-store opt) i key))

(define/contract-out (param-group-set! opt i key v) ;; noqa
  (->i ([opt optimizer?] [i exact-nonnegative-integer?] [key hyperparameter-key/c]
        [v (opt key) (hyperparameter-value/c opt key)])
       #:pre/name (opt i) "the optimizer has no parameter group with this index"
       (group-index? opt i)
       #:pre/name (opt key) "this optimizer has no such hyperparameter"
       (has-hyperparameter? opt key)
       [_ void?])
  (store-set! (optimizer-store opt) i key v))

(define/contract-out (learning-rate opt #:group [group 0]) ;; noqa
  (->i ([opt lr-optimizer/c]) (#:group [group exact-nonnegative-integer?])
       #:pre/name (opt group) "the optimizer has no parameter group with this index"
       (or (unsupplied-arg? group) (group-index? opt group))
       [_ real?])
  (store-ref (optimizer-store opt) group 'lr))

(define/contract-out (set-learning-rate! opt lr #:group [group #f]) ;; noqa
  (->i ([opt lr-optimizer/c] [lr (>=/c 0)])
       (#:group [group (or/c #f exact-nonnegative-integer?)])
       #:pre/name (opt group) "the optimizer has no parameter group with this index"
       (match (supplied-or group)
         [#f #t]
         [i (group-index? opt i)])
       [_ void?])
  (if group
      (store-set! (optimizer-store opt) group 'lr lr)
      (store-set-all! (optimizer-store opt) 'lr lr)))

(define (shares-parameter? opt group)
  (define st (optimizer-store opt))
  (for/or ([p (in-list (param-group-tensors group))])
    (store-owns? st p)))

(define/contract-out (add-param-group! opt group) ;; noqa
  (->i ([opt lr-optimizer/c] [group param-group?])
       #:pre/name (opt group) "a parameter is already in one of the optimizer's groups"
       (not (shares-parameter? opt group))
       #:pre/name (group) "a parameter appears twice in the group"
       (not (check-duplicates (param-group-tensors group) eq?))
       #:pre/name (group) "the group has a parameter that is not floating-point"
       (floating-group? group)
       #:pre/name (opt group) "the group sets a hyperparameter this optimizer does not have"
       (groups-keys-within? (list group) (hyperparameter-keys opt))
       #:pre/name (opt group) "a parameter group's eps is negative"
       (groups-setting-holds? (list group) 'eps (hyperparameter-value/c opt 'eps))
       [_ void?])
  (store-add! (optimizer-store opt) group))
