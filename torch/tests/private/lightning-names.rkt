#lang racket/base

(require (only-in racket/file file->value)
         (only-in racket/list append* filter-map last partition)
         (only-in racket/match match match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-replace)
         (only-in "../../train/private/hooks.rkt" log-rule))

(provide expected-events
         expected-logged-steps
         fixture
         lightning->rktorch
         log-permissions
         teardown-after-exception)

(define-runtime-path fixture-path "../lightning-hooks.rktd")

(define fixture (file->value fixture-path))

(define unsupported-hooks
  '(transfer_batch_to_device configure_model configure_sharded_model
    prepare_data optimizer_step optimizer_zero_grad backward
    configure_gradient_clipping clip_gradients lr_scheduler_step forward))

(define (unsupported-hook? name)
  (or (memq name unsupported-hooks)
      (regexp-match? #rx"^on_(validation|test|predict)_model_|_dataloader$"
                     (symbol->string name))))

(define (hyphenated name)
  (match name
    ['load_state_dict 'load-state!]
    [_ (string->symbol (string-replace (symbol->string name) "_" "-"))]))

(define markers (hasheq 'zero_grad '(trainer zero-grad)))

(define (lightning->rktorch name)
  (match (regexp-match #rx"^Callback[.](.*)$" (symbol->string name))
    [(list _ hook) (and (not (unsupported-hook? (string->symbol hook)))
                        (list 'callback (hyphenated (string->symbol hook))))]
    [#f (and (not (unsupported-hook? name))
             (not (hash-has-key? markers name))
             (list 'trainer (hyphenated name)))]))

(define (teardown-after-exception events)
  (match (last events)
    [(list 'callback 'on-exception epoch step _ lr)
     (append events
             (list (list 'callback 'teardown epoch step #f lr)
                   (list 'trainer 'teardown epoch step #f lr)))]
    [_ events]))

(define (zero-grads-run-hooks events)
  (append*
   (for/list ([e (in-list events)])
     (match e
       [(list 'trainer 'zero-grad epoch step _ lr)
        (list (list 'callback 'on-before-zero-grad epoch step #f lr)
              (list 'trainer 'on-before-zero-grad epoch step #f lr))]
       [_ (list e)]))))

(define (epoch-counted-after-restore events)
  (for/fold ([phase 'before] [out '()] #:result (reverse out))
            ([e (in-list events)])
    (define next
      (match e
        [(list 'trainer 'on-fit-start _ ...) 'restored]
        [(list 'callback 'on-train-start _ ...) 'started]
        [_ phase]))
    (values next
            (cons (match e
                    [(list source hook epoch rest ...)
                     #:when (and (eq? phase 'restored) (eq? next 'restored))
                     (list* source hook (add1 epoch) rest)]
                    [_ e])
                  out))))

(define (callback-states-left-unloaded events)
  (define-values (loads others)
    (partition (match-lambda
                 [(list 'callback 'load-state! _ ...) #t]
                 [_ #f])
               events))
  (when (null? loads)
    (error 'expected-events "Lightning's evaluation no longer loads the callbacks' states"))
  others)

(define deviations
  (hasheq 'exception teardown-after-exception
          'manual zero-grads-run-hooks
          'save-resume epoch-counted-after-restore
          'test-ckpt callback-states-left-unloaded
          'validate-ckpt callback-states-left-unloaded))

(define (expected-events scenario)
  (define events
    (filter-map (lambda (e)
                  (match e
                    [(list name epoch step batch lr)
                     (define mapped (hash-ref markers name (lambda () (lightning->rktorch name))))
                     (and mapped (append mapped (list epoch step batch lr)))]))
                (hash-ref (hash-ref fixture 'scenarios) scenario)))
  ((hash-ref deviations scenario (lambda () values)) events))

(define (expected-logged-steps scenario)
  (map (match-lambda
         [(list step keys) (list step (sort (map hyphenated keys) symbol<?))])
       (hash-ref (hash-ref fixture 'logged-steps) scenario)))

(define (log-permissions)
  (for/hasheq ([(name opts) (in-hash (hash-ref fixture 'log-permissions))]
               #:unless (unsupported-hook? name))
    (match (lightning->rktorch name)
      [(list _ hook) (values hook (and opts (apply log-rule opts)))])))
