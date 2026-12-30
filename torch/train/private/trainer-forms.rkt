#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre
                              ...+ expr id syntax-parse)
                     (only-in "hooks.rkt" hook-log hook-named))
         (only-in racket/stxparam define-syntax-parameter syntax-parameterize)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../logging.rkt" run-log!))

(module+ expansion
  (provide callback-reader
           with-any-hook-context
           with-hook-context
           (for-syntax hook-log!)))

(begin-for-syntax
  (define (outside-definer stx)
    (raise-syntax-error
     #f "only allowed directly inside define-trainer or define-callback" stx))

  (define (outside-hook stx)
    (raise-syntax-error
     #f "only allowed inside a trainer or callback hook body" stx))

  (define ((hook-log! run-id) stx)
    (syntax-parse stx
      [(_ arg ...) #`(run-log! #,run-id arg ...)]
      [_:id
       #`(make-keyword-procedure
          (lambda (kws kw-args . rest)
            (keyword-apply run-log! kws kw-args #,run-id rest)))]))

  (define ((cannot-log hook) stx)
    (raise-syntax-error 'log! (format "~a cannot log" hook) stx)))

(define-syntax-parse-rule (define-body-forms name:id ...)
  (begin (provide name ...) (define-syntax name outside-definer) ...))

(define-syntax-parse-rule (define-hook-parameters name:id ...)
  (begin (provide name ...) (define-syntax-parameter name outside-hook) ...))

(define-body-forms
  define-best-checkpoint define-callbacks define-hook define-hparams
  define-init define-last-checkpoints define-optimizers define-predict-step define-reader
  define-state-key define-test-step define-training-step define-validation-step)

(define-hook-parameters log! run)

(define (callback-reader who expected instance? read)
  (procedure-rename (lambda (v)
                      (unless (instance? v)
                        (raise-argument-error who (symbol->string expected) v))
                      (read v))
                    who))

(define-syntax (with-hook-context stx)
  (syntax-parse stx
    [(_ hook:id r:id body:expr ...+)
     #:with log-transformer
     (if (hook-log (hook-named (syntax-e #'hook)))
         #'(hook-log! (quote-syntax r))
         #'(cannot-log 'hook))
     #'(syntax-parameterize ([run (make-rename-transformer (quote-syntax r))]
                             [log! log-transformer])
         body ...)]))

(define-syntax-parse-rule (with-any-hook-context r:id body:expr)
  (syntax-parameterize ([run (make-rename-transformer (quote-syntax r))]
                        [log! (hook-log! (quote-syntax r))])
    body))
