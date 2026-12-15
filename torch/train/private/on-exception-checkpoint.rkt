#lang racket/base

(require (only-in racket/contract/base ->* and/c not/c)
         (only-in racket/match match)
         (only-in threading ~>)
         (only-in "../../foreign/raw/fault.rkt" native-faulted)
         (only-in "../../private/contract.rkt" define/contract-out)
         (only-in "../checkpoint.rkt" save-checkpoint!)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "state.rkt" run-ckpt-path run-restoring?)
         (only-in "types.rkt" callback-property callback? prop:callback))

(provide on-exception-checkpoint-last-candidates
         on-exception-checkpoint?)

(struct on-exception-checkpoint (path [failed? #:mutable])
  #:constructor-name make-on-exception-checkpoint
  #:omit-define-syntaxes
  #:property prop:callback
  (callback-property 'checkpoint 'on-exception-checkpoint
                     #:hook-ref (lambda (_cb name)
                                  (match name
                                    ['setup (lambda (cb _r _stage)
                                              (set-on-exception-checkpoint-failed?! cb #f))]
                                    ['on-exception save-on-exception!]
                                    ['teardown remove-on-success!]
                                    [_ #f]))
                     #:state-key (lambda (_cb) "OnExceptionCheckpoint")))

(define (save-on-exception! cb r _e)
  (set-on-exception-checkpoint-failed?! cb #t)
  (define path (on-exception-checkpoint-path cb))
  (match (native-faulted)
    [#f
     #:when (run-restoring? r)
     (warn-train!
      (format (string-append "on-exception-checkpoint: the run failed before ~a was fully"
                             " restored, so no checkpoint is written to ~a")
              (run-ckpt-path r) path))]
    [#f (save-checkpoint! r path)]
    [doing
     (warn-train!
      (format (string-append "on-exception-checkpoint: the native library is disabled since it"
                             " faulted while ~a, so no checkpoint is written to ~a")
              doing path))]))

(define (remove-on-success! cb _r _stage)
  (define path (on-exception-checkpoint-path cb))
  (when (and (not (on-exception-checkpoint-failed? cb)) (file-exists? path))
    (delete-file path)))

(define (on-exception-checkpoint-last-candidates cb)
  (define path (on-exception-checkpoint-path cb))
  (if (file-exists? path) (list path) '()))

(define/contract-out (on-exception-checkpoint #:dirpath dirpath ;; noqa
                                              #:filename [filename "on_exception"])
  (->* (#:dirpath path-string?) (#:filename (and/c string? (not/c ""))) callback?)
  (~> (build-path dirpath (string-append filename ".ckpt"))
      path->string
      (make-on-exception-checkpoint #f)))
