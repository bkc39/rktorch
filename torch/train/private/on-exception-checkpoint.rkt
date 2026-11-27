#lang racket/base

(require (only-in racket/match match)
         (only-in "../../foreign/raw/fault.rkt" native-faulted)
         (only-in "../checkpoint.rkt" save-checkpoint!)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "types.rkt" callback-property prop:callback))

(provide exception-checkpoint
         exception-checkpoint-last-candidates
         exception-checkpoint?)

(struct exception-checkpoint (path [failed? #:mutable])
  #:property prop:callback
  (callback-property 'checkpoint 'on-exception-checkpoint
                     #:hook-ref (lambda (_cb name)
                                  (match name
                                    ['setup (lambda (cb _r _stage)
                                              (set-exception-checkpoint-failed?! cb #f))]
                                    ['on-exception save-on-exception!]
                                    ['teardown remove-on-success!]
                                    [_ #f]))
                     #:state-key (lambda (_cb) "OnExceptionCheckpoint")))

(define (save-on-exception! cb r _e)
  (set-exception-checkpoint-failed?! cb #t)
  (match (native-faulted)
    [#f (save-checkpoint! r (exception-checkpoint-path cb))]
    [doing
     (warn-train!
      (format (string-append "on-exception-checkpoint: the native library is disabled since it"
                             " faulted while ~a, so no checkpoint is written to ~a")
              doing (exception-checkpoint-path cb)))]))

(define (remove-on-success! cb _r _stage)
  (define path (exception-checkpoint-path cb))
  (when (and (not (exception-checkpoint-failed? cb)) (file-exists? path))
    (delete-file path)))

(define (exception-checkpoint-last-candidates cb)
  (define path (exception-checkpoint-path cb))
  (if (file-exists? path) (list path) '()))
