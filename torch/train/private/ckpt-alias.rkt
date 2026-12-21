#lang racket/base

(require (only-in racket/list append-map argmax remove-duplicates)
         (only-in racket/match match)
         (only-in threading ~>)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "resume.rkt" checkpoint-source)
         (only-in "saved-tree.rkt" source-path)
         (only-in "state.rkt" set-run-ckpt-path! set-run-restoring?!)
         (only-in "types.rkt" callback-best-offer callback-last-offer callback-name))

(provide entry-checkpoint)

(define (best-path callbacks who)
  (match (filter callback-best-offer callbacks)
    ['() (raise-arguments-error
          who (string-append "#:ckpt-path 'best is set, but no model-checkpoint callback is"
                             " configured, nor another callback with define-best-checkpoint"))]
    [(list cb)
     (match ((callback-best-offer cb) cb)
       [#f (raise-arguments-error
            who (format (string-append "#:ckpt-path 'best is set, but the ~a callback has not saved"
                                       " a best checkpoint")
                        (callback-name cb)))]
       [path path])]
    [cbs (raise-arguments-error
          who "#:ckpt-path 'best is ambiguous with several callbacks that offer a best checkpoint"
          "callbacks" (map callback-name cbs))]))

(define (last-candidates cb)
  (match (callback-last-offer cb)
    [#f '()]
    [offer (offer cb)]))

(define (modified p)
  (define stat (file-or-directory-stat p))
  (hash-ref stat 'modify-time-nanoseconds))

(define (last-path callbacks who)
  (match (~> (append-map last-candidates callbacks)
             (map build-path _)
             remove-duplicates
             (filter file-exists? _)
             (sort bytes<? #:key path->bytes))
    ['()
     (warn-train! (format (string-append "~a: #:ckpt-path 'last is set, but there is no last"
                                         " checkpoint available, so none is loaded; hint:"
                                         " (model-checkpoint ... #:save-last #t)")
                          who))
     #f]
    [paths (argmax modified paths)]))

(define (entry-checkpoint r who checkpoint callbacks)
  (define source
    (match checkpoint
      ['best (checkpoint-source who (best-path callbacks who))]
      ['last (match (last-path callbacks who)
               [#f #f]
               [path (checkpoint-source who path)])]
      [_ checkpoint]))
  (when source
    (set-run-ckpt-path! r (source-path source))
    (set-run-restoring?! r #t))
  source)
