#lang racket/base

(require (only-in racket/list append-map argmax remove-duplicates)
         (only-in racket/match match)
         (only-in "../checkpoint-callbacks.rkt" model-checkpoint-best-model-path model-checkpoint?)
         (only-in (submod "../checkpoint-callbacks.rkt" private) model-checkpoint-last-candidates)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "on-exception-checkpoint.rkt"
                  on-exception-checkpoint-last-candidates on-exception-checkpoint?)
         (only-in "resume.rkt" checkpoint-source)
         (only-in "saved-tree.rkt" source-path)
         (only-in "state.rkt" set-run-ckpt-path! set-run-restoring?!))

(provide entry-checkpoint)

(define (best-path callbacks who)
  (match (filter model-checkpoint? callbacks)
    ['() (raise-arguments-error
          who "#:ckpt-path 'best is set, but no model-checkpoint callback is configured")]
    [(list cb)
     (match (model-checkpoint-best-model-path cb)
       [#f (raise-arguments-error
            who (string-append "#:ckpt-path 'best is set, but the model-checkpoint has not saved"
                               " a best checkpoint"))]
       [path path])]
    [cbs (raise-arguments-error
          who "#:ckpt-path 'best is ambiguous with several model-checkpoint callbacks"
          "model-checkpoints" (length cbs))]))

(define (last-candidates cb)
  (match cb
    [(? model-checkpoint?) (model-checkpoint-last-candidates cb)]
    [(? on-exception-checkpoint?) (on-exception-checkpoint-last-candidates cb)]
    [_ '()]))

(define (modified p)
  (define stat (file-or-directory-stat p))
  (hash-ref stat 'modify-time-nanoseconds))

(define (last-path callbacks who)
  (match (sort (remove-duplicates (append-map last-candidates callbacks)) string<?)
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
