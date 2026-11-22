#lang racket/base

(require (only-in racket/list append-map argmax remove-duplicates)
         (only-in racket/match match)
         (only-in "../checkpoint-callbacks.rkt" model-checkpoint?)
         (only-in (submod "../checkpoint-callbacks.rkt" private)
                  last-candidates model-checkpoint-best)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "resume.rkt" checkpoint-source source-path)
         (only-in "state.rkt" run-callbacks set-run-ckpt-path!))

(provide entry-checkpoint)

(define (best-path r who)
  (match (filter model-checkpoint? (run-callbacks r))
    ['() (raise-arguments-error
          who "#:ckpt-path 'best is set, but no model-checkpoint callback is configured")]
    [(list cb)
     (match (model-checkpoint-best cb)
       ["" (raise-arguments-error
            who (string-append "#:ckpt-path 'best is set, but the model-checkpoint has not saved"
                               " a best checkpoint"))]
       [path path])]
    [cbs (raise-arguments-error
          who "#:ckpt-path 'best is ambiguous with several model-checkpoint callbacks"
          "model-checkpoints" (length cbs))]))

(define (modified p)
  (define stat (file-or-directory-stat p))
  (hash-ref stat 'modify-time-nanoseconds))

(define (last-path r who)
  (match (sort (remove-duplicates (append-map last-candidates (run-callbacks r))) string<?)
    ['()
     (warn-train! (format (string-append "~a: #:ckpt-path 'last is set, but there is no last"
                                         " checkpoint available, so none is loaded; hint:"
                                         " (model-checkpoint ... #:save-last #t)")
                          who))
     #f]
    [paths (argmax modified paths)]))

(define (remove-duplicates ps)
  (for/fold ([seen '()] #:result (reverse seen)) ([p (in-list ps)])
    (if (member p seen) seen (cons p seen))))

(define (entry-checkpoint r who checkpoint)
  (define source
    (match checkpoint
      ['best (checkpoint-source who (best-path r who))]
      ['last (match (last-path r who)
               [#f #f]
               [path (checkpoint-source who path)])]
      [_ checkpoint]))
  (when source
    (set-run-ckpt-path! r (source-path source)))
  source)
