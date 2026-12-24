#lang racket/base

(module+ main
  (require (only-in racket/match match)
           (only-in racket/string string-replace)
           (only-in torch manual-seed!)
           (only-in torch/nn save-state!)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/train lambda-callback)
           (only-in "frozen-files.rkt" write-frozen!)
           (only-in "pre-117-models.rkt"
                    Observed callbacks-path fit-and-save! fit-saved host-independent-directory
                    layer-path loss-saver numbered! observed-rows saved-layers saved-trainer
                    saving-at-end stateful-callbacks trainer-path))

  (define (relocated v dir)
    (let walk ([v v])
      (match v
        [(? string?) (string-replace v dir host-independent-directory)]
        [(? hash?) (for/hash ([(k x) (in-hash v)]) (values (walk k) (walk x)))]
        [(cons a d) (cons (walk a) (walk d))]
        [_ v])))

  (define (write-files!)
    (save-state! (numbered! (saved-layers)) layer-path)
    (with-temporary-directory (dir #:template "pre-117-~a")
      (define relocating
        (lambda-callback
         #:on-save-checkpoint
         (lambda (_r tree)
           (hash-update! tree "callbacks"
                         (lambda (states) (relocated states (path->string dir)))))))
      (define callbacks (list (loss-saver dir) relocating (saving-at-end trainer-path)))
      (void (fit-saved (saved-trainer) callbacks #:epochs 1)))
    (manual-seed! 0)
    (fit-and-save! (Observed) (observed-rows) callbacks-path #:callbacks (stateful-callbacks)))

  (write-frozen! "write-pre-117-files" (list layer-path trainer-path callbacks-path)
                 write-files!))
