#lang racket/base

(module+ main
  (require (only-in racket/match match)
           (only-in racket/string string-replace)
           (only-in "../../nn.rkt" save-state!)
           (only-in "../../private/util.rkt" with-temporary-directory)
           (only-in "../../train.rkt" lambda-callback save-checkpoint!)
           (only-in "frozen-files.rkt" write-frozen!)
           (only-in "pre-117-models.rkt"
                    fit-saved host-independent-directory layer-path loss-saver numbered!
                    saved-layers saved-trainer trainer-path))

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
      (define saving
        (lambda-callback
         #:on-save-checkpoint
         (lambda (_r tree)
           (hash-update! tree "callbacks"
                         (lambda (states) (relocated states (path->string dir)))))
         #:on-train-end
         (lambda (r) (save-checkpoint! r trainer-path))))
      (void (fit-saved (saved-trainer) (list (loss-saver dir) saving) #:epochs 1))))

  (write-frozen! "write-pre-117-files" (list layer-path trainer-path) write-files!))
