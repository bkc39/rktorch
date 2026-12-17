#lang racket/base

(require (only-in racket/match match)
         (only-in (submod "../../data/loader.rkt" private) dataloader-workers)
         (only-in "../../foreign.rkt" cpu-device)
         (only-in "../../foreign/generator.rkt" generator-device)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "mid-epoch-tree.rkt" epoch-start-rng-keys)
         (only-in "restore.rkt" generator-accepts? loader-generator)
         (only-in "saved-tree.rkt" fit-loop tree-ref))

(provide check-loader-generators!
         check-mid-epoch-loader!)

(define (check-mid-epoch-loader! path tree train train-count)
  (match (fit-loop tree)
    [(hash-table ("batch_index" _))
     #:when (positive? (dataloader-workers train))
     (raise-arguments-error
      'fit (string-append "a mid-epoch checkpoint resumes by replaying the epoch's batches up to"
                          " the saved one, which a loader with #:workers cannot do yet; resume"
                          " with #:workers 0 or from an epoch-end checkpoint")
      "#:workers" (dataloader-workers train)
      "path" path)]
    [(hash-table ("batch_index" _) ("num_training_batches" saved))
     #:when (not (equal? saved train-count))
     (raise-arguments-error
      'fit (string-append "the mid-epoch checkpoint was saved with another number of training"
                          " batches per epoch, so its batch cannot be found again")
      "saved batches" saved
      "batches now" train-count
      "path" path)]
    [_ (void)]))

(define ((saved-loader-state? loader) v)
  (define device
    (match (loader-generator loader)
      [#f (cpu-device)]
      [g (generator-device g)]))
  (or (not v) ((generator-accepts? device) v)))

(define (warn-loader-disagreement! path saved name loader)
  (define live? (and (loader-generator loader) #t))
  (define held? (and saved (hash-ref saved name #f) #t))
  (unless (eq? live? held?)
    (warn-train!
     (if live?
         (format (string-append "fit: the ~a loader draws from its own #:generator, whose state"
                                " the checkpoint ~a does not hold, so the resume is not exact")
                 name path)
         (format (string-append "fit: the checkpoint ~a holds the state of the ~a loader's own"
                                " #:generator, and this fit's ~a loader has none, so the resume"
                                " is not exact")
                 path name name)))))

(define (check-loader-generators! check! path tree loaders)
  (when (hash-has-key? tree "optimizer_states")
    (for ([keys (in-list (cons '("rng") (epoch-start-rng-keys tree)))])
      (check! (append keys '("loaders")) (lambda (v) (or (not v) (hash? v))))
      (for ([(name loader) (in-hash loaders)])
        (check! (append keys (list "loaders" name)) (saved-loader-state? loader))))
    (for ([(name loader) (in-hash loaders)]
          #:when loader)
      (warn-loader-disagreement! path (tree-ref tree '("rng" "loaders")) name loader))))
