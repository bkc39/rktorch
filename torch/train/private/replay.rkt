#lang racket/base

(require (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in (submod "../../data/loader.rkt" private) dataloader-workers)
         (only-in "book.rkt" read-steps!)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "mid-epoch-tree.rkt" resume-point window-end?)
         (only-in "path-noted.rkt" with-path-noted)
         (only-in "restore.rkt" restore-rng-bundle! rng-bundle)
         (only-in "state.rkt"
                  run-book run-device run-loaders set-run-accumulate! set-run-epoch-start-rng!))

(provide drain-steps!
         note-epoch-start!
         replay-saved-batches!
         restore-epoch-start!)

(define (note-epoch-start! r)
  (set-run-epoch-start-rng! r (rng-bundle (run-device r) #:loaders (run-loaders r))))

(define (restore-bundle! r path bundle)
  (with-path-noted path
    (restore-rng-bundle! bundle (run-device r) #:loaders (run-loaders r))))

(define (warn-mid-window! point)
  (match-define (struct* resume-point ([path path] [batch i] [accumulate a] [skip-window? skip?]))
    point)
  (~> (string-append "fit: the checkpoint ~a was saved after batch ~a, inside a"
                     " gradient-accumulation window of ~a batches; the window's gradients are not"
                     " in the file"
                     (if skip?
                         (string-append "; it takes no step, as skip-step! asked, but a hook that"
                                        " reads gradients in it sees only its remaining batches'")
                         (string-append ", so it steps on the gradients of its remaining batches"
                                        " and the resume is not exact")))
      (format path i a)
      warn-train!))

(define (restore-epoch-start! r point)
  (match-define (struct* resume-point ([path path] [phase phase] [batch i] [accumulate a]
                                       [batch-count n] [epoch-start start]))
    point)
  (set-run-accumulate! r a)
  (set-run-epoch-start-rng! r start)
  (unless (or (equal? phase "window-start") (window-end? i a n))
    (warn-mid-window! point))
  (restore-bundle! r path start))

(define (last-drawn-batch r point)
  (match-define (struct* resume-point ([batch i] [fetched? fetched?] [next next])) point)
  (define in-process? (~> r run-loaders (hash-ref "train") dataloader-workers zero?))
  ;; a #:workers loader draws for a batch once it is received, the in-process
  ;; one before building it, so only a failed fetch from workers drew nothing
  (if (or fetched? in-process?) i (max (sub1 i) (sub1 next))))

(define (replay-saved-batches! r point batch)
  (match-define (struct* resume-point ([path path] [next next] [rng rng])) point)
  (define kept (make-hasheqv))
  (for ([k (in-range (add1 (last-drawn-batch r point)))])
    (define drawn (batch k))
    (when (>= k next)
      (hash-set! kept k drawn)))
  (restore-bundle! r path rng)
  (lambda (k)
    (match (hash-ref kept k #f)
      [#f (batch k)]
      [drawn
       (hash-remove! kept k)
       drawn])))

(define (drain-steps! r)
  (~> (run-book r) (read-steps! 'train) void))
