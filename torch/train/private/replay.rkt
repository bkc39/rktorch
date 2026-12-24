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
                  count-ended-window! resume-as! run-batches-drawn run-book run-device
                  run-eval-batches run-loaders set-run-accumulate! set-run-batches-drawn!
                  set-run-epoch-start-rng! set-run-train-batch-index!
                  set-run-window-eval-batches! with-unbroken-change))

(provide counting-draws
         drain-steps!
         move-to-batch!
         note-epoch-start!
         note-validation-start!
         replay-saved-batches!
         restore-epoch-start!)

(define (live-bundle r)
  (rng-bundle (run-device r) #:loaders (run-loaders r)))

(define (note-epoch-start! r)
  (set-run-epoch-start-rng! r (live-bundle r)))

(define (loader-at? r i)
  (= (run-batches-drawn r) i))

(define (bundle-before r i)
  (and (loader-at? r i) (live-bundle r)))

(define (move-to-batch! r i #:window-start? window-start?)
  (with-unbroken-change batch-moving r
    (count-ended-window! r)
    (set-run-train-batch-index! r i)
    (when window-start?
      (set-run-window-eval-batches! r (run-eval-batches r))
      (resume-as! r "window-start")))
  (when window-start?
    (resume-as! r "window-start" (bundle-before r i))))

(define (note-validation-start! r i)
  (resume-as! r "batch-end" (bundle-before r (add1 i))))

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

(define (counting-draws r batch)
  (set-run-batches-drawn! r 0)
  (define (drawn! k)
    (set-run-batches-drawn! r (add1 k)))
  (if (~> r run-loaders (hash-ref "train") dataloader-workers zero?)
      (lambda (k)
        (drawn! k)
        (batch k))
      (lambda (k)
        (begin0 (batch k)
                (drawn! k)))))

(define (replay-saved-batches! r point batch)
  (match-define (struct* resume-point ([path path] [drawn drawn] [next next] [rng rng])) point)
  (define kept (make-hasheqv))
  (for ([k (in-range drawn)])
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
