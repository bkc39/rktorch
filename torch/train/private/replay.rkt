#lang racket/base

(require (only-in racket/match match-define struct*)
         (only-in threading ~>)
         (only-in "book.rkt" read-steps!)
         (only-in "dispatch.rkt" warn-train!)
         (only-in "mid-epoch-tree.rkt" resume-point)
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

(define (mid-window? point)
  (match-define (struct* resume-point ([phase phase] [batch i] [accumulate a] [batch-count n]))
    point)
  (not (or (equal? phase "exception")
           (= i (sub1 n))
           (~> (add1 i) (modulo a) zero?))))

(define (warn-mid-window! point)
  (match-define (struct* resume-point ([path path] [batch i] [accumulate a])) point)
  (~> (string-append "fit: the checkpoint ~a was saved after batch ~a, inside a"
                     " gradient-accumulation window of ~a batches; the window's gradients are not"
                     " in the file, so it steps on the gradients of its remaining batches and the"
                     " resume is not exact")
      (format path i a)
      warn-train!))

(define (restore-epoch-start! r point)
  (match-define (struct* resume-point ([path path] [accumulate a] [epoch-start start])) point)
  (set-run-accumulate! r a)
  (set-run-epoch-start-rng! r start)
  (when (mid-window? point)
    (warn-mid-window! point))
  (restore-bundle! r path start))

(define (replay-saved-batches! r point batch)
  (match-define (struct* resume-point ([path path] [next next] [rng rng])) point)
  (for ([k (in-range next)])
    (void (batch k)))
  (restore-bundle! r path rng))

(define (drain-steps! r)
  (~> (run-book r) (read-steps! 'train) void))
