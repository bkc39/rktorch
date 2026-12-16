#lang racket/base

(require (only-in racket/list take)
         (only-in racket/match == match)
         (only-in racket/math exact-truncate)
         (only-in threading ~>)
         (only-in "../run.rkt" run-metric)
         (only-in "checkpoint-names.rkt" checkpoint-name)
         (only-in "state.rkt" run-ckpt-path run-epoch run-global-step))

(provide absent
         candidate
         complete-directory
         free-path
         nonempty
         remove-checkpoint!)

(define absent (string->uninterned-symbol "absent"))

(define (nonempty p) (and (not (equal? p "")) p))

(define (counter r name run-count)
  (match (run-metric r name #:default #f)
    [(? real? v) (exact-truncate v)]
    [_ (run-count r)]))

(define (candidate r name)
  (match name
    ['epoch (counter r 'epoch run-epoch)]
    ['step (counter r 'step run-global-step)]
    [_ (match (run-metric r name #:default absent)
         [(? real? v) (real->double-flonum v)]
         [_ absent])]))

(define (checkpoint-path r dir template version #:auto-insert? auto-insert?)
  (define name
    (checkpoint-name (or template "{epoch}-{step}")
                     (lambda (field)
                       (match (candidate r (string->symbol field))
                         [(== absent) 0]
                         [v v]))
                     #:auto-insert? auto-insert?))
  (path->string
   (build-path dir (string-append name (if version (format "-v~a" version) "") ".ckpt"))))

(define (free-path r dir template kept
                   #:taken taken #:auto-insert? auto-insert? #:version-counter? counter?)
  (define (path-of version) (checkpoint-path r dir template version #:auto-insert? auto-insert?))
  (define unversioned (path-of #f))
  (if counter?
      (let loop ([path unversioned] [version 1])
        (if (or (equal? path taken) (and (file-exists? path) (not (equal? path kept))))
            (loop (path-of version) (add1 version))
            path))
      unversioned))

(define (complete p)
  (~> p path->complete-path simplify-path path->string))

(define (complete-directory p)
  (define text (complete p))
  (if (equal? text "/") text (regexp-replace #rx"/+$" text "")))

(define (removable? r dir previous current)
  (define dir-parts (explode-path dir))
  (define parts (explode-path (complete previous)))
  (and (not (equal? previous current))
       (not (and (run-ckpt-path r) (equal? (complete previous) (complete (run-ckpt-path r)))))
       (< (length dir-parts) (length parts))
       (equal? dir-parts (take parts (length dir-parts)))))

(define (remove-checkpoint! r dir previous current)
  (when (and (nonempty previous) (removable? r dir previous current) (file-exists? previous))
    (delete-file previous)))
