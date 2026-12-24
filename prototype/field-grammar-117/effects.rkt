#lang racket/base
;; Owner's two points, 2026-12-22: a grouped define-field*, and side effects in the constructor body.
(require rackunit racket/port (for-syntax racket/base syntax/parse)
 torch
 (except-in torch/nn define-layer)
 torch/data/loader
 torch/train
 (rename-in "single-site.rkt" [define-layer2 define-layer/1] [define-forward2 fwd]))

;; define-field* is the grouped spelling: each clause becomes one define-field, in order.
(define-syntax (define-layer stx)
  (syntax-parse stx
    [(_ header form ...)
     #:with (flat ...)
     (apply append
            (for/list ([f (in-list (syntax->list #'(form ...)))])
              (syntax-parse f #:datum-literals (define-field*)
                [(define-field* [i:id e:expr] ...+) (syntax->list #'((define-field i e) ...))]
                [other (list #'other)])))
     #'(define-layer/1 header flat ...)]))

(define-layer (Noisy width #:debug? [debug? #f])
  (printf "1 building Noisy, width ~a\n" width)
  (unless (even? width) (raise-argument-error 'Noisy "even?" width))
  (define-field* [up (Linear width (* 2 width))]
                 [down (Linear (* 2 width) width)])
  (printf "2 up has ~a parameters\n" (length (parameters up)))
  (define-field norm (LayerNorm width))
  (when debug? (printf "3 debug: ~a\n" (map car (named-parameters norm))))
  (fwd (x) (norm (down (relu (up x))))))

;; effects run once per construction, in the order written, between the fields
(define out (with-output-to-string (lambda () (Noisy 4 #:debug? #t))))
(check-equal? out "1 building Noisy, width 4\n2 up has 2 parameters\n3 debug: (weight bias)\n")
(define quiet (with-output-to-string (lambda () (Noisy 4))))
(check-equal? quiet "1 building Noisy, width 4\n2 up has 2 parameters\n")

(define n (with-output-to-string (lambda () (void))))
(define layer (parameterize ([current-output-port (open-output-nowhere)]) (Noisy 4)))
(check-equal? (map car (state-dict layer))
              '("up.weight" "up.bias" "down.weight" "down.bias" "norm.weight" "norm.bias"))
(check-equal? (shape (layer (ones 3 4))) '(3 4))

;; a check that raises stops construction
(check-exn #rx"even\\?" (lambda () (parameterize ([current-output-port (open-output-nowhere)]) (Noisy 3))))

;; does a copy re-run the constructor's effects?
(define copy-output (with-output-to-string (lambda () (layer-copy layer))))
(printf "layer-copy printed: ~s\n" copy-output)

;; later clauses of define-field* see earlier ones
(define-layer (Tied width)
  (define-field* [a (Linear width width)]
                 [count (length (parameters a))])
  (fwd (x) count))
(check-equal? ((Tied 2) 0) 2)

;; grouped and one-at-a-time spellings give the same layer
(define-layer (Split width)
  (define-field up (Linear width (* 2 width)))
  (define-field down (Linear (* 2 width) width))
  (fwd (x) (down (up x))))
(define-layer (Grouped width)
  (define-field* [up (Linear width (* 2 width))]
                 [down (Linear (* 2 width) width)])
  (fwd (x) (down (up x))))
(manual-seed! 3) (define s (Split 4))
(manual-seed! 3) (define g (Grouped 4))
(check-equal? (map car (state-dict s)) (map car (state-dict g)))
(check-equal? (map (compose1 tensor->list cdr) (state-dict s)) (map (compose1 tensor->list cdr) (state-dict g)))
(check-equal? (tensor->list (s (ones 1 4))) (tensor->list (g (ones 1 4))))

(display out)
(displayln "effects done")
