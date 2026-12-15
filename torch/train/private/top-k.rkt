#lang racket/base

(require (only-in racket/list argmax argmin filter-not)
         (only-in racket/match == match match-define match-lambda))

(provide in-top-k?
         ranked
         put
         without)

(define (better mode)
  (if (eq? mode 'min) < >))

(define (opposite mode)
  (if (eq? mode 'min) 'max 'min))

(define (extreme entries mode)
  ((if (eq? mode 'min) argmin argmax) cdr entries))

(define (put entries path score)
  (if (assoc path entries)
      (for/list ([e (in-list entries)])
        (match e
          [(cons (== path) _) (cons path score)]
          [_ e]))
      (append entries (list (cons path score)))))

(define (without entries path)
  (filter-not (match-lambda [(cons (== path) _) #t] [_ #f]) entries))

(define (in-top-k? entries current #:k k #:mode mode #:kth kth-path)
  (cond
    [(= -1 k) #t]
    [(< (length entries) k) #t]
    [else
     (match-define (cons _ kth) (assoc kth-path entries))
     ((better mode) current kth)]))

(define (ranked entries #:k k #:mode mode)
  (values (and (= k (length entries)) (extreme entries (opposite mode)))
          (extreme entries mode)))
