#lang racket/base

(require (only-in racket/list filter-not)
         (only-in racket/match == match match-define))

(provide in-top-k?
         ranked
         put
         without)

(define (better mode)
  (if (eq? mode 'min) < >))

(define (first-extreme entries better?)
  (match-define (cons head more) entries)
  (for/fold ([pick head]) ([e (in-list more)])
    (match-define (list (cons _ best) (cons _ score)) (list pick e))
    (if (better? score best) e pick)))

(define (put entries path score)
  (if (assoc path entries)
      (for/list ([e (in-list entries)])
        (match e
          [(cons (== path) _) (cons path score)]
          [_ e]))
      (append entries (list (cons path score)))))

(define (without entries path)
  (filter-not (lambda (e) (match e [(cons (== path) _) #t] [_ #f])) entries))

(define (in-top-k? entries current #:k k #:mode mode #:kth kth-path)
  (cond
    [(= -1 k) #t]
    [(< (length entries) k) #t]
    [else
     (match-define (cons _ kth) (assoc kth-path entries))
     ((better mode) current kth)]))

(define (ranked entries #:k k #:mode mode)
  (values (and (= k (length entries))
               (first-extreme entries (better (if (eq? mode 'min) 'max 'min))))
          (first-extreme entries (better mode))))
