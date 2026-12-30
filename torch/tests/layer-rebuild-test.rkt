#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "../nn.rkt")

  (struct Knot ([children #:mutable])
    #:methods gen:layer
    [(define (layer-forward _self . _inputs) #f)
     (define (layer-named-children self) (Knot-children self))])

  (define-layer (Tapped body)
    (define-field body)
    (define first-layer (child-ref body "0"))
    (define-forward (x) (list first-layer (first-layer x))))

  (define-layer (Tying)
    (define-field embedding (Linear 2 2 #:bias? #f))
    (define weight (~> embedding parameters car))
    (define-forward () weight))

  (define (tapped) (~> (Linear 1 1) (Sequential relu) Tapped))

  (test-case "L6: layer-rebuild calls the callback once per registered child"
    (define asked '())
    (define rebuilt
      (layer-rebuild (tapped)
                     (lambda (name _child)
                       (set! asked (cons name asked))
                       (Sequential (Linear 1 1)))
                     values))
    (check-equal? asked '("body"))
    (check-eq? (car (rebuilt (ones 1 1))) (~> rebuilt (child-ref "body") (child-ref "0"))))

  (test-case "L6: after a recursive swap the forward uses only registered parameters"
    (define-layer (Lora base)
      (define-field* [kept base] [delta (Parameter (zeros 1))])
      (define-forward (x) (+ (kept x) delta)))
    (define kind (object-name (Linear 1 1)))
    (define (swap _name child)
      (if (eq? (object-name child) kind)
          (Lora child)
          (layer-rebuild child swap values)))
    (define rebuilt (layer-rebuild (tapped) swap values))
    (match-define (list used _) (rebuilt (ones 1 1)))
    (check-eq? used (~> rebuilt (child-ref "body") (child-ref "0")))
    (check-equal? (length (parameters used)) 3)
    (for ([p (in-parameters used)])
      (check-not-false (memq p (parameters rebuilt)))))

  (test-case "L6: a tied weight follows its replaced child, and raises when it has no such name"
    (define ((replaced-by child) m)
      (layer-rebuild m (lambda (_name _child) child) values))
    (define rebuilt ((replaced-by (Linear 2 2 #:bias? #f)) (Tying)))
    (check-eq? (rebuilt) (~> rebuilt parameters car))
    (check-exn #rx"^Tying: .*\n  variable: 'weight\n  name: \"embedding.weight\""
               (lambda () ((replaced-by (Sequential (Linear 2 2))) (Tying))))
    (check-exn #rx"^Tapped: .*\n  variable: 'first-layer\n  name: \"body.0\""
               (lambda () ((replaced-by (Linear 1 1)) (tapped)))))

  (test-case "L6: a tied weight with one name left keeps it"
    (define-layer (Twice shared)
      (define-field* [first-net (Sequential shared)] [second-net (Sequential shared)])
      (define weight (~> shared parameters car))
      (define-forward () weight))
    (define (swap name _child)
      (if (string=? name "first-net") (Linear 1 1) (Sequential (Linear 1 1))))
    (define m (Twice (Linear 1 1)))
    (define rebuilt (layer-rebuild m swap values))
    (check-eq? (rebuilt) (~> rebuilt (child-ref "second-net") parameters car)))

  (test-case "L6: a search for a captured layer ends when the children form a cycle"
    (define net (Linear 1 1))
    (define knot (Knot '()))
    (set-Knot-children! knot (list (cons "self" knot) (cons "net" net)))
    (define-layer (Around knot held)
      (define-field knot)
      (define-forward () held))
    (define rebuilt (layer-rebuild (Around knot net) (lambda (_name child) child) values))
    (check-eq? (rebuilt) net)))
