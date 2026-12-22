#lang racket/base

(module+ test
  (require (only-in racket/list take)
           (only-in racket/match match* match-define)
           rackunit
           (only-in "private/layer-keys.rkt"
                    constructor-signature record-case recorded-cases recorded-signatures
                    signature-constructor)
           (only-in "private/record-layer-keys.rkt" cases constructors))

  (define element-tolerance 1e-6)

  (define (tensor-header entry) (take entry 3))

  (define (check-seeded-values rebuilt recorded)
    (match* (rebuilt recorded)
      [((list name shape _ first-values sum last-values order-sum)
        (list _ _ _ recorded-first-values (? flonum? recorded-sum) recorded-last-values
              recorded-order-sum))
       (define count (apply * shape))
       (check-within first-values recorded-first-values element-tolerance name)
       (check-within last-values recorded-last-values element-tolerance name)
       (check-within sum recorded-sum (* element-tolerance count) name)
       (check-within order-sum recorded-order-sum (* element-tolerance (sqrt count)) name)]
      [(_ _) (check-equal? rebuilt recorded)]))

  (define (check-field rebuilt recorded)
    (match* (rebuilt recorded)
      [((cons 'next-draw draws) (cons 'next-draw recorded-draws))
       (check-within draws recorded-draws element-tolerance "next-draw")]
      [((cons 'state entries) (cons 'state recorded-entries))
       (check-equal? (map tensor-header entries) (map tensor-header recorded-entries) "state")
       (for-each check-seeded-values entries recorded-entries)]
      [((cons (and label (or 'hparams 'hyper-parameters)) values) (cons _ recorded-values))
       (check-within values recorded-values element-tolerance (symbol->string label))]
      [(_ _) (check-equal? rebuilt recorded)]))

  (define cases-in-file (recorded-cases))
  (define signatures-in-file (recorded-signatures))

  (for ([recorded (in-list cases-in-file)])
    (match-define (cons (list module call) fields) recorded)
    (test-case (format "L1: ~a ~s" module call)
      (define rebuilt-fields (record-case module call))
      (check-equal? (map car rebuilt-fields) (map car fields))
      (for-each check-field rebuilt-fields fields)))

  (for ([signature (in-list signatures-in-file)])
    (match-define (list module name) (signature-constructor signature))
    (test-case (format "L1: the arity, keywords and name of ~a's ~a" module name)
      (check-equal? (constructor-signature module name) signature)))

  (test-case "L1: the file holds the recorder's cases and their constructors"
    (check-equal? (map car cases-in-file) cases)
    (check-equal? (map signature-constructor signatures-in-file) constructors)))
