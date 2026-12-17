#lang racket/base
(require racket/cmdline torch
         (only-in torch/data/loader dataloader define-dataset tensor-dataset))
(define cpu? (make-parameter #f))
(define workers (make-parameter 2))
(define only (make-parameter "both"))
(define rounds
  (command-line #:once-each
                [("--cpu") "CPU tensors only" (cpu? #t)]
                [("--workers") n "loader workers" (workers (string->number n))]
                [("--only") s "leaking, containers or both" (only s)]
                #:args (n) (string->number n)))
(define acc (if (cpu?) (cpu-device) (accelerator-if-available)))
(define pairs (tensor-dataset (reshape (arange 20) 10 2) (arange 10 #:dtype 'int64)))
(struct held (cpu acc) #:transparent)
(define containers
  (list list vector (lambda (c a) (hash 'cpu c 'acc a)) (lambda (c a) (hasheq a c))
        (lambda (_c a) (box a)) held))
(define-dataset leaking (n) #:length n #:ref (i) (to (tensor (list i)) acc))
(define (drain! loader)
  (with-handlers ([exn:fail? (lambda (e)
                               (unless (regexp-match? #rx"workers build CPU tensors" (exn-message e))
                                 (eprintf "UNEXPECTED ~a\n" (exn-message e))
                                 (exit 99)))])
    (for ([_b loader]) (void))))
(for ([_ (in-range rounds)])
  (unless (equal? (only) "containers")
    (drain! (dataloader (leaking 4) #:workers (workers))))
  (unless (equal? (only) "leaking")
    (for* ([dev (list acc (cpu-device))] [wrap containers])
      (drain! (dataloader pairs #:workers (workers)
                          #:collate (lambda (_items)
                                      (wrap (tensor (list 0)) (to (tensor (list 1)) dev))))))))
(eprintf "ROUNDS DONE on ~a\n" acc)
