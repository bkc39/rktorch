#lang racket/base

(require (only-in json string->jsexpr write-json)
         (only-in racket/match match match* match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-prefix?)
         (only-in racket/system process*/ports)
         (only-in "../../main.rkt" ~>)
         (only-in "parity-manifest.rkt"
                  argument-keyword-only? argument-kind argument-name entry-arguments entry-aten
                  entry-inplace? entry-returns swapped-positions swapped?)
         (only-in "parity-values.rkt" spec->jsexpr)
         (only-in "python-process.rkt" python tol with-python-env))

(provide call-with-oracle
         refusal-death?
         refusal-no-kernel?
         refusal-stall?
         refusal-undefined?
         (struct-out answer)
         (struct-out group)
         (struct-out input-question)
         (struct-out likeness)
         (struct-out lookalike-question)
         (struct-out question)
         (struct-out refusal)
         (struct-out run))

(define-runtime-path pytorch-oracle "../python/generated_parity.py")

(struct question (entry) #:transparent)
(struct group (base alternates) #:transparent)
(struct input-question question (groups weak-will-do?) #:transparent)
(struct lookalike-question question (inputs peers) #:transparent)

(struct run (specs results writes shares draws?) #:transparent)
(struct answer (run base weak moved?) #:transparent)
(struct refusal (reason) #:transparent)
(struct likeness (answers kernels) #:transparent)

(define ((refused-for reason) r)
  (string-prefix? (refusal-reason r) reason))

(define refusal-death? (refused-for "kills the Python process"))
(define refusal-no-kernel? (refused-for "NoKernel: "))
(define refusal-stall? (refused-for "runs out of time"))
(define refusal-undefined? (refused-for "Undefined: "))

(define (entry->jsexpr e)
  (hasheq 'op (entry-aten e)
          'arguments (for/list ([arg (in-list (entry-arguments e))])
                       (list (symbol->string (argument-name arg))
                             (symbol->string (argument-kind arg))
                             (argument-keyword-only? arg)))
          'swap (and (swapped? e) (swapped-positions e))
          'inplace (entry-inplace? e)
          'returns (spec->jsexpr (entry-returns e))))

(define (question->jsexpr q)
  (define call (entry->jsexpr (question-entry q)))
  (match q
    [(input-question _ groups weak-will-do?)
     (hasheq 'call call
             'weak_will_do weak-will-do?
             'groups (for/list ([g (in-list groups)])
                       (match-define (group base alternates) g)
                       (spec->jsexpr (list base alternates))))]
    [(lookalike-question _ inputs peers)
     (hasheq 'call call 'inputs (spec->jsexpr inputs) 'peers (map entry->jsexpr peers))]))

(define (jsexpr->run specs j)
  (match-define (list results writes shares draws?) j)
  (run specs results writes shares draws?))

(define (jsexpr->reply q j)
  (match* (q j)
    [(_ (hash-table ('error reason) _ ...)) (refusal reason)]
    [((lookalike-question _ _ peers)
      (hash-table ('alike alike) ('dispatch_alike dispatch-alike)))
     (define (named indices)
       (for/list ([i (in-list indices)]) (list-ref peers i)))
     (likeness (named alike) (named dispatch-alike))]
    [((input-question _ groups _)
      (hash-table ('group g) ('index i) ('weak weak) ('moved moved?)
                  ('answered answered) ('before before)))
     (match-define (group base alternates) (list-ref groups g))
     (answer (jsexpr->run (list-ref alternates i) answered)
             (and before (jsexpr->run base before))
             weak
             moved?)]))

(define (call-with-oracle use #:script [script pytorch-oracle])
  (define err (open-output-string))
  (match-define (list from to _ _ control)
    (with-python-env
     (process*/ports #f #f err python script)))
  (define (next-reply q)
    (match (read-line from 'any)
      [(? eof-object?)
       (control 'wait)
       (error 'parity-oracle "~a failed:\n~a" script (get-output-string err))]
      [line (~> line string->jsexpr (jsexpr->reply q _))]))
  (define (ask questions)
    (write-json (hasheq 'tolerance tol 'cases (map question->jsexpr questions)) to)
    (newline to)
    (flush-output to)
    (map next-reply questions))
  (begin0 (use ask)
          (close-output-port to)
          (close-input-port from)
          (control 'wait)))
