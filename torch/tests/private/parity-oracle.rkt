#lang racket/base

(require (only-in json string->jsexpr write-json)
         (only-in racket/list split-at)
         (only-in racket/match match match* match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/system process*/ports)
         (only-in "parity-manifest.rkt"
                  argument-keyword-only? argument-kind argument-name entry-arguments entry-aten
                  entry-inplace? entry-returns)
         (only-in "parity-values.rkt" spec->jsexpr)
         (only-in "python-process.rkt" python with-python-env))

(provide ask
         (struct-out answer)
         (struct-out group)
         (struct-out question)
         (struct-out refusal))

(define-runtime-path pytorch-oracle "../python/generated_parity.py")

(struct group (base alternates) #:transparent)
(struct question (entry groups) #:transparent)

(struct answer (specs results weak moved?) #:transparent)
(struct refusal (reason) #:transparent)

(define (question->jsexpr q)
  (match-define (question e groups) q)
  (hasheq 'op (entry-aten e)
          'arguments (for/list ([arg (in-list (entry-arguments e))])
                       (list (symbol->string (argument-name arg))
                             (symbol->string (argument-kind arg))
                             (argument-keyword-only? arg)))
          'inplace (entry-inplace? e)
          'returns (spec->jsexpr (entry-returns e))
          'groups (for/list ([g (in-list groups)])
                    (match-define (group base alternates) g)
                    (spec->jsexpr (list base alternates)))))

(define (jsexpr->answer q j)
  (match j
    [(hash-table ('error reason) _ ...) (refusal reason)]
    [(hash-table ('group g) ('index i) ('results results) ('weak weak) ('moved moved?))
     (define alternates (group-alternates (list-ref (question-groups q) g)))
     (answer (list-ref alternates i) results weak moved?)]))

(define (converse questions script)
  (define err (open-output-string))
  (match-define (list from to _ _ control)
    (with-python-env
     (process*/ports #f #f err python script)))
  (write-json (map question->jsexpr questions) to)
  (close-output-port to)
  (define replies (for/list ([line (in-lines from)]) (string->jsexpr line)))
  (close-input-port from)
  (control 'wait)
  (values replies (control 'exit-code) (get-output-string err)))

(define python-exception-code 1)
(define out-of-time-code (+ 128 27)) ; SIGPROF

(define (reported-heap-damage q answered code)
  (eprintf "[generated-parity] Python died (exit code ~a) at ~a, ~a questions in; asking it alone\n"
           code (entry-aten (question-entry q)) answered))

;; An op that dies among others is asked again in a process of its own, so one
;; blamed for an earlier op's heap damage still gets its answer.
(define (ask questions #:script [script pytorch-oracle])
  (define-values (replies code err)
    (if (null? questions) (values '() 0 "") (converse questions script)))
  (when (= code python-exception-code)
    (error 'parity-oracle "~a failed:\n~a" script err))
  (define-values (answered unanswered) (split-at questions (length replies)))
  (define answers (map jsexpr->answer answered replies))
  (match* (answers unanswered)
    [(_ '()) answers]
    [(_ (cons _ others)) #:when (= code out-of-time-code)
     (append answers (list (refusal "runs out of time")) (ask others #:script script))]
    [('() (cons _ others))
     (cons (refusal (format "kills the Python process (exit code ~a)" code))
           (ask others #:script script))]
    [(_ (cons q others))
     (reported-heap-damage q (length answered) code)
     (append answers (ask (list q) #:script script) (ask others #:script script))]))
