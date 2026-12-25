#lang racket/base

(require (only-in racket/file file->value)
         (only-in racket/path file-name-from-path)
         (only-in racket/system system*)
         rackunit
         (only-in "../../private/util.rkt" with-temporary-directory)
         (only-in "python-env.rkt" python python-module-available? with-python-env))

(provide check-lightning-fixture)

(define (check-regenerated tag what generator committed)
  (define name (file-name-from-path committed))
  (test-case (format "the committed fixture of ~a is the generator's output" what)
    (printf "[~a] running Lightning\n" tag)
    (with-temporary-directory (root #:template "lightning-~a")
      (define out (build-path root name))
      (define log (open-output-string))
      (define ok?
        (parameterize ([current-output-port log] [current-error-port log])
          (with-python-env (system* python "-I" generator (path->string out)))))
      (check-true ok? (get-output-string log))
      (check-equal? (file->value out) (file->value committed)
                    (format "torch/tests/~a differs from the generator's output" name)))))

(define (check-lightning-fixture tag what generator committed)
  (cond
    [(not (file-exists? generator))
     (printf "[~a] skipped: no generator (installed package)\n" tag)]
    [(not (python-module-available? "lightning"))
     (printf "[~a] skipped: python3 has no lightning\n" tag)]
    [else (check-regenerated tag what generator committed)]))
