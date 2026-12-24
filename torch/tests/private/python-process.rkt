#lang racket/base

(require syntax/parse/define
         (only-in json read-json)
         (only-in racket/match match-define)
         (only-in racket/port open-output-nowhere)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/system system*))

(provide call-with-python-env
         python
         python-check
         python-cuda-available?
         python-module-available?
         python-result
         python-torch-available?
         tol
         with-python-env)

(define-runtime-path examples-dir "../../../examples")
(define-runtime-path python-checks-dir "../python")

(define python (find-executable-path "python3"))

(define cuda-driver-path (getenv "RKTORCH_CUDA_DRIVER_PATH"))

(define (call-with-python-env thunk #:env [extra '()])
  (define env (environment-variables-copy (current-environment-variables)))
  (when cuda-driver-path
    (environment-variables-set! env #"LD_LIBRARY_PATH"
                                (string->bytes/utf-8 cuda-driver-path)))
  (for ([nv (in-list extra)])
    (match-define (cons name value) nv)
    (environment-variables-set! env (string->bytes/utf-8 name)
                                (and value (string->bytes/utf-8 value))))
  (parameterize ([current-environment-variables env]) (thunk)))

(define-syntax-parse-rule (with-python-env body:expr ...+)
  (call-with-python-env (lambda () body ...)))

(define (probe-outside-checkout . args)
  (call-with-python-env
   #:env '(("PYTHONSAFEPATH" . "1"))
   (lambda ()
     (parameterize ([current-directory (find-system-path 'temp-dir)]
                    [current-output-port (open-output-nowhere)]
                    [current-error-port (open-output-nowhere)])
       (apply system* python args)))))

(define (python-module-available? mod)
  (and python (probe-outside-checkout "-c" (format "import ~a" mod))))

(define (python-torch-available?)
  (and python (probe-outside-checkout "-c" "import torch")))

(define (python-cuda-available?)
  (and python
       (probe-outside-checkout
        "-c" "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)")))

(define (python-result rel-path #:args [args '()])
  (define py (path->complete-path rel-path examples-dir))
  (define out (open-output-string))
  (define ok?
    (with-python-env
     (parameterize ([current-output-port out]
                    [current-error-port (open-output-nowhere)])
       (apply system* python (path->string py) args))))
  (unless ok?
    (error 'python-cross-test "python failed for ~a" rel-path))
  (read-json (open-input-string (get-output-string out))))

(define (python-check name)
  (define py (build-path python-checks-dir name))
  (define out (open-output-string))
  (define err (open-output-string))
  (define ok?
    (with-python-env
     (parameterize ([current-output-port out]
                    [current-error-port err])
       (system* python (path->string py)))))
  (unless ok?
    (error 'python-cross-test "python check ~a failed:\n~a"
           name (get-output-string err)))
  (read-json (open-input-string (get-output-string out))))

(define tol 1e-4)
