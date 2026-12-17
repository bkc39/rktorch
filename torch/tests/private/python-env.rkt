#lang racket/base

;; Shared python-subprocess infra for the PyTorch parity suites.

(require ;; whole-module: the pattern's syntax classes live at phase 1 and
         ;; only-in would strip them
         syntax/parse/define
         (only-in json read-json)
         (only-in racket/match match-define)
         (only-in racket/port open-output-nowhere)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/system system*)
         (only-in rackunit check-= check-equal?)
         (only-in "../../main.rkt" bytes->tensor tensor-shape tensor->list to-device))

(provide python
         call-with-python-env
         with-python-env
         python-module-available?
         python-torch-available?
         python-cuda-available?
         python-result
         python-check
         check-training-twin
         tol
         unpack)

(define (hex->bytes s)
  (define out (make-bytes (quotient (string-length s) 2)))
  (for ([i (in-range (bytes-length out))])
    (bytes-set! out i (string->number (substring s (* 2 i) (+ 2 (* 2 i))) 16)))
  out)

;; a tensor a twin printed with pretrained_common.packed
(define (unpack j dtype)
  (bytes->tensor (hex->bytes (hash-ref j 'hex)) dtype (hash-ref j 'shape)))

;; dev-tol: CPU is bit-stable (the CI-gating `tol`); CUDA is looser because
;; the two builds pick different cuDNN/cuBLAS algorithms
(define (check-training-twin label rel-path train-on device dev-tol)
  (define j
    (call-with-python-env
     #:env (list (cons "RKTORCH_PARITY_DEVICE" (symbol->string device)))
     (lambda () (python-result rel-path))))
  (define-values (losses flat-params) (train-on device))
  (for ([r (in-list losses)]
        [p (in-list (hash-ref j 'losses))]
        [i (in-naturals)])
    (check-= r p dev-tol (format "~a[~a]: loss at step ~a" label device i)))
  (check-equal? (tensor-shape flat-params) (hash-ref j 'shape)
                (format "~a[~a]: parameter count" label device))
  (define host-params (to-device flat-params 'cpu))
  (for ([r (in-list (tensor->list host-params))]
        [p (in-list (hash-ref j 'values))]
        [i (in-naturals)])
    (check-= r p dev-tol
             (format "~a[~a]: parameter ~a parity" label device i))))

(define-runtime-path examples-dir "../../../examples")
(define-runtime-path python-checks-dir "../python")

(define python (find-executable-path "python3"))

;; Under the .#cuda shell, pin each python child's LD_LIBRARY_PATH to the
;; host-driver farm the cudaHook exports; the wheels find everything else
;; through their RUNPATH.
(define cuda-driver-path (getenv "RKTORCH_CUDA_DRIVER_PATH"))

;; Adjusts a *copy* of the environment, never the process-wide one.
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

;; `python3 -c` prepends the working directory to sys.path, so from the
;; repository root `import torch` finds the Racket collection DIRECTORY as an
;; implicit namespace package and a probe answers yes with no wheel installed.
;; raco test hides it by chdir'ing into each test's directory; raco cover and a
;; bare racket do not. Running the probe from elsewhere is what actually fixes
;; it, on every Python: PYTHONSAFEPATH is 3.11 and later, and an older one
;; ignores it silently. Both are scoped to the `-c` probes, since the same
;; variable would stop a reference script importing a sibling helper.
(define (probe . args)
  (call-with-python-env
   #:env '(("PYTHONSAFEPATH" . "1"))
   (lambda ()
     (parameterize ([current-directory (find-system-path 'temp-dir)]
                    [current-output-port (open-output-nowhere)]
                    [current-error-port (open-output-nowhere)])
       (apply system* python args)))))

(define (python-module-available? mod)
  (and python (probe "-c" (format "import ~a" mod))))

(define (python-torch-available?)
  (and python (probe "-c" "import torch")))

(define (python-cuda-available?)
  (and python
       (probe "-c"
              "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)")))

;; Runs a Python reference file relative to examples/.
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

;; Runs a standalone reference program in torch/tests/python/.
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

;; Absorbs libtorch-bin vs Python-torch patch skew; flip the flake's
;; torchSource to "python" for bit-exact parity.
(define tol 1e-4)
