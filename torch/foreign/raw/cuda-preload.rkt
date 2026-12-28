#lang racket/base

(require (only-in "cuda-driver.rkt" open-driver-in)
         (only-in "cuda-package.rkt" preload-files)
         (only-in "dynamic-loader.rkt" dlerror dlopen))

(provide preload-libraries)

(define (check-opened file library)
  (unless library
    (error 'torch "~a: ~a" file (dlerror))))

;; By absolute path, since a RUNPATH relative to the shim breaks across install
;; scopes and linked packages. NVIDIA's libraries open libcuda.so.1 by name, so
;; one the loader does not find by name is opened by path first.
(define (preload-libraries manifest driver-directory #:open [open dlopen])
  (when driver-directory
    (check-opened driver-directory (open-driver-in driver-directory #:open open)))
  (for ([file (in-list (preload-files manifest))])
    (check-opened file (open file))))
