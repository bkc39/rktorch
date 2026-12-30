#lang racket/base

(require (only-in ffi/unsafe _fun _int _path _pointer _string -> get-ffi-obj))

(provide dlerror
         dlopen
         dlsym
         open-driver-in
         preload-libraries)

(define rtld-now 2)

;; RTLD_LOCAL: a later DT_NEEDED still finds it by SONAME, and NVIDIA's symbols stay private.
(define rtld-local 0)

(define dlopen/raw (get-ffi-obj "dlopen" #f (_fun _path _int -> _pointer)))

;; Not ffi-lib, which tries a bare name in the current directory too, and puts
;; its own ".so" after a versioned name in the error.
(define (dlopen file)
  (dlopen/raw file (bitwise-ior rtld-now rtld-local)))

;; Bound before any dlopen: looking a symbol up clears the pending error.
(define dlerror (get-ffi-obj "dlerror" #f (_fun -> _string)))

(define (dlsym library name type)
  ((get-ffi-obj "dlsym" #f (_fun _pointer _string -> type)) library name))

;; What the driver opens by name: WSL's core, NVML and the PTX compiler. A loader
;; that had to be told the driver's directory finds none of them.
(define driver-parts '("libdxcore.so" "libnvidia-ml.so.1" "libnvidia-ptxjitcompiler.so.1"))

(define (open-driver-in directory #:open [open dlopen])
  (for ([part (in-list driver-parts)])
    (define file (build-path directory part))
    (when (file-exists? file)
      (open file)))
  (open (build-path directory "libcuda.so.1")))

(define (check-opened file library)
  (unless library
    (error 'torch "~a: ~a" file (dlerror))))

;; By absolute path, since a RUNPATH relative to the shim breaks across install
;; scopes and linked packages. NVIDIA's libraries open libcuda.so.1 by name, so
;; one the loader does not find by name is opened by path first.
(define (preload-libraries files driver-directory #:open [open dlopen])
  (when driver-directory
    (check-opened driver-directory (open-driver-in driver-directory #:open open)))
  (for ([file (in-list files)])
    (check-opened file (open file))))
