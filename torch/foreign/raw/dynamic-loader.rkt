#lang racket/base

(require (only-in ffi/unsafe _fun _int _path _pointer _string -> get-ffi-obj))

(provide dlerror
         dlopen
         dlsym)

(define rtld-now 2)

;; RTLD_LOCAL. A library loaded this way still meets a later one's DT_NEEDED, or
;; dlopen by name, through its SONAME; only a lookup by bare symbol would need
;; RTLD_GLOBAL, which would also expose NVIDIA's symbols to every other library.
(define visibility 0)

;; Not ffi-lib, which tries a bare name in the current directory too, and puts
;; its own ".so" after a versioned name in the error.
;; Nothing closes the handle, so the library stays loaded for good.
(define (dlopen file)
  ((get-ffi-obj "dlopen" #f (_fun _path _int -> _pointer)) file (bitwise-ior rtld-now visibility)))

(define (dlerror)
  ((get-ffi-obj "dlerror" #f (_fun -> _string))))

(define (dlsym library name type)
  ((get-ffi-obj "dlsym" #f (_fun _pointer _string -> type)) library name))
