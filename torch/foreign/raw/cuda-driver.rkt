#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre syntax-parser))
         (only-in ffi/unsafe _fun _int _ptr _uint ->)
         (only-in "cuda-loader.rkt" dlopen dlsym open-driver-in))

(provide driver-directories
         driver-state
         find-driver)

;; Where a loader that does not read /etc/ld.so.cache, as Nix's, has to be told
;; to look.
(define driver-directories
  '("/run/opengl-driver/lib"
    "/usr/lib/wsl/lib"
    "/usr/lib/x86_64-linux-gnu"
    "/usr/lib64"
    "/usr/lib"))

(define (find-driver #:name [name "libcuda.so.1"] #:directories [directories driver-directories])
  (define by-name (dlopen name))
  (if by-name
      (values by-name #f)
      (for/fold ([driver #f] [found-in #f])
                ([directory (in-list directories)]
                 #:break driver)
        (define opened (open-driver-in directory))
        (values opened (and opened directory)))))

(define capability-major 75)
(define capability-minor 76)

(define-syntax _query
  (syntax-parser
    [(_ argument ...)
     #'(_fun (value : (_ptr o _int)) argument ... -> (code : _int) -> (values code value))]))

(define (ask function directory)
  (let/ec return
    (define (check code)
      (unless (zero? code)
        (return (list 'error code))))
    (define (query name type . arguments)
      (define-values (code value) (apply (function name type) arguments))
      (check code)
      value)
    (define (capability device)
      (for/list ([attribute (in-list (list capability-major capability-minor))])
        (query "cuDeviceGetAttribute" (_query _int _int) attribute device)))
    (check ((function "cuInit" (_fun _uint -> _int)) 0))
    (list 'driver
          (query "cuDriverGetVersion" (_query))
          (for/list ([ordinal (in-range (query "cuDeviceGetCount" (_query)))])
            (capability (query "cuDeviceGet" (_query _int) ordinal)))
          directory)))

(define (driver-state driver directory #:lookup [lookup dlsym])
  (if driver
      (ask (lambda (name type) (lookup driver name type)) directory)
      'none))

(module+ main
  (write (call-with-values find-driver driver-state)))
