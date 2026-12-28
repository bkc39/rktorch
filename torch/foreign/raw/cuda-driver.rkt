#lang racket/base

;; Run as a program, writes what the NVIDIA driver says of itself: none,
;; (error CODE) or (driver CUDA-VERSION ((MAJOR MINOR) ...) DIRECTORY), where
;; DIRECTORY is #f for a driver the loader finds by name.

(require (only-in ffi/unsafe _fun _int _ptr _uint ->)
         (only-in "dynamic-loader.rkt" dlopen dlsym))

(provide driver-directories
         driver-state
         find-driver
         open-driver-in)

(define driver-name "libcuda.so.1")

;; Where a loader that does not read /etc/ld.so.cache, as Nix's, has to be told
;; to look.
(define driver-directories
  '("/run/opengl-driver/lib"
    "/usr/lib/wsl/lib"
    "/usr/lib/x86_64-linux-gnu"
    "/usr/lib64"
    "/usr/lib"))

;; WSL's libcuda opens libdxcore by name.
(define (open-driver-in directory #:open [open dlopen])
  (define wsl-core (build-path directory "libdxcore.so"))
  (when (file-exists? wsl-core)
    (open wsl-core))
  (open (build-path directory driver-name)))

(define (find-driver #:name [name driver-name] #:directories [directories driver-directories])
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

(define _init (_fun _uint -> _int))
(define _output (_fun (value : (_ptr o _int)) -> (code : _int) -> (values code value)))
(define _output/1 (_fun (value : (_ptr o _int)) _int -> (code : _int) -> (values code value)))
(define _output/2 (_fun (value : (_ptr o _int)) _int _int -> (code : _int) -> (values code value)))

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
        (query "cuDeviceGetAttribute" _output/2 attribute device)))
    (check ((function "cuInit" _init) 0))
    (list 'driver
          (query "cuDriverGetVersion" _output)
          (for/list ([ordinal (in-range (query "cuDeviceGetCount" _output))])
            (capability (query "cuDeviceGet" _output/1 ordinal)))
          directory)))

(define (driver-state driver directory #:lookup [lookup dlsym])
  (if driver
      (ask (lambda (name type) (lookup driver name type)) directory)
      'none))

(module+ main
  (write (call-with-values find-driver driver-state)))
