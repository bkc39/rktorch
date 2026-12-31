#lang racket/base

(require (only-in racket/contract/base -> ->* any)
         (only-in racket/list remove-duplicates)
         (only-in racket/path path-only)
         (only-in racket/string string-join)
         (only-in threading λ~>)
         (only-in "../foreign/raw/cuda-package.rkt"
                  cuda-package
                  cuda-platform?
                  fetch-command
                  installed-manifest
                  locate-wheel
                  manifest-wheels)
         (only-in "contract.rkt" define/contract-out)
         (only-in "cuda-fetch.rkt" fetch-wheels!)
         (only-in "util.rkt" env-setting))

(define (hermetic-build?)
  (or (env-setting "PLT_PKG_BUILD_SERVICE")
      (and (env-setting "NIX_BUILD_TOP") (not (env-setting "IN_NIX_SHELL")))))

(define (one-line message)
  (regexp-replace* #px"\\s*\n\\s*" message "; "))

(define (report-failure e advice)
  (eprintf "torch: NVIDIA's libraries were not all downloaded: ~a; ~a\n"
           (one-line (exn-message e)) advice))

(define/contract-out (install-cuda-libraries! manifest user-specific?
                                              #:platform [platform (system-library-subpath #f)])
  (->* [path? boolean?] [#:platform path-for-some-system?] any)
  (define retry
    (if user-specific? fetch-command (format "raco setup --pkgs ~a" cuda-package)))
  (define advice (format "torch uses the CPU until you run `~a`" retry))
  (when (and (cuda-platform? platform) (not (hermetic-build?)))
    (with-handlers ([exn:fail? (lambda (e) (report-failure e advice))])
      (fetch-wheels! (manifest-wheels manifest) (if user-specific? 'user 'installation)))))

(define (fetch-into-user-root! manifest)
  (define wheels (manifest-wheels manifest))
  (fetch-wheels! wheels 'user)
  (define directories
    (remove-duplicates (map (λ~> locate-wheel path-only path->string) wheels)))
  (printf "torch: NVIDIA's libraries are in ~a\n" (string-join directories " and "))
  #t)

(define (refuse message)
  (eprintf "torch: ~a\n" message)
  #f)

(define/contract-out (fetch-cuda-libraries! #:platform [platform (system-library-subpath #f)])
  (->* [] [#:platform path-for-some-system?] boolean?)
  (define manifest (installed-manifest))
  (cond
    [(not (cuda-platform? platform))
     (refuse (format "the CUDA library is only for x86_64 Linux, not ~a" platform))]
    [(not manifest)
     (refuse (format "~a is not installed; run `raco pkg install ~a`" cuda-package cuda-package))]
    [else
     (with-handlers ([exn:fail? (lambda (e)
                                  (report-failure e (format "to go on, run `~a` again"
                                                            fetch-command))
                                  #f)])
       (fetch-into-user-root! manifest))]))
