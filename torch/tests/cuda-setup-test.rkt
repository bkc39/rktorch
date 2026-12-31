#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/file display-to-file)
           (only-in racket/path path-only)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../foreign/raw/cuda-package.rkt"
                    cuda-platform? cuda-wheel current-cuda-root locate-wheel wheel-directory)
           (only-in "../private/cuda-setup.rkt" fetch-cuda-libraries! install-cuda-libraries!)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/cuda-wheels.rkt" archived-wheel download-names write-manifest!)
           (only-in "private/local-server.rkt" answer call-with-server loopback? response)
           (only-in "private/native-layout.rkt" with-native-layout)
           (only-in "private/within.rkt" bounded-test))

  (define linux (string->path "x86_64-linux"))
  (define cuda-host? (cuda-platform? (system-library-subpath #f)))
  (define-values (blas blas-body)
    (archived-wheel "nvidia-cublas" "13.1.1.3" "libcublas.so.13"))

  (define missing (answer (response "404 Not Found")))
  (define served (answer (response "200 OK" blas-body)))

  (define outside-builds
    '((#"PLT_PKG_BUILD_SERVICE" . #f) (#"NIX_BUILD_TOP" . #f) (#"IN_NIX_SHELL" . #f)))

  (define (run thunk [changes '()])
    (define environment (environment-variables-copy (current-environment-variables)))
    (for ([(name value) (in-dict (append outside-builds changes))])
      (environment-variables-set! environment name value))
    (define out (open-output-string))
    (define err (open-output-string))
    (define answer
      (parameterize ([current-environment-variables environment]
                     [current-output-port out]
                     [current-error-port err])
        (thunk)))
    (values answer (get-output-string out) (get-output-string err)))

  (define (call-with-manifest handler collects proc)
    (call-with-server
     (list handler)
     (lambda (url requests)
       (proc (write-manifest! (build-path collects "torch-native-cuda")
                              (list (struct-copy cuda-wheel blas [url url])))
             (lambda () (length (requests)))))))

  (define (install handler collects
                   #:environment [changes '()]
                   #:platform [platform linux]
                   #:user-specific? [user-specific? #t])
    (call-with-manifest
     handler collects
     (lambda (manifest requests)
       (define-values (_answer out err)
         (run (lambda () (install-cuda-libraries! manifest user-specific? #:platform platform))
              changes))
       (values out err (requests)))))

  (define retry-on-one-line
    #px"^torch: NVIDIA's libraries were not all downloaded: [^\n]+ `racket -l torch/fetch-cuda`[^\n]*\n$")

  (when loopback?
    (bounded-test "installing the package downloads into its scope"
      (for ([user-specific? (in-list '(#t #f))]
            [scope (in-list '(user installation))])
        (with-native-layout (_staged collects)
          (define-values (out err _requests)
            (install served collects #:user-specific? user-specific?))
          (check-regexp-match #rx"downloading nvidia-cublas" out)
          (check-equal? err "")
          (check-equal? (locate-wheel blas) (wheel-directory scope blas)))))

    (bounded-test "a failed download warns in one line and does not fail the install"
      (with-native-layout (_staged collects)
        (define-values (_out err requests) (install missing collects))
        (check-regexp-match retry-on-one-line err)
        (check-regexp-match #rx"nvidia-cublas: .*404 Not Found; torch uses the CPU until" err)
        (check-equal? requests 1)
        (check-false (locate-wheel blas))))

    (bounded-test "a failed installation-scope download names the command that repairs it"
      (with-native-layout (_staged collects)
        (define-values (_out err _requests) (install missing collects #:user-specific? #f))
        (check-regexp-match #rx"until you run `raco setup --pkgs torch-cuda-x86_64-linux`\n$" err)))

    (bounded-test "a hermetic build and another platform download nothing and say nothing"
      (with-native-layout (_staged collects)
        (define (check-silent out err requests)
          (check-equal? out "")
          (check-equal? err "")
          (check-equal? requests 0))
        (for ([changes (in-list '(((#"PLT_PKG_BUILD_SERVICE" . #"1"))
                                  ((#"NIX_BUILD_TOP" . #"/build"))))])
          (call-with-values (lambda () (install served collects #:environment changes))
                            check-silent))
        (call-with-values
         (lambda () (install served collects #:platform (string->path "aarch64-macosx")))
         check-silent)))

    (bounded-test "a Nix development shell is no build"
      (with-native-layout (_staged collects)
        (define-values (_out _err requests)
          (install served collects #:environment '((#"NIX_BUILD_TOP" . #"/tmp")
                                                   (#"IN_NIX_SHELL" . #"impure"))))
        (check-equal? requests 1)))

    (bounded-test "the command downloads into the user's root and says where that is"
      (with-native-layout (_staged collects)
        (call-with-manifest
         served collects
         (lambda (_manifest _requests)
           (define (fetch) (run (lambda () (fetch-cuda-libraries! #:platform linux))))
           (define where
             (format "torch: NVIDIA's libraries are in ~a\n"
                     (build-path ((current-cuda-root) 'user) "torch-cuda/")))
           (define-values (done? out err) (fetch))
           (check-true done?)
           (check-equal? err "")
           (check-regexp-match (string-append (regexp-quote where) "$") out)
           (check-equal? (locate-wheel blas) (wheel-directory 'user blas))
           (define-values (still? again _err) (fetch))
           (check-true still?)
           (check-equal? again where)))))

    (bounded-test "the command reports a failed download in one line"
      (with-native-layout (_staged collects)
        (call-with-manifest
         missing collects
         (lambda (_manifest _requests)
           (define-values (done? _out err)
             (run (lambda () (fetch-cuda-libraries! #:platform linux))))
           (check-false done?)
           (check-regexp-match retry-on-one-line err))))))

  (test-case "a malformed manifest does not fail the install either"
    (with-native-layout (_staged collects)
      (define manifest (build-path collects "preload.rktd"))
      (display-to-file "(" manifest)
      (define-values (_answer _out err)
        (run (lambda () (install-cuda-libraries! manifest #t #:platform linux))))
      (check-regexp-match retry-on-one-line err)
      (check-regexp-match #rx"preload[.]rktd is malformed" err)))

  (test-case "the command names the package to install, or the platform it is not for"
    (with-native-layout (_staged _collects)
      (define (refusal platform)
        (define-values (done? _out err)
          (run (lambda () (fetch-cuda-libraries! #:platform platform))))
        (check-false done?)
        err)
      (check-regexp-match #rx"raco pkg install torch-cuda-x86_64-linux" (refusal linux))
      (check-regexp-match #rx"only for x86_64 Linux, not aarch64-macosx"
                          (refusal (string->path "aarch64-macosx")))))

  (define-runtime-path command "../fetch-cuda.rkt")
  (define-runtime-path setup "../private/cuda-setup.rkt")

  (define (run-command)
    (define fresh (make-base-empty-namespace))
    (namespace-attach-module (current-namespace) setup fresh)
    (run (lambda ()
           (let/ec return
             (parameterize ([current-namespace fresh]
                            [exit-handler return])
               (dynamic-require `(submod ,command main) #f)
               0)))))

  (test-case "`racket -l torch/fetch-cuda` exits with status 1 when the package is not installed"
    (with-native-layout (_staged _collects)
      (define-values (status _out err) (run-command))
      (check-equal? status 1)
      (check-regexp-match #px"^torch: [^\n]+\n$" err)))

  (when (and loopback? cuda-host?)
    (bounded-test "`racket -l torch/fetch-cuda` exits with status 1 only when the download fails"
      (for ([handler (in-list (list missing served))]
            [expected (in-list '(1 0))]
            [said (in-list (list retry-on-one-line #px"^$"))])
        (with-native-layout (_staged collects)
          (call-with-manifest
           handler collects
           (lambda (_manifest requests)
             (define-values (status _out err) (run-command))
             (check-equal? status expected)
             (check-regexp-match said err)
             (check-equal? (requests) 1)))))))

  (define-runtime-path hook "../../pkgs/torch-cuda-x86_64-linux/download-nvidia.rkt")

  (when (and (file-exists? hook) cuda-host?)
    (test-case "the package's hook hands its own preload.rktd to torch"
      (with-temporary-directory (directory)
        (display-to-file "(" (build-path directory "preload.rktd"))
        (define pre-installer (dynamic-require hook 'pre-installer))
        (define-values (_answer _out err) (run (lambda () (pre-installer #f directory #t))))
        (check-regexp-match retry-on-one-line err)
        (check-regexp-match (regexp-quote (path->string directory)) err)))

    (when loopback?
      (bounded-test "the package's hook downloads into the scope raco setup names"
        (define pre-installer (dynamic-require hook 'pre-installer))
        (define hook-root (dynamic-require 'torch/foreign/raw/cuda-package 'current-cuda-root))
        (for ([user-specific? (in-list '(#t #f))]
              [scope (in-list '(user installation))])
          (with-temporary-directory (directory)
            (define (root scope)
              (build-path directory (symbol->string scope)))
            (parameterize ([hook-root root])
              (call-with-manifest
               served directory
               (lambda (manifest _requests)
                 (define-values (_answer _out err)
                   (run (lambda () (pre-installer #f (path-only manifest) user-specific?))))
                 (check-equal? err ""))))
            (check-equal? (for/list ([scope (in-list '(user installation))]
                                     #:when (pair? (download-names (root scope))))
                            scope)
                          (list scope))))))))
