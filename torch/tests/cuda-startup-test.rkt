#lang racket/base

(module+ test
  (require (only-in racket/file make-directory* write-to-file)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in (submod "../foreign/raw/cuda-package.rkt" checked) cuda-platform?)
           (only-in (submod "../foreign/raw/native-location.rkt" checked)
                    native-library-directory shim-file-name)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/child.rkt" run-child)
           (only-in "private/native-layout.rkt" touch! with-native-layout)
           (only-in "private/platform.rkt" host-platform))

  (define-runtime-path raw-sources "../foreign/raw")
  (define-runtime-path private-sources "../private")

  (define (link-into! directory sources names)
    (make-directory* directory)
    (for ([name (in-list names)])
      (define source (simplify-path (build-path sources name)))
      (when (or (file-exists? source) (directory-exists? source))
        (make-file-or-directory-link source (build-path directory name)))))

  ;; The sources of this torch, compiled files included, as an install that has
  ;; no torch/native-libs.
  (define (unstaged-raw! root)
    (define raw (build-path root "torch" "foreign" "raw"))
    (link-into! raw raw-sources (directory-list raw-sources))
    (link-into! (build-path root "torch" "private") private-sources '("contract.rkt" "compiled"))
    raw)

  (define (install-cpu! collects)
    (make-file-or-directory-link (native-library-directory)
                                 (build-path collects "torch-native")))

  (define (install-cuda! collects)
    (define directory (build-path collects "torch-native-cuda"))
    (touch! directory (shim-file-name))
    (write-to-file '() (build-path directory "preload.rktd")))

  (define (load-native-library raw collects #:links [links '(current-library-collection-links)])
    (define-values (status loaded stderr)
      (run-child
       `(begin
          (current-library-collection-links ,links)
          (current-library-collection-paths
           (cons (string->path ,(path->string collects)) (current-library-collection-paths)))
          (dynamic-require (string->path ,(path->string (build-path raw "native-library.rkt"))) #f)
          (write (list (module-declared?
                        (string->path ,(path->string (build-path raw "cuda-probe.rkt"))) #f)
                       (module-declared? 'net/url #f))))
       #:environment '(("CUDA_VISIBLE_DEVICES" . #"-1") ("PLTSTDERR" . #"error"))
       #:within 240))
    (check-equal? status 0 stderr)
    (match-define (list probe-loaded? net-loaded?) loaded)
    (check-false net-loaded?)
    (values probe-loaded? stderr))

  (define cuda-host? (cuda-platform? (system-library-subpath #f)))

  (test-case "loading torch with the CUDA package and no visible GPU says so in one line"
    (with-native-layout (root collects)
      (install-cpu! collects)
      (install-cuda! collects)
      (define-values (probe-loaded? stderr) (load-native-library (unstaged-raw! root) collects))
      (check-equal? probe-loaded? cuda-host?)
      (check-regexp-match
       (if cuda-host?
           (pregexp (string-append "^rktorch-native: torch-cuda-x86_64-linux is installed, but torch"
                                   " uses the CPU library: [^\n]+\n$"))
           #px"^$")
       stderr)))

  (test-case "loading torch with no CUDA package never loads the probe"
    (with-native-layout (root collects)
      (install-cpu! collects)
      (define-values (probe-loaded? stderr)
        (load-native-library (unstaged-raw! root) collects #:links '(list #f)))
      (check-false probe-loaded?)
      (check-equal? stderr "")))

  (test-case "the first library a process fails to open is reported in the loader's words"
    (with-temporary-directory (dir)
      (touch! dir "libjunk.so")
      (define-values (status said stderr)
        (run-child
         `(let ([preload-libraries
                 (dynamic-require (string->path ,(path->string
                                                  (build-path raw-sources "cuda-loader.rkt")))
                                  'preload-libraries)])
            (with-handlers ([exn:fail? (lambda (e) (write (exn-message e)))])
              (preload-libraries (list (string->path ,(path->string (build-path dir "libjunk.so"))))
                                 #f)))))
      (check-equal? status 0 stderr)
      (check-regexp-match (if (eq? host-platform 'macosx)
                              #rx"libjunk[.]so: [^#]"
                              #rx"libjunk[.]so: .*file too short")
                          said))))
