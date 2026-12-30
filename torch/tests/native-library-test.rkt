#lang racket/base

(module+ test
  (require (only-in racket/file file->value make-directory*)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-contains?)
           rackunit
           (only-in (submod "../foreign/raw/native-library.rkt" checked)
                    abi-stamp-problem bindings-abi-stamp open-native-library)
           (only-in (submod "../foreign/raw/native-location.rkt" checked)
                    darwin->macos minimum-macos
                    native-library-directory native-library-load-failure-message
                    native-library-not-found-message native-library-path
                    native-library-problem old-macos-message
                    platform-advice platform-package shim-file-name)
           (only-in "private/native-layout.rkt" touch! with-native-layout)
           (only-in "private/platform.rkt" darwin-machine host-platform)
           (only-in "../private/util.rkt" with-temporary-directory))

  (test-case "a staged shim wins over the platform package"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (touch! staged (shim-file-name))
      (touch! native (shim-file-name))
      (check-equal? (native-library-directory #:staged staged)
                    (simplify-path staged))))

  (test-case "with nothing staged, the platform package's collection supplies it"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (touch! staged "README")
      (touch! native (shim-file-name))
      (check-equal? (native-library-directory #:staged staged)
                    (path->directory-path native))))

  (test-case "a staged library under another suffix does not shadow the platform package"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (touch! staged (if (equal? (system-type 'so-suffix) #".so")
                         "libtorchrkt.dylib"
                         "libtorchrkt.so"))
      (touch! staged (string-append (shim-file-name) ".1"))
      (touch! native (shim-file-name))
      (check-equal? (native-library-directory #:staged staged)
                    (path->directory-path native))))

  (test-case "with neither, the path raises the not-found message"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (make-directory* native)
      (check-exn #rx"was not found" (lambda () (native-library-path #:staged staged)))))

  (define-runtime-path deployment-target "../../scripts/platform/macos/deployment-target")

  (define macos-releases
    '((20 "20.1.0" 11)
      (23 "23.0.0" 14)
      (24 "24.6.0" 15)
      (25 "25.0.0" 26)
      (27 "27.0.0" 27)))

  (define (too-old macos)
    (format "torch-aarch64-macosx needs macOS ~a or later; this Mac runs macOS ~a."
            minimum-macos macos))

  (for ([r (in-list macos-releases)])
    (match-define (list darwin release macos) r)
    (test-case (format "Darwin ~a is macOS ~a" release macos)
      (check-equal? (darwin->macos darwin) macos)
      (define said (old-macos-message (darwin-machine release)))
      (check-equal? (and said (string-contains? said (too-old macos)))
                    (< macos minimum-macos))))

  (test-case "a machine that names no Darwin release is not an old Mac"
    (check-false (old-macos-message "Linux lab 6.1.0 #1 SMP x86_64")))

  (test-case "a Mac's own machine string names its Darwin release"
    (when (eq? host-platform 'macosx)
      (check-regexp-match #px"Darwin Kernel Version \\d+" (system-type 'machine))))

  (test-case "the minimum macOS is the one the package is built for"
    (when (file-exists? deployment-target)
      (check-= (file->value deployment-target) minimum-macos 0)))

  (test-case "an old macOS stops the platform package's shim, not a staged one"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (touch! native (shim-file-name))
      (check-exn (regexp (regexp-quote (string-append "torch: " (too-old 15))))
                 (lambda ()
                   (native-library-path #:staged staged #:machine (darwin-machine "24.6.0"))))
      (check-false (native-library-problem #:staged staged #:machine (darwin-machine "27.0.0")))
      (touch! staged (shim-file-name))
      (check-false (native-library-problem #:staged staged #:machine (darwin-machine "24.6.0")))))

  (test-case "with neither, there is no directory"
    (with-native-layout (staged collects)
      (define native (build-path collects "torch-native"))
      (make-directory* native)
      (check-false (native-library-directory #:staged staged))
      (check-false (native-library-directory #:staged (build-path staged "absent")))))

  (test-case "the not-found message names both places and the host's package"
    (define said (native-library-not-found-message #:staged "/x/native-libs"))
    (check-regexp-match #rx"was not found" said)
    (check-regexp-match #rx"looked in: /x/native-libs" said)
    (check-regexp-match #rx"collection torch-native" said)
    (check-regexp-match (regexp-quote (or (platform-package) "has no prebuilt platform package"))
                        said)
    (check-regexp-match #rx"docs/building[.]md" said))

  (test-case "each prebuilt platform names its package; any other says there is none"
    (define (said platform)
      (native-library-not-found-message #:staged "/x" #:platform (string->path platform)))
    (check-regexp-match #rx"raco pkg install torch-x86_64-linux" (said "x86_64-linux"))
    (check-regexp-match #rx"raco pkg install torch-x86_64-linux" (said "x86_64-linux-natipkg"))
    (check-regexp-match #rx"raco pkg install torch-aarch64-macosx" (said "aarch64-macosx"))
    (check-regexp-match #rx"raco pkg install torch-aarch64-macosx" (said "aarch64-darwin"))
    (check-regexp-match #rx"riscv64-linux has no prebuilt platform package"
                        (said "riscv64-linux"))
    (check-false (regexp-match? #rx"raco pkg" (said "riscv64-linux"))))

  (test-case "the installer's check and the path name the platform they were asked about"
    (define riscv (string->path "riscv64-linux"))
    (with-native-layout (staged _collects)
      (check-regexp-match #rx"riscv64-linux has no prebuilt platform package"
                          (native-library-problem #:staged staged #:platform riscv))
      (check-exn #rx"riscv64-linux has no prebuilt platform package"
                 (lambda () (native-library-path #:staged staged #:platform riscv)))))

  (test-case "a shim that was found but would not load reads differently"
    (define broken
      (native-library-load-failure-message
       (string->path "/x/native-libs") "libtorch.so: cannot open shared object file"))
    (check-regexp-match #rx"found but would not load" broken)
    (check-regexp-match #rx"found in: /x/native-libs" broken)
    (check-regexp-match #rx"cannot open shared object file" broken)
    (check-false (regexp-match? #rx"was not found" broken)))

  (test-case "a shim file that would not open raises the load failure"
    (with-temporary-directory (dir)
      (touch! dir (shim-file-name))
      (check-exn #rx"found but would not load"
                 (lambda () (open-native-library (build-path dir "libtorchrkt"))))))

  (define bindings (make-string 64 #\a))
  (define where (string->path "/x/native-libs"))

  (test-case "a matching stamp is no problem"
    (check-false (abi-stamp-problem bindings (string-copy bindings) where)))

  (test-case "a different stamp names both, where the shim is, and the fixes"
    (define said (abi-stamp-problem bindings (make-string 64 #\b) where))
    (check-regexp-match #rx"does not match these bindings" said)
    (check-regexp-match #rx"shim ABI stamp: bbbbbbbbbbbb" said)
    (check-regexp-match #rx"bindings ABI stamp: aaaaaaaaaaaa" said)
    (check-regexp-match #rx"found in: /x/native-libs" said)
    (check-regexp-match (regexp-quote (or (platform-package) "has no prebuilt platform package"))
                        said)
    (check-regexp-match #rx"nix run [.]#abi-stamp` and commit the stamp" said)
    (check-regexp-match #rx"nix run [.]#copy-native-libs" said))

  (test-case "a shim without the stamp symbol says it predates the stamp"
    (define said (abi-stamp-problem bindings #f where))
    (check-regexp-match #rx"no tr_abi_stamp" said)
    (check-regexp-match #rx"bindings ABI stamp: aaaaaaaaaaaa" said)
    (check-true (string-contains? said (platform-advice "raco pkg update torch"))))

  (test-case "the committed stamp is a SHA-256"
    (check-regexp-match #px"^[0-9a-f]{64}$" bindings-abi-stamp))

  (test-case "the real shim under another expected stamp raises the mismatch, not an FFI error"
    (check-exn (lambda (e)
                 (and (exn:fail? e)
                      (regexp-match? #rx"does not match these bindings" (exn-message e))
                      (regexp-match? (regexp-quote (substring bindings-abi-stamp 0 12))
                                     (exn-message e))))
               (lambda () (open-native-library (native-library-path) #:expect bindings))))

  (test-case "the real shim under its own stamp opens"
    (check-not-exn (lambda () (open-native-library (native-library-path))))))
