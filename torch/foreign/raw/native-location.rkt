#lang racket/base

(require (only-in racket/contract/base -> ->* any or/c) ;; noqa
         (only-in racket/lazy-require lazy-require)
         (only-in racket/match match)
         (only-in racket/path path-only)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "../../private/contract.rkt" define/checked-out)
         (only-in "cuda-package.rkt"
                  collection-file
                  cuda-directory-file
                  cuda-package
                  cuda-platform?
                  incomplete-package-reason))

(lazy-require ["cuda-probe.rkt" (cuda-driver-state unusable-driver-reason)])

(define-runtime-path staged-native-libs "../../native-libs")

(define native-collection "torch-native")

(define platform-packages
  (hash "x86_64-linux" "torch-x86_64-linux"
        "x86_64-linux-natipkg" "torch-x86_64-linux"
        "aarch64-darwin" "torch-aarch64-macosx"
        "aarch64-macosx" "torch-aarch64-macosx"))

(define/checked-out (shim-file-name)
  (-> string?)
  (string-append "libtorchrkt" (bytes->string/utf-8 (system-type 'so-suffix))))

(define (holds-shim? dir)
  (file-exists? (build-path dir (shim-file-name))))

(define (shim-directory collection)
  (define shim (collection-file collection (shim-file-name)))
  (and shim (path-only shim)))

(define (cuda-directory subpath)
  (define file (and (cuda-platform? subpath) (cuda-directory-file (shim-file-name))))
  (and file (path-only file)))

(define (missing-cuda-reason directory)
  (incomplete-package-reason directory (shim-file-name)))

(define (locate-installed subpath probe)
  (define cuda (cuda-directory subpath))
  (define reason (and cuda (or (unusable-driver-reason (probe)) (missing-cuda-reason cuda))))
  (if (and cuda (not reason))
      (values cuda #f)
      (values (shim-directory native-collection) reason)))

(define (locate staged subpath probe)
  (if (holds-shim? staged)
      (values (simplify-path staged) #f)
      (locate-installed subpath probe)))

(define/checked-out (native-library-directory #:staged [staged staged-native-libs]
                                              #:platform [subpath (system-library-subpath #f)]
                                              #:probe [probe cuda-driver-state])
  (->* []
       [#:staged path-string? #:platform path-for-some-system? #:probe (-> any)]
       (or/c path? #f))
  (define-values (directory _reason) (locate staged subpath probe))
  directory)

(define/checked-out (platform-package [subpath (system-library-subpath #f)])
  (->* [] [path-for-some-system?] (or/c string? #f))
  (hash-ref platform-packages (path->string subpath) #f))

(define/checked-out (shim-package directory [subpath (system-library-subpath #f)])
  (->* [path?] [path-for-some-system?] (or/c string? #f))
  (if (equal? directory (cuda-directory subpath))
      cuda-package
      (platform-package subpath)))

(define/checked-out (platform-advice command
                                     [subpath (system-library-subpath #f)]
                                     #:package [package (platform-package subpath)])
  (->* [string?] [path-for-some-system? #:package (or/c string? #f)] string?)
  (if package
      (string-append "  For a catalog install: " command " " package "\n")
      (string-append "  " (path->string subpath)
                     " has no prebuilt platform package; build the shim from source.\n")))

(define/checked-out (native-library-not-found-message
                     #:staged [staged staged-native-libs]
                     #:platform [subpath (system-library-subpath #f)]
                     #:unused-cuda [reason #f])
  (->* []
       [#:staged path-string? #:platform path-for-some-system? #:unused-cuda (or/c string? #f)]
       string?)
  (string-append
   "the native library libtorchrkt was not found.\n"
   "  looked in: " (path->string (simplify-path staged)) "\n"
   "  and in: collection " native-collection "\n"
   (if reason
       (string-append "  " cuda-package " is installed, but its library cannot be used: "
                      reason "\n")
       "")
   (platform-advice "raco pkg install" subpath)
   "  In a checkout, build it with Nix -- `nix build`, or `nix develop`, which"
   " stages it for you --\n"
   "  or set TORCHRKT_NATIVE_LIB_PATH to a directory whose lib/ holds it"
   " and reinstall.\n"
   "  See docs/building.md."))

(define/checked-out (native-library-load-failure-message where loader-message) ;; noqa
  (-> path? string? string?)
  (string-append
   "the native library libtorchrkt was found but would not load.\n"
   "  found in: " (path->string where) "\n"
   "  The loader said: " loader-message "\n"
   (if (equal? (shim-package where) cuda-package)
       (string-append "  It came with " cuda-package "; without that package, torch loads"
                      " the CPU library.\n")
       (string-append "  A hand-copied library has to reach libtorch too; the one Nix builds"
                      " carries an rpath to it.\n"))
   "  See docs/building.md."))

(define/checked-out minimum-macos exact-positive-integer? 26)

(define/checked-out (darwin->macos darwin)
  (-> exact-nonnegative-integer? exact-integer?)
  (cond
    [(< darwin 25) (- darwin 9)]
    [(= darwin 25) 26]
    [else darwin]))

;; dyld does not enforce minos on a dylib.
(define/checked-out (old-macos-message [machine (system-type 'machine)])
  (->* [] [string?] (or/c string? #f))
  (match (regexp-match #px"Darwin Kernel Version (\\d+)" machine)
    [(list _ (app string->number (app darwin->macos macos)))
     #:when (< macos minimum-macos)
     (format (string-append
              "torch-aarch64-macosx needs macOS ~a or later; this Mac runs macOS ~a.\n"
              "  See docs/building.md.")
             minimum-macos macos)]
    [_ #f]))

(define/checked-out (native-library-problem #:staged [staged staged-native-libs]
                                            #:platform [subpath (system-library-subpath #f)]
                                            #:machine [machine (system-type 'machine)])
  (->* []
       [#:staged path-string? #:platform path-for-some-system? #:machine string?]
       (or/c string? #f))
  (define cuda (cuda-directory subpath))
  (cond
    [(holds-shim? staged) #f]
    [(or (and cuda (holds-shim? cuda)) (shim-directory native-collection))
     (old-macos-message machine)]
    [else
     (native-library-not-found-message #:staged staged
                                       #:platform subpath
                                       #:unused-cuda (and cuda (missing-cuda-reason cuda)))]))

(define/checked-out (native-library-path #:staged [staged staged-native-libs] ;; noqa
                                         #:platform [subpath (system-library-subpath #f)]
                                         #:machine [machine (system-type 'machine)]
                                         #:probe [probe cuda-driver-state]
                                         #:note-fallback [note-fallback void])
  (->* []
       [#:staged path-string?
        #:platform path-for-some-system?
        #:machine string?
        #:probe (-> any)
        #:note-fallback (-> string? any)]
       path?)
  (define problem
    (native-library-problem #:staged staged #:platform subpath #:machine machine))
  (when problem
    (error 'torch "~a" problem))
  (define-values (directory reason) (locate staged subpath probe))
  (unless directory
    (error 'torch "~a"
           (native-library-not-found-message #:staged staged
                                             #:platform subpath
                                             #:unused-cuda reason)))
  (when reason
    (note-fallback reason))
  (build-path directory "libtorchrkt"))
