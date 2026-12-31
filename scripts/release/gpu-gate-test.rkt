#lang racket/base
(require (only-in json write-json)
         (only-in racket/file display-to-file make-directory*)
         (only-in racket/path file-name-from-path)
         (only-in racket/port open-output-nowhere with-output-to-string)
         (only-in racket/pretty pretty-write)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-trim)
         (only-in racket/system system*)
         (only-in rackunit check-false check-regexp-match test-case)
         (only-in "../../torch/private/util.rkt" with-temporary-directory))

(define-runtime-path root "../..")

(define gate-directories '("nix/racket-deps" "scripts/platform" "scripts/release"))

(define (run-command name . args)
  (apply system* (find-executable-path name) args))

(define (make-checkout dir)
  (for ([directory (in-list gate-directories)])
    (make-directory* (build-path dir directory))
    (for ([file (in-directory (build-path root directory) (λ (_) #f))]
          #:when (file-exists? file))
      (copy-file file (build-path dir directory (file-name-from-path file)))))
  (parameterize ([current-directory dir]
                 [current-output-port (open-output-nowhere)])
    (run-command "git" "init" "-q")
    (run-command "git" "add" "-A")
    (run-command "git" "-c" "user.name=release-test" "-c" "user.email=release-test@example.org"
                 "-c" "commit.gpgsign=false" "commit" "-q" "-m" "checkout"))
  (string-trim
   (with-output-to-string
     (λ () (run-command "git" "-C" (path->string dir) "rev-parse" "HEAD")))))

(define (write-assets dir #:commit commit #:sha256 [sha256 (make-string 64 #\0)])
  (define name "torch-x86_64-linux")
  (define zip (build-path dir (string-append name ".zip")))
  (make-directory* dir)
  (display-to-file "pretend zip" zip #:exists 'truncate)
  (display-to-file "checksum" (format "~a.CHECKSUM" zip) #:exists 'truncate)
  (with-output-to-file (build-path dir "catalog-entry.rktd") #:exists 'truncate
    (λ () (pretty-write (hash name (hash 'checksum "checksum")))))
  (with-output-to-file (build-path dir "manifest.json") #:exists 'truncate
    (λ ()
      (write-json
       (hasheq 'tag "v0.0.1"
               'commit commit
               'natives
               (hasheq 'cpu
                       (hasheq 'natives-tag "v0.0.1"
                               'platform-packages (list (hasheq 'name name 'sha256 sha256))
                               'sources '())))))))

(define (check-refused checkout assets message)
  (define errors (open-output-string))
  (check-false
   (parameterize ([current-error-port errors]
                  [current-output-port (open-output-nowhere)])
     (run-command "bash" (path->string (build-path checkout "scripts" "release" "gpu-gate.sh"))
                  (path->string assets)
                  (path->string (build-path checkout "work")))))
  (check-regexp-match message (get-output-string errors)))

(test-case "the GPU gate refuses assets that are not this checkout's, before it starts a container"
  (with-temporary-directory (dir)
    (define checkout (build-path dir "checkout"))
    (define assets (build-path dir "assets"))
    (define head (make-checkout checkout))
    (make-directory* assets)
    (check-refused checkout assets #rx"gpu-gate: there is no manifest.json in ")
    (write-assets assets #:commit (make-string 40 #\a))
    (check-refused checkout assets
                   (string-append "of commit a+, but the checkout, whose torch is installed, is at " head))
    (write-assets assets #:commit head)
    (check-refused checkout assets
                   #rx"torch-x86_64-linux.zip has sha256 [0-9a-f]+, but the manifest.json released 0+")))
