#lang racket/base
(require (only-in racket/file display-to-file make-directory*)
         (only-in racket/path find-relative-path simple-form-path)
         (only-in racket/port open-output-nowhere)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/system system*)
         (only-in rackunit check-equal? check-not-equal? check-false check-true test-case)
         (only-in "../../torch/private/util.rkt" with-temporary-directory)
         (only-in "fixture.rkt" cuda-package make-root refused)
         (only-in "groups.rkt" cpu-group? release-groups)
         (only-in "inputs.rkt" natives-input? natives-inputs natives-inputs-digest))

(define-runtime-path root "../..")

(define (cpu-group dir)
  (findf cpu-group? (release-groups dir)))

(define (cuda-group dir)
  (findf (λ (g) (not (cpu-group? g))) (release-groups dir)))

(define (cpu-inputs dir)
  (natives-inputs dir (cpu-group dir)))

(define (ls-tree-line path object)
  (format "100644 blob ~a\t~a" (make-string 40 object) path))

(test-case "the natives' inputs digest skips the excluded paths and nothing else"
  (define source (ls-tree-line "cpp/src/a.cpp" #\1))
  (define test-source (ls-tree-line "cpp/tests/a-test.cpp" #\2))
  (define info (ls-tree-line "pkgs/info.rkt" #\3))
  (define inputs '("cpp" "pkgs"))
  (define excluded '("cpp/tests/" "pkgs/info.rkt"))
  (define (digest . lines) (natives-inputs-digest lines inputs excluded))
  (define first (digest source test-source info))
  (check-equal? (digest source
                        (ls-tree-line "cpp/tests/a-test.cpp" #\9)
                        (ls-tree-line "pkgs/info.rkt" #\9))
                first)
  (check-not-equal? (digest (ls-tree-line "cpp/src/a.cpp" #\9) test-source info) first)
  (check-not-equal? (digest source test-source (ls-tree-line "cpp/testsuite.cpp" #\4) info)
                    first
                    "an excluded directory covers only the paths under it")
  (refused #rx"excludes \\(\"cpp/gone.sh\"\\) from the natives' inputs, but git tracks no such file"
           (λ () (natives-inputs-digest (list source test-source info) inputs (cons "cpp/gone.sh" excluded)))))

(test-case "a natives' input that names no tracked path fails rather than hashing nothing"
  (define lines (list (ls-tree-line "cpp/src/a.cpp" #\1) (ls-tree-line "pkgs/info.rkt" #\3)))
  (check-true (string? (natives-inputs-digest lines '("cpp" "pkgs/info.rkt") '())))
  (refused #rx"names \\(\"scripts/platfrom\"\\) as natives' inputs, but git tracks no such path"
           (λ () (natives-inputs-digest lines '("cpp" "pkgs" "scripts/platfrom") '())))
  (refused #rx"names \\(\"cpp/sr\"\\) as natives' inputs"
           (λ () (natives-inputs-digest lines '("cpp/sr" "pkgs") '()))))

(define (git dir . args)
  (check-true
   (parameterize ([current-directory dir]
                  [current-output-port (open-output-nowhere)])
     (apply system* (find-executable-path "git")
            "-c" "user.name=release-test" "-c" "user.email=release-test@example.org"
            "-c" "commit.gpgsign=false" "-c" "init.defaultBranch=master"
            args))))

(define (commit-all dir message)
  (git dir "add" "-A")
  (git dir "commit" "-q" "--allow-empty" "-m" message))

(test-case "natives-inputs hashes what git tracks under the inputs at HEAD"
  (with-temporary-directory (dir)
    (make-root dir)
    (define notes (build-path dir "pkgs" "torch-x86_64-linux" "NOTES"))
    (display-to-file "first" notes)
    (git dir "init" "-q")
    (commit-all dir "first")
    (define first (cpu-inputs dir))
    (display-to-file "second" notes #:exists 'truncate)
    (commit-all dir "an excluded file")
    (check-equal? (cpu-inputs dir) first)
    (display-to-file "outside the inputs" (build-path dir "README"))
    (commit-all dir "outside")
    (check-equal? (cpu-inputs dir) first)
    (display-to-file "THIRD-PARTY-NOTICES" (build-path dir "pkgs" "torch-x86_64-linux" "NOTICES"))
    (commit-all dir "a shipped file")
    (define second (cpu-inputs dir))
    (check-not-equal? second first)
    (display-to-file "uncommitted" (build-path dir "pkgs" "torch-x86_64-linux" "scratch"))
    (check-equal? (cpu-inputs dir) second "only HEAD counts")))

(test-case "a natives' input may name one file, such as the workflow that builds them"
  (with-temporary-directory (dir)
    (define workflow (build-path dir ".github" "workflows" "platform-linux.yml"))
    (make-root dir #:inputs '(".github/workflows/platform-linux.yml" "pkgs") #:excluded '())
    (make-directory* (build-path dir ".github" "workflows"))
    (display-to-file "first" workflow)
    (display-to-file "elsewhere" (build-path dir ".github" "workflows" "nix.yml"))
    (git dir "init" "-q")
    (commit-all dir "first")
    (define first (cpu-inputs dir))
    (display-to-file "changed" (build-path dir ".github" "workflows" "nix.yml") #:exists 'truncate)
    (commit-all dir "another workflow")
    (check-equal? (cpu-inputs dir) first)
    (display-to-file "second" workflow #:exists 'truncate)
    (commit-all dir "the build's workflow")
    (check-not-equal? (cpu-inputs dir) first)))

(test-case "natives-inputs fails outside a git checkout"
  (with-temporary-directory (dir)
    (make-root dir)
    (parameterize ([current-error-port (open-output-nowhere)])
      (refused #rx"git ls-tree -r HEAD -- pkgs/torch-aarch64-macosx .* failed" (λ () (cpu-inputs dir))))))


(test-case "a file of one group's skeleton moves that group's digest only"
  (with-temporary-directory (dir)
    (define (commit-notice name)
      (display-to-file "notice" (build-path dir "pkgs" name "NOTICES"))
      (commit-all dir name))
    (define (cuda-inputs) (natives-inputs dir (cuda-group dir)))
    (make-root dir #:excluded '())
    (git dir "init" "-q")
    (commit-all dir "first")
    (define cpu (cpu-inputs dir))
    (define cuda (cuda-inputs))
    (commit-notice cuda-package)
    (define cuda-changed (cuda-inputs))
    (check-equal? (cpu-inputs dir) cpu)
    (check-not-equal? cuda-changed cuda)
    (commit-notice "torch-x86_64-linux")
    (check-not-equal? (cpu-inputs dir) cpu)
    (check-equal? (cuda-inputs) cuda-changed)))

(test-case "release.rktd: the CUDA pins and skeleton belong to the cuda group, build.sh and torch/LICENSE to both"
  (define cpu (cpu-group root))
  (define cuda (cuda-group root))
  (for ([path (in-list (list "scripts/platform/linux/cuda-inputs.txt"
                             (string-append "pkgs/" cuda-package "/preload.rktd")))])
    (check-true (natives-input? cuda path) path)
    (check-false (natives-input? cpu path) path))
  (for ([path (in-list '("scripts/platform/linux/build.sh" "torch/LICENSE"))])
    (check-true (natives-input? cpu path) path)
    (check-true (natives-input? cuda path) path))
  (check-true (natives-input? cpu "scripts/platform/macos/build.sh"))
  (check-false (natives-input? cuda "scripts/platform/macos/build.sh")))

(test-case "release.rktd: every file the CUDA skeleton links to is a cuda input"
  (define licenses (simple-form-path (build-path root "pkgs" cuda-package "licenses")))
  (define links
    (for/list ([file (in-list (directory-list licenses #:build? #t))]
               #:when (link-exists? file))
      (define target (simplify-path (build-path licenses (resolve-path file))))
      (path->string (find-relative-path (simple-form-path root) target))))
  (check-true (pair? links))
  (for ([target (in-list links)])
    (check-true (natives-input? (cuda-group root) target) target)))
