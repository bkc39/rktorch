#lang racket/base
(require (only-in json write-json)
         (only-in racket/file display-lines-to-file)
         (only-in racket/port with-output-to-string)
         (only-in rackunit check-equal? check-false test-case)
         (only-in "../../torch/private/util.rkt" with-temporary-directory)
         (only-in "checks.rkt" abi-stamp check-release torch-info)
         (only-in "fixture.rkt" cuda-package make-root packages refused stamp-a write-forms)
         (only-in "github.rkt" download-root download-url previous-release published-releases
                  unmet-required-checks)
         (only-in "groups.rkt" group-packages release-groups)
         (only-in "release.rkt" run))

(test-case "the tag must name torch/info.rkt's version, with an optional suffix"
  (with-temporary-directory (dir)
    (make-root dir)
    (check-equal? (hash-ref (check-release dir #f) 'tag) "v0.0.1")
    (check-equal? (hash-ref (check-release dir "v0.0.1") 'tag) "v0.0.1")
    (check-equal? (hash-ref (check-release dir "v0.0.1-alpha") 'tag) "v0.0.1-alpha")
    (check-equal? (hash-ref (check-release dir "v0.0.1-rc.2") 'tag) "v0.0.1-rc.2")
    (for ([tag (in-list '("" "v0.0.2" "v0.0.1alpha" "0.0.1" "v0.0.1-" "v0.0.10" "v0.0"))])
      (refused #rx"does not name torch/info.rkt's version 0.0.1" (λ () (check-release dir tag))))))

(test-case "the flake's version must equal torch/info.rkt's"
  (with-temporary-directory (dir)
    (make-root dir #:flake-version "0.0.1.0")
    (refused #rx"flake.nix has version \"0.0.1.0\"; torch/info.rkt has version \"0.0.1\""
             (λ () (check-release dir #f)))))

(test-case "a flake.nix without a version fails"
  (with-temporary-directory (dir)
    (make-root dir)
    (display-lines-to-file '("{" "  pname = \"torch\";" "}") (build-path dir "flake.nix")
                           #:exists 'truncate)
    (refused #rx"flake.nix declares no version" (λ () (check-release dir #f)))))

(test-case "a root without torch/info.rkt fails"
  (with-temporary-directory (dir)
    (refused #rx"has no torch/info.rkt" (λ () (torch-info dir)))))

(test-case "the bindings' version and each group's native version move separately"
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.7" #:native-version "0.2" #:cuda-version "0.9")
    (check-equal? (check-release dir "v0.0.7")
                  (hasheq 'tag "v0.0.7"
                          'version "0.0.7"
                          'natives (hasheq 'cpu (hasheq 'native-version "0.2" 'abi-stamp stamp-a)
                                           'cuda (hasheq 'native-version "0.9" 'abi-stamp stamp-a))))))

(test-case "a platform package whose version is not native-version fails"
  (with-temporary-directory (dir)
    (make-root dir #:skeleton-version "0.0.1")
    (refused #rx"is version \"0.0.1\"; .* has native-version \"0.1\"" (λ () (check-release dir #f)))))

(define (write-skeleton dir name version [deps '("base")])
  (write-forms (build-path dir "pkgs" name "info.rkt") "#lang info"
               `((define version ,version) (define deps ',deps))))

(test-case "the packages of a group share one version"
  (with-temporary-directory (dir)
    (make-root dir #:cuda-listed (list cuda-package "torch-cuda-aarch64-linux"))
    (write-skeleton dir "torch-cuda-aarch64-linux" "0.5")
    (check-equal? (hash-ref (check-release dir #f) 'version) "0.0.1")
    (write-skeleton dir "torch-cuda-aarch64-linux" "0.6")
    (refused #rx"the cuda group's packages must share one version: .* are \\(\"0.5\" \"0.6\"\\)"
             (λ () (check-release dir #f)))))

(test-case "a package's dep on torch may be older than torch/info.rkt's version, not newer or absent"
  (with-temporary-directory (dir)
    (for ([minimum (in-list '("0.0.7" "0.0.6"))])
      (make-root dir #:version "0.0.7" #:torch-minimum minimum)
      (check-equal? (hash-ref (check-release dir #f) 'version) "0.0.7"))
    (for ([dep (in-list '("torch" ("torch" #:version "0.0.8") ("torch" #:version "0.0.7-rc")))]
          [found (in-list '("#f" "\"0.0.8\"" "\"0.0.7-rc\""))])
      (write-skeleton dir cuda-package "0.5" (list dep))
      (refused (regexp (string-append "torch-cuda-x86_64-linux/info.rkt depends on torch at #:version "
                                      found "; .* no newer than torch/info.rkt's version \"0.0.7\""))
               (λ () (check-release dir #f))))))

(test-case "version and native-version must be Racket versions"
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.1-alpha")
    (refused #rx"has version \"0.0.1-alpha\", which is not a valid Racket version"
             (λ () (check-release dir #f))))
  (with-temporary-directory (dir)
    (make-root dir #:native-version "0.1-cuda")
    (refused #rx"native-version \"0.1-cuda\", which is not a valid Racket version"
             (λ () (check-release dir #f)))))

(test-case "the ABI stamp must be a string"
  (with-temporary-directory (dir)
    (make-root dir)
    (write-forms (build-path dir "torch" "foreign" "raw" "abi-stamp.rktd") #f '(abi))
    (refused #rx"abi-stamp.rktd holds abi, not an ABI stamp string" (λ () (abi-stamp dir)))))

(define cpu-form
  '(natives cpu (zips "a/pkg/a.zip") (lgpl-sources) (inputs "cpp") (inputs-exclude)))

(test-case "release.rktd holds one form per group, the cpu group among them"
  (with-temporary-directory (dir)
    (define (write-data! . forms)
      (write-forms (build-path dir "scripts" "release" "release.rktd") #f forms))
    (make-root dir)
    (write-data! '(platform-zips "torch-x86_64-linux.zip"))
    (refused #rx"release.rktd: expected \\(natives <group> \\(zips <zip> ...\\+\\)"
             (λ () (release-groups dir)))
    (write-data! cpu-form '(natives cuda (zips) (lgpl-sources) (inputs "cpp") (inputs-exclude)))
    (refused #rx"release.rktd: expected" (λ () (release-groups dir)))
    (write-data! cpu-form cpu-form)
    (refused #rx"no group twice, got \\(cpu cpu\\)" (λ () (release-groups dir)))
    (write-data! (list* 'natives 'cuda (cddr cpu-form)))
    (refused #rx"expected one cpu group .* got \\(cuda\\)" (λ () (release-groups dir)))))

(test-case "the cpu group's packages are torch's #:platform deps"
  (with-temporary-directory (dir)
    (make-root dir)
    (check-equal? (map group-packages (release-groups dir)) (list packages (list cuda-package)))
    (make-root dir #:listed (list cuda-package "torch-aarch64-macosx" "torch-x86_64-linux")
               #:cuda-listed '("torch-cuda-aarch64-linux"))
    (write-skeleton dir "torch-cuda-aarch64-linux" "0.5")
    (refused #rx"cpu group builds .*torch-cuda-x86_64-linux.*; torch/info.rkt's #:platform deps name"
             (λ () (check-release dir #f))))
  (with-temporary-directory (dir)
    (make-root dir #:listed '("torch-x86_64-linux") #:cuda-listed (list cuda-package "torch-aarch64-macosx"))
    (refused #rx"cpu group builds \\(\"torch-x86_64-linux\"\\);" (λ () (check-release dir #f)))))

(test-case "every skeleton has one zip, in one group"
  (define (check-refused rx #:listed [listed packages] #:cuda-listed [cuda-listed (list cuda-package)])
    (with-temporary-directory (dir)
      (make-root dir #:listed listed #:cuda-listed cuda-listed)
      (refused rx (λ () (check-release dir #f)))))
  (check-refused #rx"pkgs/torch-aarch64-macosx needs one zip in one group .*; it has 0: \\(\\)"
                 #:listed '("torch-x86_64-linux"))
  (check-refused #rx"pkgs/torch-cuda-x86_64-linux needs one zip .*; it has 2: \\(cpu cuda\\)"
                 #:listed (cons cuda-package packages))
  (check-refused #rx"pkgs/torch-cuda-x86_64-linux needs one zip .*; it has 2: \\(cuda cuda\\)"
                 #:cuda-listed (list cuda-package cuda-package))
  (check-refused #rx"builds \\(\"torch-cuda-aarch64-linux\"\\); pkgs/ has no such skeleton"
                 #:cuda-listed (list cuda-package "torch-cuda-aarch64-linux")))

(test-case "an LGPL source must be pinned in sources.txt"
  (with-temporary-directory (dir)
    (make-root dir #:lgpl '("lame-3.100.tar.gz" "mpg123-9.9.tar.bz2"))
    (refused #rx"attaches \\(\"mpg123-9.9.tar.bz2\"\\), which scripts/platform/sources.txt does not pin"
             (λ () (check-release dir #f)))))

(define (release tag published #:draft? [draft? #f] #:assets [assets '("manifest.json")])
  (hasheq 'tag_name tag 'draft draft? 'published_at published
          'assets (for/list ([name (in-list assets)]) (hasheq 'name name))))

(define releases
  (list (release "v0.0.1" "2026-10-01T00:00:00Z")
        (release "v0.0.3" "2026-10-20T00:00:00Z" #:draft? #t)
        (release "v0.0.2" "2026-10-10T00:00:00Z" #:assets '("x.zip" "manifest.json" "SHA256SUMS"))
        (release "v0.0.0-rc" "2026-10-15T00:00:00Z" #:assets '("torch-x86_64-linux.zip"))
        (release "v0.0.4" "2026-10-21T00:00:00Z")))

(test-case "a release is published when it is not a draft and carries a manifest"
  (check-equal? (published-releases releases) '("v0.0.1" "v0.0.2" "v0.0.4"))
  (check-equal? (published-releases releases #:except "v0.0.2") '("v0.0.1" "v0.0.4"))
  (check-equal? (published-releases (list (release "v0.0.1" "2026-10-01T00:00:00Z" #:draft? #t)))
                '()))

(define ((manifests versions) tag)
  (hasheq 'version (hash-ref versions tag)))

(test-case "the previous release has the highest version, then the latest date"
  (define tagged (manifests (hash "v0.0.1" "0.0.1" "v0.0.2" "0.0.2" "v0.0.4" "0.0.1" "v0.0.5" "0.0.2")))
  (check-equal? (previous-release releases tagged) "v0.0.2")
  (check-equal? (previous-release releases tagged #:except "v0.0.2") "v0.0.4")
  (check-equal? (previous-release (cons (release "v0.0.5" "2026-10-22T00:00:00Z") releases) tagged)
                "v0.0.5")
  (check-equal? (previous-release releases (manifests (hash "v0.0.1" "0.10" "v0.0.2" "0.9"
                                                            "v0.0.4" "0.1")))
                "v0.0.1"
                "they compare as versions, not strings")
  (check-false (previous-release '() tagged))
  (refused #rx"the manifest.json of v0.0.1 has no version string"
           (λ () (previous-release releases (λ (tag) (hasheq 'version 1))))))

(define required-rules
  (list (hasheq 'type "deletion")
        (hasheq 'type "required_status_checks"
                'parameters (hasheq 'required_status_checks
                                    (list (hasheq 'context "build" 'integration_id 15368)
                                          (hasheq 'context "lint" 'integration_id 15368)
                                          (hasheq 'context "drift"))))))

(define (check-run id name conclusion #:app [app 15368] #:status [status "completed"])
  (hasheq 'id id 'name name 'status status 'conclusion conclusion 'app (hasheq 'id app)))

(test-case "the tagged commit needs every required check's latest run to have succeeded"
  (check-equal? (unmet-required-checks
                 required-rules
                 (list (hasheq 'check_runs (list (check-run 1 "build" "failure")
                                                 (check-run 2 "build" "success")))
                       (hasheq 'check_runs (list (check-run 3 "lint" "success")
                                                 (check-run 4 "drift" "success" #:app 1)))))
                '())
  (check-equal? (unmet-required-checks
                 required-rules
                 (list (hasheq 'check_runs (list (check-run 1 "build" "success")
                                                 (check-run 2 "build" "failure")
                                                 (check-run 3 "lint" "success" #:app 99)
                                                 (check-run 4 "drift" 'null
                                                            #:status "in_progress")))))
                '("build (failure)" "lint (no run)" "drift (in_progress)"))
  (refused #rx"master's rules require no status checks"
           (λ () (unmet-required-checks (list (hasheq 'type "deletion")) '()))))

(test-case "release assets live under the tag's download root"
  (check-equal? (download-root "owner/repo" "v0.0.1-alpha")
                "https://github.com/owner/repo/releases/download/v0.0.1-alpha")
  (check-equal? (download-url "owner/repo" "v0.0.1-alpha" "torch-x86_64-linux.zip")
                "https://github.com/owner/repo/releases/download/v0.0.1-alpha/torch-x86_64-linux.zip"))

(test-case "natives-root prints where the release that built a package published it"
  (with-temporary-directory (dir)
    (define manifest (build-path dir "manifest.json"))
    (define (natives tag name)
      (hasheq 'natives-tag tag 'platform-packages (list (hasheq 'name name)) 'sources '()))
    (define (root-of name)
      (with-output-to-string
        (λ () (run (list "natives-root" (path->string manifest) "owner/repo" name)))))
    (with-output-to-file manifest
      (λ () (write-json (hasheq 'tag "v0.0.3"
                                'natives (hasheq 'cpu (natives "v0.0.1-alpha" "torch-x86_64-linux")
                                                 'cuda (natives "v0.0.2" cuda-package))))))
    (check-equal? (root-of "torch-x86_64-linux")
                  "https://github.com/owner/repo/releases/download/v0.0.1-alpha\n")
    (check-equal? (root-of cuda-package) "https://github.com/owner/repo/releases/download/v0.0.2\n")
    (refused #rx"has no platform package torch-aarch64-macosx" (λ () (root-of "torch-aarch64-macosx")))))

(test-case "assemble's required flags fail with the usage"
  (for ([missing (in-list '("--tag" "--repository" "--commit" "--sources" "--notes"))])
    (define flags
      (for*/list ([flag (in-list '("--tag" "--repository" "--commit" "--sources" "--notes"))]
                  #:unless (equal? flag missing)
                  [arg (in-list (list flag "x"))])
        arg))
    (refused (regexp (string-append missing " is required\nusage: release.rkt"))
             (λ () (run (append '("assemble") flags '("out")))))))

(test-case "an unknown command fails with the usage"
  (refused #rx"^release: usage: release.rkt .*got \\(\"bogus\"\\)" (λ () (run '("bogus")))))
