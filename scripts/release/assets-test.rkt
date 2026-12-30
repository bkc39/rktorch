#lang racket/base
(require (only-in file/sha1 bytes->hex-string sha1)
         (only-in file/zip zip)
         (only-in json read-json)
         (only-in racket/contract/combinator exn:fail:contract:blame?)
         (only-in racket/file
                  display-lines-to-file display-to-file file->lines file->string file->value
                  make-directory*)
         (only-in racket/match == match-define)
         (only-in racket/string string-join string-split)
         (only-in rackunit check-equal? check-exn check-match test-case)
         (only-in "../../torch/private/util.rkt" with-temporary-directory)
         (only-in "assets.rkt" asset-limit assemble check-asset-size release-notes)
         (only-in "checks.rkt" check-release)
         (only-in "fixture.rkt"
                  cuda-package make-root packages refused stamp-a tarball-bytes tarball-sha256
                  write-forms))

(define (sparse-file file size)
  (call-with-output-file file #:exists 'truncate
    (λ (out)
      (file-position out (sub1 size))
      (write-bytes #"\0" out))))

(test-case "an asset must be under GitHub's 2 GiB limit"
  (with-temporary-directory (dir)
    (define under (build-path dir "under.zip"))
    (define at (build-path dir "at.zip"))
    (sparse-file under (sub1 asset-limit))
    (sparse-file at asset-limit)
    (check-equal? (check-asset-size under) (sub1 asset-limit))
    (refused #rx"at.zip is 2147483648 bytes; GitHub refuses a release asset of 2 GiB"
             (λ () (check-asset-size at)))
    (check-exn exn:fail:contract:blame? (λ () (check-asset-size 'at.zip)))))

(define (write-zip artifacts name #:checksum [checksum #f])
  (define stage (build-path artifacts "stage" name))
  (write-forms (build-path stage "info.rkt") "#lang info"
               '((define collection "torch-native") (define version "0.1") (define deps '("base"))))
  (define out (build-path artifacts name "pkg"))
  (make-directory* out)
  (define zip-file (build-path out (string-append name ".zip")))
  (when (file-exists? zip-file)
    (delete-file zip-file))
  (parameterize ([current-directory stage])
    (zip zip-file "info.rkt"))
  (display-to-file (or checksum (call-with-input-file zip-file sha1))
                   (format "~a.CHECKSUM" zip-file)
                   #:exists 'truncate)
  zip-file)

(define (write-sources dir #:bytes [bytes tarball-bytes])
  (define sources (build-path dir "sources"))
  (make-directory* sources)
  (display-to-file bytes (build-path sources "lame-3.100.tar.gz") #:exists 'truncate)
  sources)

(define (checked-release dir tag)
  (define (with-inputs natives)
    (for/hasheq ([(name group) (in-hash natives)])
      (values name (hash-set group 'natives-inputs (format "inputs-~a" name)))))
  (hash-update (check-release dir tag) 'natives with-inputs))

(define all-built (hasheq 'cpu #f 'cuda #f))

(define (assemble-into dir plan
                       #:tag [tag "v0.0.1-alpha"]
                       #:artifacts [artifacts #f]
                       #:sources [sources (build-path dir "no-sources")]
                       #:previous [previous #f]
                       #:previous-catalog [previous-catalog #f]
                       #:out [out "dist"])
  (assemble dir (checked-release dir tag) plan
            #:repository "owner/repo"
            #:commit "c0ffee"
            #:artifacts artifacts
            #:sources sources
            #:previous previous
            #:previous-catalog previous-catalog
            #:out (build-path dir out)))

(define (assemble-built dir #:artifacts artifacts #:sources sources)
  (assemble-into dir all-built #:artifacts artifacts #:sources sources))

(define all-packages (cons cuda-package packages))

(define (natives manifest name)
  (hash-ref (hash-ref manifest 'natives) name))

(define (dist-files dir [out "dist"])
  (sort (map path->string (directory-list (build-path dir out))) string<?))

(test-case "a release that builds the natives carries zips, checksums, sources, a manifest and entries"
  (with-temporary-directory (dir)
    (make-root dir)
    (define artifacts (build-path dir "artifacts"))
    (for-each (λ (name) (write-zip artifacts name)) all-packages)
    (define manifest (assemble-built dir #:artifacts artifacts #:sources (write-sources dir)))
    (check-equal? (dist-files dir)
                  '("SHA256SUMS" "catalog-entry.rktd" "lame-3.100.tar.gz" "manifest.json"
                    "torch-aarch64-macosx.zip" "torch-aarch64-macosx.zip.CHECKSUM"
                    "torch-cuda-x86_64-linux.zip" "torch-cuda-x86_64-linux.zip.CHECKSUM"
                    "torch-x86_64-linux.zip" "torch-x86_64-linux.zip.CHECKSUM"))
    (check-equal? (call-with-input-file (build-path dir "dist" "manifest.json") read-json) manifest)
    (check-match manifest
                 (hash-table ['tag "v0.0.1-alpha"] ['commit "c0ffee"] ['version "0.0.1"] ['natives _]))
    (check-match (natives manifest 'cpu)
                 (hash-table ['natives-tag "v0.0.1-alpha"]
                             ['abi-stamp (== stamp-a)]
                             ['native-version "0.1"]
                             ['natives-inputs "inputs-cpu"]
                             ['platform-packages
                              (list (hash-table ['name "torch-aarch64-macosx"] [_ _] ...)
                                    (hash-table ['name "torch-x86_64-linux"]
                                                ['url "https://github.com/owner/repo/releases/download/v0.0.1-alpha/torch-x86_64-linux.zip"]
                                                [_ _] ...))]
                             ['sources (list (hash-table ['file "lame-3.100.tar.gz"]
                                                         ['sha256 (== tarball-sha256)]
                                                         [_ _] ...))]))
    (check-match (natives manifest 'cuda)
                 (hash-table ['natives-tag "v0.0.1-alpha"]
                             ['native-version "0.5"]
                             ['natives-inputs "inputs-cuda"]
                             ['platform-packages (list (hash-table ['name (== cuda-package)] [_ _] ...))]
                             ['sources (list (hash-table ['file "lame-3.100.tar.gz"] [_ _] ...))]
                             [_ _] ...))
    (define catalog (file->value (build-path dir "dist" "catalog-entry.rktd")))
    (check-equal? (sort (hash-keys catalog) string<?) (sort (cons "torch" all-packages) string<?))
    (check-match (hash-ref catalog "torch")
                 (hash-table ['source "https://github.com/owner/repo.git?path=torch#v0.0.1-alpha"]
                             ['checksum "c0ffee"]
                             ['dependencies (list (list "base" '#:version "9.1") _ ...)]
                             [_ _] ...))
    (check-equal? (hash-ref (hash-ref catalog "torch-x86_64-linux") 'checksum)
                  (file->string (build-path dir "dist" "torch-x86_64-linux.zip.CHECKSUM")))
    (assemble-built dir #:artifacts artifacts #:sources (write-sources dir))
    (define sums (file->lines (build-path dir "dist" "SHA256SUMS")))
    (check-equal? (length sums) 9 "a second run into the same directory sums only the assets")
    (for ([line (in-list sums)])
      (match-define (list sum file) (string-split line))
      (check-equal? sum (bytes->hex-string
                         (call-with-input-file (build-path dir "dist" file) sha256-bytes))))))

(test-case "an oversized zip fails before anything is hashed"
  (with-temporary-directory (dir)
    (make-root dir)
    (define artifacts (build-path dir "artifacts"))
    (for-each (λ (name) (write-zip artifacts name)) all-packages)
    (sparse-file (build-path artifacts "torch-x86_64-linux" "pkg" "torch-x86_64-linux.zip")
                 asset-limit)
    (refused #rx"torch-x86_64-linux.zip is 2147483648 bytes"
             (λ () (assemble-built dir #:artifacts artifacts #:sources (write-sources dir))))))

(test-case "a missing zip, a stale .CHECKSUM or an unpinned tarball fails"
  (with-temporary-directory (dir)
    (make-root dir)
    (define artifacts (build-path dir "artifacts"))
    (write-zip artifacts "torch-x86_64-linux")
    (refused #rx"torch-aarch64-macosx: no zip at"
             (λ () (assemble-built dir #:artifacts artifacts #:sources (write-sources dir))))
    (write-zip artifacts "torch-aarch64-macosx" #:checksum (make-string 40 #\0))
    (refused #rx"torch-aarch64-macosx.zip.CHECKSUM holds 0+, but the zip's sha1 is"
             (λ () (assemble-built dir #:artifacts artifacts #:sources (write-sources dir))))
    (write-zip artifacts "torch-aarch64-macosx")
    (refused #rx"lame-3.100.tar.gz has sha256 .*; scripts/platform/sources.txt pins"
             (λ () (assemble-built dir #:artifacts artifacts
                                   #:sources (write-sources dir #:bytes #"tampered\n"))))))

(define previous
  (let ()
    (define (group version tag names)
      (hasheq 'native-version version 'abi-stamp stamp-a 'natives-inputs "old" 'natives-tag tag
              'platform-packages (for/list ([name (in-list names)]) (hasheq 'name name 'old #t))
              'sources (list (hasheq 'file "lame-3.100.tar.gz" 'old #t))))
    (hasheq 'natives (hasheq 'cpu (group "0.1" "v0.0.1-alpha" packages)
                             'cuda (group "0.5" "v0.0.1" (list cuda-package))))))

(define previous-catalog
  (for/hash ([name (in-list (cons "torch" all-packages))])
    (values name (hash 'name name 'source (string-append "https://old/" name)))))

(define (catalog-sources dir out)
  (define catalog (file->value (build-path dir out "catalog-entry.rktd")))
  (for/hash ([(name entry) (in-hash catalog)])
    (values name (hash-ref entry 'source))))

(define (released-url name)
  (format "https://github.com/owner/repo/releases/download/v0.0.2/~a.zip" name))

(define torch-source "https://github.com/owner/repo.git?path=torch#v0.0.2")

(test-case "a release with unchanged natives reuses the earlier releases' assets and entries"
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.2")
    (define (assemble-carried #:catalog [catalog previous-catalog])
      (assemble-into dir (hasheq 'cpu "v0.0.1-alpha" 'cuda "v0.0.1") #:tag "v0.0.2"
                     #:previous previous #:previous-catalog catalog))
    (define manifest (assemble-carried))
    (check-equal? (dist-files dir) '("SHA256SUMS" "catalog-entry.rktd" "manifest.json"))
    (check-equal? (hash-ref manifest 'tag) "v0.0.2")
    (for ([name (in-list '(cpu cuda))]
          [tag (in-list '("v0.0.1-alpha" "v0.0.1"))])
      (check-equal? (natives manifest name)
                    (hash-set* (natives previous name)
                               'natives-tag tag 'natives-inputs (format "inputs-~a" name))))
    (check-equal? (catalog-sources dir "dist")
                  (hash-set (for/hash ([name (in-list all-packages)])
                              (values name (string-append "https://old/" name)))
                            "torch" torch-source))
    (refused #rx"no entry for torch-cuda-x86_64-linux"
             (λ () (assemble-carried #:catalog (hash-remove previous-catalog cuda-package))))))

(test-case "a release that builds one group carries the other"
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.2")
    (define artifacts (build-path dir "artifacts"))
    (for-each (λ (name) (write-zip artifacts name)) all-packages)
    (define (check-one-built plan built)
      (define out (car built))
      (define manifest
        (assemble-into dir plan #:tag "v0.0.2" #:artifacts artifacts #:sources (write-sources dir)
                       #:previous previous #:previous-catalog previous-catalog #:out out))
      (check-equal? (dist-files dir out)
                    (sort (append '("SHA256SUMS" "catalog-entry.rktd" "lame-3.100.tar.gz" "manifest.json")
                                  (for*/list ([name (in-list built)]
                                              [suffix (in-list '(".zip" ".zip.CHECKSUM"))])
                                    (string-append name suffix)))
                          string<?))
      (check-equal? (catalog-sources dir out)
                    (for/fold ([sources (hash "torch" torch-source)]) ([name (in-list all-packages)])
                      (hash-set sources name (if (member name built)
                                                 (released-url name)
                                                 (string-append "https://old/" name)))))
      (for ([name (in-list '(cpu cuda))])
        (define group (natives manifest name))
        (define carried-from (hash-ref plan name))
        (check-equal? (hash-ref group 'natives-tag) (or carried-from "v0.0.2"))
        (check-equal? (hash-ref (car (hash-ref group 'sources)) 'old #f) (and carried-from #t))
        (check-equal? (hash-ref (car (hash-ref group 'platform-packages)) 'old #f)
                      (and carried-from #t))))
    (check-one-built (hasheq 'cpu "v0.0.1-alpha" 'cuda #f) (list cuda-package))
    (check-one-built (hasheq 'cpu #f 'cuda "v0.0.1") packages)))

(test-case "a group to build without artifacts fails"
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.2")
    (refused #rx"this release builds the cuda natives, but there are no build artifacts"
             (λ () (assemble-into dir (hasheq 'cpu "v0.0.1-alpha" 'cuda #f) #:tag "v0.0.2"
                                  #:previous previous #:previous-catalog previous-catalog)))))

(define (noted version tag file size)
  (hasheq 'native-version version 'abi-stamp "s" 'natives-tag tag
          'platform-packages (list (hasheq 'file file 'size size))
          'sources (list (hasheq 'file "lame-3.100.tar.gz" 'upstream "https://u/lame"))))

(test-case "the notes say for each group whether this release built it, and list a shared source once"
  (with-temporary-directory (dir)
    (define template (build-path dir "notes.md"))
    (define (notes cpu-tag cuda-tag)
      (release-notes template
                     (hasheq 'tag "v0.0.2" 'version "0.0.2"
                             'natives (hasheq 'cpu (noted "0.1" cpu-tag "torch-x86_64-linux.zip" 104500000)
                                              'cuda (noted "0.5" cuda-tag "torch-cuda.zip" 518000000)))))
    (define cpu-built
      "This release builds the CPU packages, version 0.1:\n\n- `torch-x86_64-linux.zip`, 104.5 MB\n")
    (define cuda-built
      "This release builds the CUDA packages, version 0.5:\n\n- `torch-cuda.zip`, 518.0 MB\n")
    (define (unchanged label version tag)
      (string-append "The " label " packages, version " version ", are unchanged since " tag
                     ". Their catalog entries keep pointing at that release's assets, beside which"
                     " their LGPL sources are attached.\n"))
    (define attached
      (string-append "The sources of the LGPL libraries in the packages built here are attached:\n\n"
                     "- `lame-3.100.tar.gz`, from https://u/lame\n"))
    (display-lines-to-file '("{{tag}} {{version}} {{abi-stamp}}" "{{natives}}") template)
    (define (check-notes cpu-tag cuda-tag . paragraphs)
      (check-equal? (notes cpu-tag cuda-tag)
                    (string-join paragraphs
                                 "\n"
                                 #:before-first "v0.0.2 0.0.2 s\n"
                                 #:after-last "\n")))
    (check-notes "v0.0.2" "v0.0.2" cpu-built cuda-built attached)
    (check-notes "v0.0.1" "v0.0.2" (unchanged "CPU" "0.1" "v0.0.1") cuda-built attached)
    (check-notes "v0.0.2" "v0.0.1" cpu-built (unchanged "CUDA" "0.5" "v0.0.1") attached)
    (check-notes "v0.0.1" "v0.0.1"
                 (unchanged "CPU" "0.1" "v0.0.1") (unchanged "CUDA" "0.5" "v0.0.1"))
    (display-lines-to-file '("{{tag}} {{nonsense}}") template #:exists 'truncate)
    (refused #rx"no field \\{\\{nonsense\\}\\}" (λ () (notes "v0.0.2" "v0.0.2")))))
