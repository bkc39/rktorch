#lang racket/base
(require (only-in file/sha1 bytes->hex-string sha1)
         (only-in json jsexpr? write-json)
         (only-in racket/contract/base -> hash/c or/c)
         (only-in racket/contract/region define/contract)
         (only-in racket/file display-lines-to-file file->string make-directory*)
         (only-in racket/list append-map remove-duplicates)
         (only-in racket/match match-define)
         (only-in racket/path file-name-from-path)
         (only-in racket/pretty pretty-write)
         (only-in racket/string string-append* string-join string-trim)
         (only-in "../../nix/racket-deps/racket-deps.rkt" info-dependencies)
         (only-in "../platform/catalog-entry.rkt" catalog-entry checksum-path zip-catalog-entry)
         (only-in "checks.rkt" pinned-sources torch-info)
         (only-in "github.rkt" download-url)
         (only-in "groups.rkt"
                  group-name group-packages group-sources group-zips refuse release-groups))

(provide asset-limit
         check-asset-size
         assemble
         release-notes)

(define asset-limit (expt 2 31))

(define/contract (check-asset-size file)
  (-> path-string? exact-nonnegative-integer?)
  (define size (file-size file))
  (if (< size asset-limit)
      size
      (refuse "~a is ~a bytes; GitHub refuses a release asset of 2 GiB (~a bytes) or more"
              file size asset-limit)))

(define (sha256-hex file)
  (bytes->hex-string (call-with-input-file file sha256-bytes)))

(define (file-name file)
  (path->string (file-name-from-path file)))

(define (copy-into file out)
  (copy-file file (build-path out (file-name file)) #t))

(define (built-package #:repository repository
                       #:tag tag
                       #:artifacts artifacts
                       #:out out
                       #:name name
                       #:zip zip-path)
  (define zip (build-path artifacts zip-path))
  (define checksum-file (checksum-path zip))
  (define size (and (file-exists? zip) (check-asset-size zip)))
  (define checksum (and size
                        (file-exists? checksum-file)
                        (check-asset-size checksum-file)
                        (string-trim (file->string checksum-file))))
  (define actual (and checksum (call-with-input-file zip sha1)))
  (define file (file-name zip))
  (define url (download-url repository tag file))
  (cond
    [(not size) (refuse "~a: no zip at ~a" name zip)]
    [(not checksum) (refuse "~a: no ~a beside the zip" name checksum-file)]
    [(not (string=? checksum actual))
     (refuse "~a holds ~a, but the zip's sha1 is ~a" checksum-file checksum actual)]
    [else
     (copy-into zip out)
     (copy-into checksum-file out)
     (values (hasheq 'name name
                     'file file
                     'url url
                     'size size
                     'sha256 (sha256-hex zip)
                     'checksum checksum)
             (zip-catalog-entry name url zip))]))

(define (attached-source root sources-dir out file)
  (define tarball (build-path sources-dir file))
  (match-define (list pinned-sha256 upstream) (hash-ref (pinned-sources root) file))
  (define size (and (file-exists? tarball) (check-asset-size tarball)))
  (define actual (and size (sha256-hex tarball)))
  (cond
    [(not size) (refuse "~a: no source tarball at ~a" file tarball)]
    [(not (equal? actual pinned-sha256))
     (refuse "~a has sha256 ~a; scripts/platform/sources.txt pins ~a" tarball actual pinned-sha256)]
    [else
     (copy-into tarball out)
     (hasheq 'file file 'size size 'sha256 actual 'upstream upstream)]))

(define (torch-entry root repository tag commit)
  (catalog-entry "torch"
                 (format "https://github.com/~a.git?path=torch#~a" repository tag)
                 #:checksum commit
                 #:dependencies (info-dependencies (torch-info root))))

(define (carried-entry previous-catalog name)
  (or (hash-ref previous-catalog name #f)
      (refuse "the previous catalog-entry.rktd has no entry for ~a" name)))

(define (built-natives root g repository tag artifacts sources-dir out)
  (define-values (packages entries)
    (for/lists (packages entries) ([name (in-list (group-packages g))]
                                   [zip (in-list (group-zips g))])
      (built-package #:repository repository #:tag tag #:artifacts artifacts #:out out
                     #:name name #:zip zip)))
  (values (hasheq 'natives-tag tag
                  'platform-packages packages
                  'sources (for/list ([file (in-list (group-sources g))])
                             (attached-source root sources-dir out file)))
          entries))

(define (carried-natives g natives-tag previous previous-catalog)
  (match-define (hash-table ['platform-packages packages] ['sources sources] [_ _] ...)
    (hash-ref (hash-ref previous 'natives) (group-name g)))
  (values (hasheq 'natives-tag natives-tag
                  'platform-packages packages
                  'sources sources)
          (map (λ (name) (carried-entry previous-catalog name)) (group-packages g))))

(define (write-sha256sums out)
  (define files
    (sort (for/list ([f (in-list (directory-list out))]
                     #:unless (equal? (path->string f) "SHA256SUMS"))
            (path->string f))
          string<?))
  (display-lines-to-file (for/list ([f (in-list files)])
                           (format "~a  ~a" (sha256-hex (build-path out f)) f))
                         (build-path out "SHA256SUMS")
                         #:exists 'truncate))

(define/contract (assemble root checked plan
                           #:repository repository
                           #:commit commit
                           #:artifacts artifacts
                           #:sources sources-dir
                           #:previous previous
                           #:previous-catalog previous-catalog
                           #:out out)
  (-> path-string? hash? (hash/c symbol? (or/c #f string?))
      #:repository string?
      #:commit string?
      #:artifacts (or/c #f path-string?)
      #:sources path-string?
      #:previous (or/c #f jsexpr?)
      #:previous-catalog (or/c #f hash?)
      #:out path-string?
      jsexpr?)
  (match-define (hash-table ['tag tag] ['version version] ['natives checked-natives]) checked)
  (make-directory* out)
  (define-values (natives catalog)
    (for/fold ([natives (hasheq)]
               [catalog (hash "torch" (torch-entry root repository tag commit))])
              ([g (in-list (release-groups root))])
      (define name (group-name g))
      (define carried-from (hash-ref plan name))
      (define-values (assets entries)
        (cond
          [carried-from (carried-natives g carried-from previous previous-catalog)]
          [artifacts (built-natives root g repository tag artifacts sources-dir out)]
          [else (refuse "this release builds the ~a natives, but there are no build artifacts" name)]))
      (values (hash-set natives name
                        (for/fold ([merged assets]) ([(key value) (in-hash (hash-ref checked-natives name))])
                          (hash-set merged key value)))
              (for/fold ([catalog catalog]) ([package (in-list (group-packages g))]
                                             [entry (in-list entries)])
                (hash-set catalog package entry)))))
  (define manifest
    (hasheq 'tag tag 'commit commit 'version version 'natives natives))
  (with-output-to-file (build-path out "catalog-entry.rktd") #:exists 'truncate
    (λ () (pretty-write catalog)))
  (with-output-to-file (build-path out "manifest.json") #:exists 'truncate
    (λ () (write-json manifest #:indent 2) (newline)))
  (write-sha256sums out)
  (for ([f (in-list (directory-list out #:build? #t))])
    (check-asset-size f))
  manifest)

(define (megabytes bytes)
  (real->decimal-string (/ bytes 1e6) 1))

(define (built? natives tag)
  (equal? (hash-ref natives 'natives-tag) tag))

(define (natives-paragraph name natives tag)
  (match-define (hash-table ['native-version version]
                            ['natives-tag natives-tag]
                            ['platform-packages packages]
                            [_ _] ...)
    natives)
  (define label (string-upcase (symbol->string name)))
  (if (built? natives tag)
      (format "This release builds the ~a packages, version ~a:\n\n~a"
              label
              version
              (string-append*
               (for/list ([p (in-list packages)])
                 (format "- `~a`, ~a MB\n" (hash-ref p 'file) (megabytes (hash-ref p 'size))))))
      (format (string-append
               "The ~a packages, version ~a, are unchanged since ~a. Their catalog entries keep"
               " pointing at that release's assets, beside which their LGPL sources are"
               " attached.\n")
              label version natives-tag)))

(define (sources-paragraph groups tag)
  (define sources
    (remove-duplicates
     (append-map (λ (natives) (hash-ref natives 'sources))
                 (filter (λ (natives) (built? natives tag)) groups))))
  (if (null? sources)
      '()
      (list
       (string-append
        "The sources of the LGPL libraries in the packages built here are attached:\n\n"
        (string-append*
         (for/list ([s (in-list sources)])
           (format "- `~a`, from ~a\n" (hash-ref s 'file) (hash-ref s 'upstream))))))))

(define/contract (release-notes template manifest)
  (-> path-string? jsexpr? string?)
  (match-define (hash-table ['tag tag] ['version version] ['natives natives] [_ _] ...) manifest)
  (define names (sort (hash-keys natives) symbol<?))
  (define groups (map (λ (name) (hash-ref natives name)) names))
  (define paragraphs
    (append (map (λ (name group) (natives-paragraph name group tag)) names groups)
            (sources-paragraph groups tag)))
  (define fields
    (hash "tag" tag
          "version" version
          "abi-stamp" (hash-ref (car groups) 'abi-stamp)
          "natives" (string-join paragraphs "\n")))
  (regexp-replace* #px"\\{\\{([a-z-]+)\\}\\}"
                   (file->string template)
                   (λ (all name)
                     (hash-ref fields name (λ () (refuse "~a: no field ~a" template all))))))
