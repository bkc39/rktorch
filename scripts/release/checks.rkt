#lang racket/base
(require (only-in racket/contract/base -> cons/c hash/c list/c listof or/c)
         (only-in racket/contract/region define/contract)
         (only-in racket/dict in-dict)
         (only-in racket/file file->lines file->string file->value)
         (only-in racket/list filter-map filter-not remove-duplicates)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/string string-prefix? string-split)
         (only-in setup/getinfo get-info/full)
         (only-in version/utils valid-version? version<?)
         (only-in "../../nix/racket-deps/racket-deps.rkt"
                  dep-name dep-option info-dependencies info-version platform-packages)
         (only-in "groups.rkt"
                  cpu-group? group-name group-packages group? refuse release-groups release-sources))

(provide abi-stamp
         check-release
         pinned-sources
         torch-info
         torch-minimums)

(define/contract (torch-info root)
  (-> path-string? procedure?)
  (or (get-info/full (build-path root "torch"))
      (refuse "~a has no torch/info.rkt" root)))

(define (flake-version root)
  (define flake (build-path root "flake.nix"))
  (match (regexp-match #px"(?m:^\\s*version = \"([^\"]*)\";)" (file->string flake))
    [(list _ version) version]
    [#f (refuse "~a declares no version = \"...\";" flake)]))

(define/contract (abi-stamp root)
  (-> path-string? string?)
  (define file (build-path root "torch" "foreign" "raw" "abi-stamp.rktd"))
  (match (file->value file)
    [(? string? stamp) stamp]
    [v (refuse "~a holds ~s, not an ABI stamp string" file v)]))

(define (platform-dep-names info)
  (sort (remove-duplicates
         (filter-map (match-lambda
                       [(list (? string? name) _ ... '#:platform _ _ ...) name]
                       [_ #f])
                     (info-dependencies info)))
        string<?))

(define (skeleton-names root)
  (define pkgs (build-path root "pkgs"))
  (for/list ([dir (in-list (directory-list pkgs))]
             #:when (file-exists? (build-path pkgs dir "info.rkt")))
    (path->string dir)))

(define (check-one-zip-each root groups)
  (define zipped
    (for*/list ([g (in-list groups)]
                [name (in-list (group-packages g))])
      (cons name (group-name g))))
  (define skeletons (skeleton-names root))
  (define missing
    (for/list ([(name _group) (in-dict zipped)]
               #:unless (member name skeletons))
      name))
  (unless (null? missing)
    (refuse "scripts/release/release.rktd builds ~s; pkgs/ has no such skeleton" missing))
  (for ([name (in-list skeletons)])
    (match (for/list ([(package group) (in-dict zipped)]
                      #:when (string=? package name))
             group)
      [(list _) (void)]
      [found
       (refuse "pkgs/~a needs one zip in one group of scripts/release/release.rktd; it has ~a: ~s"
               name (length found) found)])))

(define (check-cpu-packages root groups)
  (define declared (platform-dep-names (torch-info root)))
  (define cpu (findf cpu-group? groups))
  (define built (sort (group-packages cpu) string<?))
  (unless (equal? built declared)
    (refuse (string-append "scripts/release/release.rktd's cpu group builds ~s;"
                           " torch/info.rkt's #:platform deps name ~s")
            built declared)))

(define/contract (pinned-sources root)
  (-> path-string? (hash/c string? (list/c string? string?)))
  (for/fold ([pinned (hash)])
            ([line (in-list (file->lines (build-path root "scripts" "platform" "sources.txt")))])
    (match (string-split line)
      [(list sha256 file url) #:when (not (string-prefix? line "#"))
       (hash-set pinned file (list sha256 url))]
      [_ pinned])))

(define tag-suffix #px"^(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?$")

(define (tag-names-version? tag version)
  (define prefix (string-append "v" version))
  (and (string-prefix? tag prefix)
       (regexp-match? tag-suffix (substring tag (string-length prefix)))))

(define (skeleton-info root name)
  (get-info/full (build-path root "pkgs" name)))

(define/contract (torch-minimums root g)
  (-> path-string? group? (listof (cons/c string? (or/c #f string?))))
  (for*/list ([name (in-list (group-packages g))]
              [dep (in-list (info-dependencies (skeleton-info root name)))]
              #:when (equal? (dep-name dep) "torch"))
    (cons name (dep-option dep '#:version))))

(define (check-torch-minimums root g version)
  (for ([minimum (in-list (torch-minimums root g))])
    (match-define (cons name wanted) minimum)
    (unless (and wanted (valid-version? wanted) (not (version<? version wanted)))
      (refuse (string-append "pkgs/~a/info.rkt depends on torch at #:version ~s; it needs one no"
                             " newer than torch/info.rkt's version ~s")
              name wanted version))))

(define (group-version root g)
  (define versions
    (for/list ([name (in-list (group-packages g))])
      (info-version 'release (skeleton-info root name) (build-path root "pkgs" name) 'version)))
  (match (remove-duplicates versions)
    [(list version) version]
    [_ (refuse "the ~a group's packages must share one version: ~s are ~s"
               (group-name g) (group-packages g) versions)]))

(define/contract (check-release root tag)
  (-> path-string? (or/c #f string?) (hash/c symbol? (or/c string? hash?)))
  (define torch-dir (build-path root "torch"))
  (define info (torch-info root))
  (define version (info-version 'release info torch-dir 'version))
  (define flake (flake-version root))
  (define pinned (pinned-sources root))
  (define groups (release-groups root))
  (define unpinned
    (filter-not (λ (source) (hash-has-key? pinned source)) (release-sources root)))
  (cond
    [(and tag (not (tag-names-version? tag version)))
     (refuse "tag ~a does not name torch/info.rkt's version ~a (want v~a, or v~a-<suffix>)"
             tag version version version)]
    [(not (string=? flake version))
     (refuse "flake.nix has version ~s; torch/info.rkt has version ~s" flake version)]
    [(pair? unpinned)
     (refuse "scripts/release/release.rktd attaches ~s, which scripts/platform/sources.txt does not pin"
             unpinned)]
    [else
     (check-one-zip-each root groups)
     (check-cpu-packages root groups)
     (platform-packages torch-dir (build-path root "pkgs"))
     (define stamp (abi-stamp root))
     (hasheq 'tag (or tag (string-append "v" version))
             'version version
             'natives (for/hasheq ([g (in-list groups)])
                        (check-torch-minimums root g version)
                        (values (group-name g)
                                (hasheq 'native-version (group-version root g)
                                        'abi-stamp stamp))))]))
