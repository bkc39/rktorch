#lang racket/base
(require (only-in file/sha1 bytes->hex-string)
         (only-in racket/contract/base -> listof)
         (only-in racket/contract/region define/contract)
         (only-in racket/list filter-not)
         (only-in racket/match match match-define)
         (only-in racket/string string-join string-prefix? string-split string-suffix?)
         (only-in racket/system system*)
         (only-in "groups.rkt" group group-excluded group-inputs group-name group? refuse release-groups))

(provide natives-input?
         natives-inputs
         natives-inputs-digest
         with-natives-inputs)

(define (excluded? path excluded)
  (for/or ([entry (in-list excluded)])
    (if (string-suffix? entry "/")
        (string-prefix? path entry)
        (string=? path entry))))

(define (ls-tree-path line)
  (match (string-split line "\t")
    [(list _ path) path]
    [_ (refuse "git ls-tree printed ~s, not <mode> <type> <object>\\t<path>" line)]))

(define (tracked? path entry)
  (or (string=? path entry) (string-prefix? path (string-append entry "/"))))

(define/contract (natives-input? g path)
  (-> group? string? boolean?)
  (and (ormap (λ (entry) (tracked? path entry)) (group-inputs g))
       (not (excluded? path (group-excluded g)))))

(define/contract (natives-inputs-digest lines inputs excluded)
  (-> (listof string?) (listof string?) (listof string?) string?)
  (define paths (map ls-tree-path lines))
  (define (stale entries matches?)
    (filter-not (λ (entry) (for/or ([path (in-list paths)]) (matches? path entry))) entries))
  (define untracked-inputs (stale inputs tracked?))
  (define stale-excludes (stale excluded (λ (path entry) (excluded? path (list entry)))))
  (cond
    [(pair? untracked-inputs)
     (refuse "scripts/release/release.rktd names ~s as natives' inputs, but git tracks no such path"
             untracked-inputs)]
    [(pair? stale-excludes)
     (refuse "scripts/release/release.rktd excludes ~s from the natives' inputs, but git tracks no such file"
             stale-excludes)]
    [else
     (define kept
       (for/list ([line (in-list lines)]
                  [path (in-list paths)]
                  #:unless (excluded? path excluded))
         line))
     (bytes->hex-string (sha256-bytes (string->bytes/utf-8 (string-join kept "\n"))))]))

(define/contract (natives-inputs root g)
  (-> path-string? group? string?)
  (match-define (group _ _ _ inputs excluded) g)
  (define git (find-executable-path "git"))
  (define out (open-output-string))
  (define listed?
    (and git
         (parameterize ([current-directory root]
                        [current-output-port out])
           (apply system* git "ls-tree" "-r" "HEAD" "--" inputs))))
  (cond
    [(not listed?)
     (refuse "git ls-tree -r HEAD -- ~a failed in ~a" (string-join inputs " ") root)]
    [else
     (natives-inputs-digest (string-split (get-output-string out) "\n") inputs excluded)]))

(define/contract (with-natives-inputs root checked)
  (-> path-string? hash? hash?)
  (define digested
    (for/fold ([natives (hash-ref checked 'natives)])
              ([g (in-list (release-groups root))])
      (hash-update natives (group-name g) (λ (n) (hash-set n 'natives-inputs (natives-inputs root g))))))
  (hash-set checked 'natives digested))
