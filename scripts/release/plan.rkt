#lang racket/base
(require (only-in json jsexpr?)
         (only-in racket/contract/base -> cons/c hash/c listof or/c)
         (only-in racket/contract/region define/contract)
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in racket/string string-join)
         (only-in version/utils version<?)
         (only-in "checks.rkt" torch-minimums)
         (only-in "groups.rkt" cpu-group? group-name group-packages group? refuse release-groups))

(provide plan-outputs
         release-plan)

(define (bump-advice g)
  (define skeletons
    (string-join (map (λ (name) (format "pkgs/~a/info.rkt" name)) (group-packages g)) " and "))
  (if (cpu-group? g)
      (format "bump native-version in torch/info.rkt, torch's #:platform deps and ~a" skeletons)
      (format "bump version in ~a" skeletons)))

(define (carried-tag g natives previous)
  (define name (group-name g))
  (match-define (hash-table ['native-version native-version]
                            ['abi-stamp stamp]
                            ['natives-inputs inputs])
    natives)
  (match previous
    [#f #f]
    [(hash-table ['native-version (? string? released)]
                 ['abi-stamp (? string? released-stamp)]
                 ['natives-inputs (? string? released-inputs)]
                 ['natives-tag (? string? natives-tag)]
                 [_ _] ...)
     (cond
       [(version<? native-version released)
        (refuse "the ~a natives' version ~a is older than ~a, released at ~a"
                name native-version released natives-tag)]
       [(version<? released native-version) #f]
       [(not (string=? stamp released-stamp))
        (refuse
         "the ABI stamp is ~a, but the ~a natives released at ~a have ~a and the same version, ~a; ~a"
         stamp name natives-tag released-stamp native-version (bump-advice g))]
       [(not (string=? inputs released-inputs))
        (refuse
         (string-append
          "the ~a natives' inputs (scripts/release/release.rktd) changed since ~a, but their"
          " version is still ~a; ~a")
         name natives-tag native-version (bump-advice g))]
       [else natives-tag])]
    [_
     (refuse (string-append
              "the previous manifest.json's ~a natives need the strings native-version, abi-stamp,"
              " natives-inputs and natives-tag; they have ~s")
             name previous)]))

(define (check-built-minimums root g version)
  (for ([minimum (in-list (torch-minimums root g))])
    (match-define (cons name wanted) minimum)
    (unless (equal? wanted version)
      (refuse (string-append "this release builds ~a, whose info.rkt depends on torch at #:version ~s;"
                             " it must ask for torch/info.rkt's version ~s")
              name wanted version))))

(define (previous-natives previous tag version)
  (match previous
    [#f (hasheq)]
    [(hash-table ['tag (? string? released-tag)]
                 ['version (? string? released-version)]
                 ['natives (? hash? natives)]
                 [_ _] ...)
     (cond
       [(version<? version released-version)
        (refuse "version ~a is older than ~a, released at ~a" version released-version released-tag)]
       [(string=? tag released-tag)
        (refuse "~a is the previous release's tag already" tag)]
       [else natives])]
    [_
     (refuse (string-append "the previous manifest.json needs the strings tag and version, and a"
                            " natives table; it has ~s")
             previous)]))

(define/contract (release-plan root checked previous)
  (-> path-string? hash? (or/c #f jsexpr?) (hash/c symbol? (or/c #f string?)))
  (match-define (hash-table ['tag tag] ['version version] ['natives natives]) checked)
  (define released (previous-natives previous tag version))
  (for/hasheq ([g (in-list (release-groups root))])
    (define name (group-name g))
    (define carried-from (carried-tag g (hash-ref natives name) (hash-ref released name #f)))
    (unless carried-from
      (check-built-minimums root g version))
    (values name carried-from)))

(define/contract (plan-outputs checked plan)
  (-> hash? (hash/c symbol? (or/c #f string?)) (listof (cons/c symbol? string?)))
  (match-define (hash-table ['tag tag] ['version version] ['natives natives]) checked)
  (list* (cons 'tag tag)
         (cons 'version version)
         (append*
          (for/list ([name (in-list (sort (hash-keys plan) symbol<?))])
            (define carried-from (hash-ref plan name))
            (define group (hash-ref natives name))
            (define (output key value)
              (cons (string->symbol (format "~a-~a" name key)) value))
            (list (output 'build (if carried-from "false" "true"))
                  (output 'natives-tag (or carried-from tag))
                  (output 'native-version (hash-ref group 'native-version))
                  (output 'abi-stamp (hash-ref group 'abi-stamp))
                  (output 'natives-inputs (hash-ref group 'natives-inputs)))))))
