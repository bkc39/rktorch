#lang racket/base
(require (only-in racket/contract/base -> listof)
         (only-in racket/contract/region define/contract)
         (only-in racket/file file->list)
         (only-in racket/list append-map check-duplicates remove-duplicates)
         (only-in racket/match match)
         (only-in racket/path file-name-from-path))

(provide cpu-group?
         (struct-out group)
         group-packages
         refuse
         release-groups
         release-sources)

(define (refuse message . args)
  (apply raise-user-error 'release message args))

(struct group (name zips sources inputs excluded))

(define (data-file root)
  (build-path root "scripts" "release" "release.rktd"))

(define (datum->group datum)
  (match datum
    [`(natives ,(? symbol? name)
               (zips ,(? string? zips) ..1)
               (lgpl-sources ,(? string? sources) ...)
               (inputs ,(? string? inputs) ..1)
               (inputs-exclude ,(? string? excluded) ...))
     (group name zips sources inputs excluded)]
    [_ #f]))

(define/contract (release-groups root)
  (-> path-string? (listof group?))
  (define groups (map datum->group (file->list (data-file root))))
  (cond
    [(not (andmap values groups))
     (refuse (string-append
              "~a: expected (natives <group> (zips <zip> ...+) (lgpl-sources <file> ...)"
              " (inputs <path> ...+) (inputs-exclude <path> ...)) ...")
             (data-file root))]
    [(or (not (memq 'cpu (map group-name groups))) (check-duplicates groups eq? #:key group-name))
     (refuse "~a: expected one cpu group and no group twice, got ~s"
             (data-file root) (map group-name groups))]
    [else groups]))

(define/contract (release-sources root)
  (-> path-string? (listof string?))
  (remove-duplicates (append-map group-sources (release-groups root))))

(define (zip-package zip)
  (path->string (path-replace-extension (file-name-from-path zip) #"")))

(define/contract (group-packages g)
  (-> group? (listof string?))
  (map zip-package (group-zips g)))

(define/contract (cpu-group? g)
  (-> group? boolean?)
  (eq? (group-name g) 'cpu))
