#lang racket/base

(require (only-in racket/contract/base -> ->* listof or/c parameter/c) ;; noqa
         (only-in racket/lazy-require lazy-require)
         (only-in racket/match match match-define)
         (only-in racket/path file-name-from-path)
         (only-in "../../private/contract.rkt" define/checked-out))

(lazy-require [setup/dirs (find-share-dir)])

(provide (struct-out cuda-wheel)
         (struct-out wheel-member))

(define cuda-collection "torch-native-cuda")

(define/checked-out cuda-package string? "torch-cuda-x86_64-linux")

(define/checked-out fetch-command string? "racket -l torch/fetch-cuda")

(define cuda-platforms '("x86_64-linux" "x86_64-linux-natipkg"))

(define/checked-out (cuda-platform? subpath)
  (-> path-for-some-system? boolean?)
  (and (member (path->string subpath) cuda-platforms) #t))

(define/checked-out (collection-file collection file)
  (-> string? string? (or/c path? #f))
  (define path (collection-file-path file collection #:fail (lambda (_) #f)))
  (and path (file-exists? path) path))

(define manifest-name "preload.rktd")

(define/checked-out (installed-manifest)
  (-> (or/c path? #f))
  (collection-file cuda-collection manifest-name))

(define/checked-out (cuda-directory-file shim)
  (-> string? (or/c path? #f))
  (or (collection-file cuda-collection shim) (installed-manifest)))

(define/checked-out (preload-manifest directory)
  (-> path? (or/c path? #f))
  (define manifest (build-path directory manifest-name))
  (and (file-exists? manifest) manifest))

(struct cuda-wheel (name version url sha256 size members))
(struct wheel-member (path size))

(define (malformed manifest detail)
  (error 'torch
         (string-append "~a is malformed: ~a\n"
                        "  It must hold one list of wheels.\n"
                        "  Reinstall ~a.")
         manifest detail cuda-package))

(define (read-manifest manifest)
  (with-handlers ([exn:fail:read? (lambda (e) (malformed manifest (exn-message e)))])
    (call-with-input-file manifest
      (lambda (in)
        (define datum (read in))
        (if (eof-object? (read in))
            datum
            (malformed manifest "it holds more than one datum"))))))

(define (datum->wheel datum)
  (match datum
    [(list (and name (pregexp #px"^\\w[\\w-]*$"))
           (list 'version (and version (pregexp #px"^\\w[\\w.]*$")))
           (list 'url (? string? url))
           (list 'sha256 (and sha256 (pregexp #px"^[0-9a-f]{64}$")))
           (list 'size (? exact-positive-integer? size))
           (list 'members
                 (list (and paths (pregexp #px"^(?:\\w[^\\s/]*/)*\\w[^\\s/]*$"))
                       (? exact-positive-integer? sizes))
                 ...))
     (cuda-wheel name version url sha256 size (map wheel-member paths sizes))]
    [_ #f]))

(define/checked-out (manifest-wheels manifest)
  (-> path? (listof cuda-wheel?))
  (define data (read-manifest manifest))
  (unless (list? data)
    (malformed manifest (format "~s is not a list" data)))
  (for/list ([datum (in-list data)])
    (or (datum->wheel datum)
        (malformed manifest (format "~s is not a wheel" datum)))))

(define scope/c (or/c 'user 'installation))

(define (scope-root scope)
  (match scope
    ['user (find-system-path 'addon-dir)]
    ['installation (find-share-dir)]))

(define/checked-out current-cuda-root
  (parameter/c (-> scope/c (or/c path? #f)))
  (make-parameter scope-root))

(define/checked-out (wheel-directory scope wheel)
  (-> scope/c cuda-wheel? (or/c path? #f))
  (match-define (cuda-wheel name version _ _ _ _) wheel)
  (define root ((current-cuda-root) scope))
  (and root (build-path root "torch-cuda" (format "~a-~a" name version))))

(define/checked-out (member-file directory member)
  (-> path? wheel-member? path?)
  (build-path directory (file-name-from-path (wheel-member-path member))))

(define (holds-member? directory member)
  (define file (member-file directory member))
  (and (file-exists? file) (= (file-size file) (wheel-member-size member))))

(define/checked-out (holds-wheel? directory wheel)
  (-> path? cuda-wheel? boolean?)
  (for/and ([member (in-list (cuda-wheel-members wheel))])
    (holds-member? directory member)))

(define/checked-out (locate-wheel wheel [scopes '(user installation)])
  (->* [cuda-wheel?] [(listof scope/c)] (or/c path? #f))
  (for/or ([scope (in-list scopes)])
    (define directory (wheel-directory scope wheel))
    (and directory (holds-wheel? directory wheel) directory)))

(define (incomplete-reason detail . arguments)
  (string-append "the CUDA install is incomplete: " (apply format detail arguments)))

(define (missing-file-reason file)
  (incomplete-reason "package ~a has no ~a" cuda-package file))

(define (missing-wheel-reason wheel)
  (define directory (wheel-directory 'user wheel))
  (define members (cuda-wheel-members wheel))
  (define missing
    (or (for/first ([member (in-list members)]
                    #:unless (and directory (holds-member? directory member)))
          member)
        (car members)))
  (incomplete-reason "~a of ~a ~a is not downloaded; run `~a`"
                     (file-name-from-path (wheel-member-path missing))
                     (cuda-wheel-name wheel) (cuda-wheel-version wheel) fetch-command))

(define/checked-out (preload-files manifest)
  (-> path? (listof path?))
  (for*/list ([wheel (in-list (manifest-wheels manifest))]
              [directory (in-value (or (locate-wheel wheel)
                                       (error 'torch "~a" (missing-wheel-reason wheel))))]
              [member (in-list (cuda-wheel-members wheel))])
    (member-file directory member)))

(define/checked-out (incomplete-package-reason directory shim)
  (-> path? string? (or/c string? #f))
  (define manifest (preload-manifest directory))
  (cond
    [(not (file-exists? (build-path directory shim))) (missing-file-reason shim)]
    [(not manifest) (missing-file-reason manifest-name)]
    [else
     (for/first ([wheel (in-list (manifest-wheels manifest))]
                 #:unless (locate-wheel wheel))
       (missing-wheel-reason wheel))]))
