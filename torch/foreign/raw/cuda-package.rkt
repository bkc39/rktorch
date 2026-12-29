#lang racket/base

(require (only-in racket/contract/base -> listof or/c) ;; noqa
         (only-in racket/match match match-define)
         (only-in "../../private/contract.rkt" define/checked-out))

(define cuda-collection "torch-native-cuda")

(define/checked-out cuda-package string? "torch-cuda-x86_64-linux")

(define cuda-platforms '("x86_64-linux" "x86_64-linux-natipkg"))

(define packages
  (hash cuda-collection cuda-package
        "torch-native-cuda-libs" "torch-cuda-libs-x86_64-linux"
        "torch-native-cudnn" "torch-cudnn-x86_64-linux"))

(define/checked-out (cuda-platform? subpath)
  (-> path-for-some-system? boolean?)
  (and (member (path->string subpath) cuda-platforms) #t))

(define/checked-out (collection-file collection file)
  (-> string? string? (or/c path? #f))
  (define path (collection-file-path file collection #:fail (lambda (_) #f)))
  (and path (file-exists? path) path))

(define manifest-name "preload.rktd")

(define/checked-out (cuda-directory-file shim)
  (-> string? (or/c path? #f))
  (or (collection-file cuda-collection shim) (collection-file cuda-collection manifest-name)))

(define/checked-out (preload-manifest directory)
  (-> path? (or/c path? #f))
  (define manifest (build-path directory manifest-name))
  (and (file-exists? manifest) manifest))

(define (malformed manifest detail)
  (error 'torch
         (string-append "~a is malformed: ~a\n"
                        "  It must hold one list of (\"collection\" \"file\") entries.\n"
                        "  Reinstall ~a.")
         manifest detail cuda-package))

(define (read-manifest manifest)
  (with-handlers ([exn:fail:read? (lambda (e) (malformed manifest (exn-message e)))])
    (call-with-input-file manifest
      (lambda (in)
        (define entries (read in))
        (if (eof-object? (read in))
            entries
            (malformed manifest "it holds more than one datum"))))))

(define (manifest-entries manifest)
  (match (read-manifest manifest)
    [(and entries (list (list (pregexp #px"^[\\w-]+$") (pregexp #px"^\\w[^\\s/]*$")) ...)) entries]
    [other (malformed manifest (format "~s is not a list of entries" other))]))

(define/checked-out (preload-files manifest)
  (-> path? (listof path?))
  (for/list ([entry (in-list (manifest-entries manifest))])
    (match-define (list collection file) entry)
    (or (collection-file collection file)
        (error 'torch "~a" (missing-reason collection file)))))

(define (missing-reason collection file)
  (match (hash-ref packages collection #f)
    [#f (format "the CUDA install is incomplete: collection ~a has no ~a" collection file)]
    [package (format "the CUDA install is incomplete: package ~a has no ~a" package file)]))

(define/checked-out (incomplete-package-reason directory shim)
  (-> path? string? (or/c string? #f))
  (define manifest (preload-manifest directory))
  (cond
    [(not (file-exists? (build-path directory shim))) (missing-reason cuda-collection shim)]
    [(not manifest) (missing-reason cuda-collection manifest-name)]
    [else
     (for/or ([entry (in-list (manifest-entries manifest))])
       (match-define (list collection file) entry)
       (and (not (collection-file collection file)) (missing-reason collection file)))]))
