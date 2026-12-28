#lang racket/base

(require (only-in racket/match match match-define))

(provide collection-file
         cuda-collection
         cuda-package
         cuda-platform?
         incomplete-package-reason
         preload-files
         preload-manifest)

(define cuda-collection "torch-native-cuda")

(define cuda-package "torch-cuda-x86_64-linux")

(define cuda-platforms '("x86_64-linux" "x86_64-linux-natipkg"))

(define packages
  (hash cuda-collection cuda-package
        "torch-native-cuda-libs" "torch-cuda-libs-x86_64-linux"
        "torch-native-cudnn" "torch-cudnn-x86_64-linux"))

(define (cuda-platform? subpath)
  (and (member (path->string subpath) cuda-platforms) #t))

(define (collection-file collection file)
  (define path (collection-file-path file collection #:fail (lambda (_) #f)))
  (and path (file-exists? path) path))

(define manifest-name "preload.rktd")

(define (preload-manifest directory)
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

(define (check-entry manifest entry)
  (match entry
    [(list (pregexp #px"^[\\w-]+$") (pregexp #px"^\\w[^\\s/]*$")) entry]
    [_ (malformed manifest (format "~s is not an entry" entry))]))

(define (manifest-entries manifest)
  (match (read-manifest manifest)
    [(? list? entries) (for/list ([e (in-list entries)]) (check-entry manifest e))]
    [other (malformed manifest (format "~s is not a list" other))]))

(define (preload-files manifest)
  (for/list ([entry (in-list (manifest-entries manifest))])
    (match-define (list collection file) entry)
    (or (collection-file collection file)
        (error 'torch "~a" (missing-reason collection file)))))

(define (missing-reason collection file)
  (match (hash-ref packages collection #f)
    [#f (format "the CUDA install is incomplete: collection ~a has no ~a" collection file)]
    [package (format "the CUDA install is incomplete: package ~a has no ~a" package file)]))

(define (incomplete-package-reason directory)
  (match (preload-manifest directory)
    [#f (missing-reason cuda-collection manifest-name)]
    [manifest
     (for/or ([entry (in-list (manifest-entries manifest))])
       (match-define (list collection file) entry)
       (and (not (collection-file collection file)) (missing-reason collection file)))]))
