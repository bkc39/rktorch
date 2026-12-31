#lang racket/base
(require (only-in file/sha1 bytes->hex-string)
         (only-in json jsexpr?)
         (only-in racket/contract/base -> listof)
         (only-in racket/contract/region define/contract)
         (only-in racket/file file->string)
         (only-in racket/match match match-define)
         (only-in racket/string string-trim)
         (only-in "../platform/catalog-entry.rkt" checksum-path)
         (only-in "github.rkt" download-root download-url)
         (only-in "groups.rkt" refuse))

(provide carried-source-urls
         check-carried
         natives-root)

(define (released-package natives name)
  (match natives
    [(hash-table ['platform-packages (? list? packages)]
                 ['natives-tag (? string?)]
                 ['sources (? list?)]
                 [_ _] ...)
     (findf (λ (package) (equal? (hash-ref package 'name #f) name)) packages)]
    [_ (refuse (string-append "natives in the manifest.json need a natives-tag string and"
                              " platform-packages and sources lists; they have ~s")
               natives)]))

(define (released-natives manifest name)
  (match manifest
    [(hash-table ['natives (? hash? groups)] [_ _] ...)
     (or (for/first ([natives (in-hash-values groups)]
                     #:when (released-package natives name))
           natives)
         (refuse "the manifest.json has no platform package ~a" name))]
    [_ (refuse "the manifest.json has no natives table")]))

(define/contract (natives-root manifest repository name)
  (-> jsexpr? string? string? string?)
  (download-root repository (hash-ref (released-natives manifest name) 'natives-tag)))

(define/contract (check-carried manifest catalog name zip)
  (-> jsexpr? hash? string? path-string? void?)
  (define package (released-package (released-natives manifest name) name))
  (define released-sha256 (hash-ref package 'sha256 #f))
  (define released-checksum (hash-ref (hash-ref catalog name (hash)) 'checksum #f))
  (define checksum-file (checksum-path zip))
  (define sha256 (bytes->hex-string (call-with-input-file zip sha256-bytes)))
  (define checksum (string-trim (file->string checksum-file)))
  (cond
    [(not released-sha256)
     (refuse "the previous manifest.json's ~a entry has no sha256" name)]
    [(not released-checksum)
     (refuse "the previous catalog-entry.rktd has no checksum for ~a" name)]
    [(not (string=? sha256 released-sha256))
     (refuse "~a has sha256 ~a, but the previous manifest.json released ~a" zip sha256 released-sha256)]
    [(not (string=? checksum released-checksum))
     (refuse "~a holds ~a, but the previous catalog-entry.rktd's ~a checksum is ~a"
             checksum-file checksum name released-checksum)]
    [else (void)]))

(define/contract (carried-source-urls manifest repository name)
  (-> jsexpr? string? string? (listof string?))
  (match-define (hash-table ['natives-tag natives-tag] ['sources sources] [_ _] ...)
    (released-natives manifest name))
  (for/list ([source (in-list sources)])
    (match source
      [(hash-table ['file (? string? file)] [_ _] ...) (download-url repository natives-tag file)]
      [_ (refuse "a source in the previous manifest.json has no file: ~s" source)])))
