#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in file/unzip make-filesystem-entry-reader unzip)
         (only-in torch/private/download download-cached)
         (only-in torch/private/util cache-dir with-temporary-directory))

(provide call-with-names-data)

(define url "https://download.pytorch.org/tutorial/data.zip")
(define sha256 "fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5")

(define (published? path)
  (string=? sha256 (bytes->hex-string (call-with-input-file path sha256-bytes))))

(define (names-archive)
  (define archive
    (download-cached 'names (cache-dir "RKTORCH_NAMES_DIR" "names") "data.zip" url
                     #:valid? published?))
  (unless (published? archive)
    (raise-user-error
     'names "the cached data.zip is not PyTorch's; delete it to fetch it again\n  file: ~a"
     archive))
  archive)

(define (call-with-names-data proc)
  (define archive (names-archive))
  (with-temporary-directory (dir)
    (unzip archive (make-filesystem-entry-reader #:dest dir))
    (proc (build-path dir "data" "names"))))

(module+ test
  (require (only-in racket/file display-to-file file->string)
           (only-in rackunit check-equal? check-exn test-case))

  (test-case "a damaged cached archive is an error that names the file"
    (with-temporary-directory (dir)
      (define cached (build-path dir "data.zip"))
      (display-to-file "cut short" cached)
      (define message
        (regexp (string-append "names: the cached data.zip is not PyTorch's; "
                               "delete it to fetch it again\n  file: "
                               (regexp-quote (path->string cached)))))
      (parameterize ([current-environment-variables (make-environment-variables)])
        (putenv "RKTORCH_NAMES_DIR" (path->string dir))
        (check-exn message (lambda () (call-with-names-data void))))
      (check-equal? (file->string cached) "cut short"))))
