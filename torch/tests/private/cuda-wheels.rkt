#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in file/zip zip)
         (only-in racket/file file->bytes make-directory* write-to-file)
         (only-in racket/match match-define)
         (only-in "../../foreign/raw/cuda-package.rkt"
                  cuda-wheel
                  cuda-wheel-members
                  member-file
                  wheel-directory
                  wheel-member
                  wheel-member-path
                  wheel-member-size)
         (only-in "../../private/util.rkt" with-temporary-directory))

(provide archived-wheel
         download-names
         place-wheel!
         unarchived-wheel
         wheel->datum
         write-manifest!)

(define (library-member file size)
  (wheel-member (string-append "nvidia/cu13/lib/" file) size))

(define (unarchived-wheel name version . files)
  (cuda-wheel name version "https://example.org/x.whl" (make-string 64 #\0) 1
              (for/list ([file (in-list files)])
                (library-member file (string-length file)))))

(define (zipped files)
  (with-temporary-directory (dir)
    (define library (build-path dir "nvidia" "cu13" "lib"))
    (make-directory* library)
    (for ([file (in-list (cons "libunlisted.so" files))])
      (call-with-output-file (build-path library file)
        (lambda (out) (write-string file out))))
    (parameterize ([current-directory dir])
      (zip "x.whl" "nvidia")
      (file->bytes "x.whl"))))

(define (archived-wheel name version . files)
  (define body (zipped files))
  (define wheel (apply unarchived-wheel name version files))
  (values (struct-copy cuda-wheel wheel
                       [sha256 (bytes->hex-string (sha256-bytes body))]
                       [size (bytes-length body)])
          body))

(define (wheel->datum wheel)
  (match-define (cuda-wheel name version url sha256 size members) wheel)
  `(,name (version ,version) (url ,url) (sha256 ,sha256) (size ,size)
          (members ,@(for/list ([member (in-list members)])
                       (list (wheel-member-path member) (wheel-member-size member))))))

(define (write-manifest! directory wheels)
  (make-directory* directory)
  (define file (build-path directory "preload.rktd"))
  (write-to-file (map wheel->datum wheels) file #:exists 'truncate)
  file)

(define (place-wheel! wheel [scope 'user])
  (define directory (wheel-directory scope wheel))
  (make-directory* directory)
  (for ([member (in-list (cuda-wheel-members wheel))])
    (call-with-output-file (member-file directory member) #:exists 'truncate
      (lambda (out) (file-truncate out (wheel-member-size member)))))
  directory)

(define (download-names root)
  (define directory (build-path root "torch-cuda"))
  (if (directory-exists? directory)
      (for*/list ([path (in-list (directory-list directory))]
                  [name (in-value (path->string path))]
                  #:unless (regexp-match? #rx"[.]lock$" name))
        name)
      '()))
