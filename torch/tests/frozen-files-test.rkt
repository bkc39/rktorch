#lang racket/base

(module+ test
  (require (only-in racket/file display-to-file file->string)
           rackunit
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/frozen-files.rkt" write-frozen!))

  (test-case "a committed file is replaced only with --force"
    (with-temporary-directory (dir #:template "frozen-~a")
      (define path (build-path dir "keys.rktd"))
      (define (record! text . flags)
        (parameterize ([current-command-line-arguments (list->vector flags)])
          (write-frozen! "record" (list path)
                         (lambda () (display-to-file text path #:exists 'truncate)))))
      (record! "first")
      (check-exn #rx"refusing to overwrite .*keys.rktd" (lambda () (record! "second")))
      (check-equal? (file->string path) "first")
      (record! "third" "--force")
      (check-equal? (file->string path) "third"))))
