#lang racket/base

(require (only-in racket/cmdline command-line)
         (only-in racket/string string-join))

(provide write-frozen!)

(define (write-frozen! program paths write!
                       #:arguments [arguments (current-command-line-arguments)])
  (define force? #f)
  (command-line #:program program
                #:argv arguments
                #:once-each
                [("--force") "replace the committed files" (set! force? #t)]
                #:args ()
                (void))
  (define committed (filter file-exists? paths))
  (unless (or force? (null? committed))
    (raise-user-error (string->symbol program)
                      "refusing to overwrite ~a; pass --force"
                      (string-join (map path->string committed) ", ")))
  (write!))
