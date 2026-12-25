#lang racket/base

(module+ test
  (require (only-in json jsexpr->string string->jsexpr)
           (only-in racket/file file->bytes)
           (only-in racket/match match-define)
           (only-in threading ~>)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt" copy! dtype full-like with-no-grad)
           (only-in "../nn.rkt" BatchNorm1d Linear Sequential load-state! save-state! state-dict)
           (only-in "../nn/safetensors.rkt"
                    call-with-atomic-output-file read-safetensors safetensors-header
                    safetensors-metadata write-safetensors!)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/comparable.rkt" layer-bytes))

  (define-runtime-path master-file "master-save-state.safetensors")

  (define (fresh-model)
    (Sequential (Linear 3 2) (BatchNorm1d 2)))

  (define (fixture-model)
    (define net (fresh-model))
    (with-no-grad
      (for ([e (in-list (state-dict net))] [k (in-naturals 1)])
        (copy! (cdr e) (full-like (cdr e) (if (~> (cdr e) dtype (eq? 'int64)) k (* 1.5 k))))))
    net)

  (test-case "a file written by master's save-state! loads"
    (define net (fresh-model))
    (load-state! net master-file)
    (check-equal? (layer-bytes net) (layer-bytes (fixture-model))))

  (test-case "save-state! writes master's bytes, so master's load-state! reads them"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define path (build-path dir "m.safetensors"))
      (save-state! (fixture-model) path)
      (check-equal? (file->bytes path) (file->bytes master-file))))

  (test-case "__metadata__ is a string map, and load-state! reads past it"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define path (build-path dir "m.safetensors"))
      (define meta (hash "format" "rktorch-checkpoint" "version" "1"))
      (write-safetensors! 'test path (state-dict (fixture-model)) #:metadata meta)
      (define file (call-with-input-file* path read-safetensors))
      (check-equal? (safetensors-metadata file) meta)
      (check-false (hash-has-key? (safetensors-header file) '__metadata__))
      (check-false (safetensors-metadata (call-with-input-file* master-file read-safetensors)))
      (define net (fresh-model))
      (load-state! net path)
      (check-equal? (layer-bytes net) (layer-bytes (fixture-model)))))

  (define (directory-names dir)
    (sort (map path->string (directory-list dir)) string<?))

  (define longest-name
    (string-append (make-string (- 255 (string-length ".safetensors")) #\m) ".safetensors"))

  (test-case "a target name of 255 bytes saves, and a failed write leaves it and no temporary file"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define path (build-path dir longest-name))
      (save-state! (fixture-model) path)
      (check-equal? (file->bytes path) (file->bytes master-file))
      (check-exn #rx"half-way"
                 (lambda ()
                   (call-with-atomic-output-file path
                                                 (lambda (out)
                                                   (write-bytes #"partial" out)
                                                   (error 'test "half-way")))))
      (check-equal? (file->bytes path) (file->bytes master-file))
      (check-equal? (directory-names dir) (list longest-name))))

  (test-case "the temporary file is .rktorch-<16 hex digits>.tmp, beside the target"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define targets (list "m.safetensors" longest-name))
      (define seen
        (for/list ([name (in-list targets)])
          (define during (box #f))
          (call-with-atomic-output-file (build-path dir name)
                                        (lambda (out)
                                          (write-bytes #"x" out)
                                          (set-box! during (remove* targets (directory-names dir)))))
          (unbox during)))
      (match-define (list (list first) (list second)) seen)
      (for ([name (list first second)])
        (check-regexp-match #px"^[.]rktorch-[0-9a-f]{16}[.]tmp$" name))
      (check-not-equal? first second "each save draws its own name")
      (check-equal? (directory-names dir) (sort targets string<?))))

  (test-case "a write that raises leaves the target as it was and no temporary file"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define path (build-path dir "m.safetensors"))
      (save-state! (fixture-model) path)
      (check-exn #rx"half-way"
                 (lambda ()
                   (call-with-atomic-output-file
                    path
                    (lambda (out)
                      (write-bytes #"partial" out)
                      (error 'test "half-way")))))
      (check-equal? (file->bytes path) (file->bytes master-file))
      (check-equal? (directory-names dir) '("m.safetensors"))))

  (test-case "a write broken half-way leaves the target as it was and no temporary file"
    (with-temporary-directory (dir #:template "save-state-~a")
      (for ([name (list "m.safetensors" longest-name)])
        (define path (build-path dir name))
        (save-state! (fixture-model) path)
        (define started (make-semaphore))
        (define writer
          (thread (lambda ()
                    (call-with-atomic-output-file path
                                                  (lambda (out)
                                                    (write-bytes #"partial" out)
                                                    (semaphore-post started)
                                                    (sync never-evt))))))
        (semaphore-wait started)
        (break-thread writer)
        (thread-wait writer)
        (check-equal? (file->bytes path) (file->bytes master-file) name))
      (check-equal? (directory-names dir) (sort (list "m.safetensors" longest-name) string<?))))

  (define (burn n)
    (for/fold ([a 0]) ([i (in-range n)]) (bitwise-xor a i)))

  ;; A thread runs for a slice of time, so the break lands a random distance
  ;; past the temporary file's creation.
  (define (call-breaking-after-creation thunk)
    (define armed? #t)
    (define writer
      (thread
       (lambda ()
         (define me (current-thread))
         (define (guard _who path modes)
           (when (and armed? path (memq 'write modes))
             (set! armed? #f)
             (thread (lambda () (break-thread me)))
             (burn (random 400000))))
         (parameterize ([current-security-guard
                         (make-security-guard (current-security-guard) guard void)])
           (with-handlers ([exn:break? void]) (thunk))))))
    (thread-wait writer))

  (test-case "a break just after the temporary file is created leaves no temporary file"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define path (build-path dir "m.safetensors"))
      (for ([_ (in-range 3000)])
        (call-breaking-after-creation
         (lambda ()
           (call-with-atomic-output-file path (lambda (out) (write-bytes #"whole" out))))))
      (check-equal? (remove "m.safetensors" (directory-names dir)) '())))

  (test-case "save-state! writes through a symlink at the target, as master did"
    (with-temporary-directory (dir #:template "save-state-~a")
      (make-directory (build-path dir "real"))
      (define target (build-path dir "real" "m.safetensors"))
      (call-with-output-file target (lambda (out) (write-bytes #"old" out)))
      (define link (build-path dir "m.safetensors"))
      (make-file-or-directory-link (build-path "real" "m.safetensors") link)
      (save-state! (fixture-model) link)
      (check-true (link-exists? link) "the link is still a link")
      (check-equal? (file->bytes target) (file->bytes master-file))
      (check-equal? (directory-names (build-path dir "real")) '("m.safetensors"))))

  (test-case "save-state! follows a dangling link, and a relative path, as master did"
    (with-temporary-directory (dir #:template "save-state-~a")
      (make-directory (build-path dir "real"))
      (define link (build-path dir "dangling.safetensors"))
      (make-file-or-directory-link (build-path "real" "new.safetensors") link)
      (save-state! (fixture-model) link)
      (check-true (link-exists? link) "the link is still a link")
      (check-equal? (file->bytes (build-path dir "real" "new.safetensors"))
                    (file->bytes master-file))
      (parameterize ([current-directory dir])
        (save-state! (fixture-model) "relative.safetensors"))
      (check-equal? (file->bytes (build-path dir "relative.safetensors"))
                    (file->bytes master-file))))

  (test-case "a missing directory or a link loop raises a filesystem error, as master did"
    (with-temporary-directory (dir #:template "save-state-~a")
      (check-exn exn:fail:filesystem?
                 (lambda () (save-state! (fixture-model) (build-path dir "nope" "m.safetensors"))))
      (make-file-or-directory-link "loop2" (build-path dir "loop1"))
      (make-file-or-directory-link "loop1" (build-path dir "loop2"))
      (check-exn (lambda (e)
                   (and (exn:fail:filesystem? e) (regexp-match? #rx"loop1" (exn-message e))))
                 (lambda () (save-state! (fixture-model) (build-path dir "loop1"))))
      (check-equal? (directory-names dir) '("loop1" "loop2"))))

  (test-case "a target name with a ~ in it saves, and leaves no temporary file"
    (with-temporary-directory (dir #:template "save-state-~a")
      (define names '("run~1.safetensors" "model.safetensors~" "x~a.safetensors" "y~n.safetensors"))
      (for ([name (in-list names)])
        (save-state! (fixture-model) (build-path dir name))
        (check-equal? (file->bytes (build-path dir name)) (file->bytes master-file) name))
      (check-equal? (directory-names dir) (sort names string<?))))

  (test-case "a target ending in a link to .. or in . raises a filesystem error naming it"
    (with-temporary-directory (dir #:template "save-state-~a")
      (make-directory (build-path dir "a"))
      (define up (build-path dir "a" "up"))
      (make-file-or-directory-link ".." up)
      (for ([target (in-list (list up (build-path dir "a" 'same)))])
        (check-exn (lambda (e)
                     (and (exn:fail:filesystem? e)
                          (regexp-match? (regexp-quote (path->string target)) (exn-message e))))
                   (lambda () (save-state! (fixture-model) target))))
      (check-equal? (directory-names dir) '("a"))
      (check-equal? (directory-names (build-path dir "a")) '("up"))))

  (define (with-metadata src dst metadata)
    (define raw (file->bytes src))
    (define start (+ 8 (integer-bytes->integer raw #f #f 0 8)))
    (define header
      (~> (subbytes raw 8 start) bytes->string/utf-8 string->jsexpr
          (hash-set '__metadata__ metadata) jsexpr->string string->bytes/utf-8))
    (call-with-output-file dst
      (lambda (out)
        (~> (bytes-length header) (integer->integer-bytes 8 #f #f) (write-bytes out))
        (write-bytes header out)
        (write-bytes (subbytes raw start) out))))

  (test-case "a __metadata__ that is not a map reads as none, and load-state! reads past it"
    (with-temporary-directory (dir #:template "save-state-~a")
      (for ([metadata (in-list '("x" 5 (1 2)))] [k (in-naturals)])
        (define path (build-path dir (format "m~a.safetensors" k)))
        (with-metadata master-file path metadata)
        (check-false (safetensors-metadata (call-with-input-file* path read-safetensors))
                     (format "~s" metadata))
        (define net (fresh-model))
        (load-state! net path)
        (check-equal? (layer-bytes net) (layer-bytes (fixture-model)) (format "~s" metadata))))))
