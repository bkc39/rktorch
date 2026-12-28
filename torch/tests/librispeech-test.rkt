#lang racket/base

(module+ test
  (require rackunit
           (only-in file/tar tar-gzip)
           (only-in racket/file delete-directory/files make-directory*)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-prefix?)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../audio/librispeech.rkt"
                    librispeech-fixture-utterance librispeech-root
                    librispeech-utterances load-librispeech-fixture
                    load-utterance parse-trans-line utterance-id
                    utterance-path utterance-transcript)
           (only-in "../main.rkt" tensor->list tensor-shape)
           (only-in "private/librispeech-tree.rkt"
                    librispeech-cuts write-librispeech-tree!)
           (only-in "private/local-server.rkt" refused-cut-download tls-loopback?))

  (define-runtime-path fixture-flac
    "../audio/fixtures/librispeech-1272-128104-0000.flac")

  (test-case "trans.txt lines parse to id + transcript (#83)"
    (check-equal? (parse-trans-line "1272-128104-0000 MISTER QUILTER IS")
                  '("1272-128104-0000" . "MISTER QUILTER IS"))
    (check-equal? (parse-trans-line "  84-121123-0001  A  B  ")
                  '("84-121123-0001" . "A  B"))
    (check-false (parse-trans-line ""))
    (check-false (parse-trans-line "   "))
    (check-exn #rx"no transcript"
               (lambda () (parse-trans-line "1272-128104-0000"))))

  (test-case "an unknown split is refused before any download (#96)"
    (check-exn #rx"dev-clean"
               (lambda () (librispeech-utterances "bogus-split")))
    (check-exn #rx"contract violation"
               (lambda () (librispeech-utterances "bogus-split"))))

  (test-case "the committed utterance fixture loads with its transcript (#83)"
    (define-values (samples rate transcript) (load-librispeech-fixture))
    (check-equal? rate 16000)
    (check-equal? (car (tensor-shape samples)) 1)
    (check-true (> (cadr (tensor-shape samples)) 16000)
                "at least a second of speech")
    (check-equal?
     transcript
     "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL"))

  (when tls-loopback?
    (test-case "an archive cut short is refused, and not cached (#712)"
      (for ([split '("dev-clean" "test-clean")])
        (define-values (outcome cached)
          (refused-cut-download "RKTORCH_AUDIO_DIR" (lambda () (librispeech-root split))
                                #:body #"\037\213 cut"))
        (check-regexp-match #rx"does not match the published file" outcome split)
        (check-equal? cached '() split))))

  (test-case "extraction publishes atomically; corrupt archives fail clean (#83)"
    (with-temporary-directory (scratch)
      (parameterize ([current-environment-variables
                      (environment-variables-copy
                       (current-environment-variables))])
         (putenv "RKTORCH_AUDIO_DIR" (path->string scratch))
         (define build (build-path scratch "build"))
         (define chapter (build-path build "LibriSpeech" "dev-clean" "9" "9"))
         (make-directory* chapter)
         (copy-file fixture-flac (build-path chapter "9-9-0000.flac"))
         (call-with-output-file (build-path chapter "9-9.trans.txt")
           (lambda (out) (displayln "9-9-0000 HELLO WORLD" out)))
         (define cache-dir (build-path scratch "librispeech"))
         (make-directory* cache-dir)
         (parameterize ([current-directory build])
           (tar-gzip (build-path cache-dir "dev-clean.tar.gz")
                     "LibriSpeech"))
         (define us (librispeech-utterances "dev-clean"))
         (check-equal? (length us) 1)
         (check-equal? (utterance-id (car us)) "9-9-0000")
         (check-equal? (utterance-transcript (car us)) "HELLO WORLD")
         (define-values (samples rate) (load-utterance (car us)))
         (check-equal? rate 16000)
         (check-equal? (car (tensor-shape samples)) 1)
         (delete-directory/files (build-path cache-dir "dev-clean"))
         (call-with-output-file (build-path cache-dir "dev-clean.tar.gz")
           #:exists 'truncate
           (lambda (out)
             (write-bytes (bytes-append #"\037\213" (make-bytes 64 7)) out)))
         (check-exn exn:fail?
                    (lambda () (librispeech-utterances "dev-clean")))
         (check-false (directory-exists? (build-path cache-dir "dev-clean"))
                      "a corrupt archive must not publish a corpus")
         (check-false (file-exists?
                       (build-path cache-dir "dev-clean.tar.gz"))
                      "a corrupt archive is evicted")
         (define wrong (build-path scratch "wrong"))
         (make-directory* (build-path wrong "Nothing"))
         (parameterize ([current-directory wrong])
           (tar-gzip (build-path cache-dir "dev-clean.tar.gz") "Nothing"))
         (check-exn #rx"did not contain"
                    (lambda () (librispeech-utterances "dev-clean")))
         (check-false (file-exists?
                       (build-path cache-dir "dev-clean.tar.gz"))
                      "a wrong-tree archive is evicted")
         (check-false (directory-exists?
                       (build-path cache-dir "dev-clean")))
         (check-true
          (for/and ([p (in-list (directory-list cache-dir))])
            (not (regexp-match? #rx"librispeech-extract"
                                (path->string p))))
          "failed staging directories are cleaned up"))))

  (test-case "L14: the root holds LibriSpeech/<split>, ids sort as strings"
    (with-temporary-directory (scratch)
      (parameterize ([current-environment-variables
                      (environment-variables-copy
                       (current-environment-variables))])
        (putenv "RKTORCH_AUDIO_DIR" (path->string scratch))
        (define build (build-path scratch "build"))
        (for ([speaker (in-list '("9" "10"))] [chapter (in-list '("9" "1"))])
          (define dir (build-path build "LibriSpeech" "dev-clean" speaker chapter))
          (make-directory* dir)
          (define id (format "~a-~a-0000" speaker chapter))
          (copy-file fixture-flac (build-path dir (format "~a.flac" id)))
          (call-with-output-file (build-path dir (format "~a-~a.trans.txt" speaker chapter))
            (lambda (out) (fprintf out "~a SPEAKER ~a\n" id speaker))))
        (define cache-dir (build-path scratch "librispeech"))
        (make-directory* cache-dir)
        (parameterize ([current-directory build])
          (tar-gzip (build-path cache-dir "dev-clean.tar.gz") "LibriSpeech"))
        (define root (librispeech-root "dev-clean"))
        (check-true (directory-exists? (build-path root "LibriSpeech" "dev-clean")))
        (define us (librispeech-utterances "dev-clean"))
        (for ([u (in-list us)])
          (check-true (string-prefix? (path->string (simplify-path (utterance-path u)))
                                      (path->string (simplify-path root)))
                      (format "~a is outside ~a" (utterance-path u) root)))
        (check-equal? (map utterance-id us) '("10-1-0000" "9-9-0000")))))

  (define (call-with-tripwire-cache proc)
    (with-temporary-directory (scratch)
      (parameterize ([current-environment-variables
                      (environment-variables-copy
                       (current-environment-variables))])
        (define archive (build-path scratch "cache" "librispeech" "dev-clean.tar.gz"))
        (make-directory* (build-path scratch "cache" "librispeech"))
        (call-with-output-file archive
          (lambda (out) (write-bytes #"\037\213 not an archive" out)))
        (putenv "RKTORCH_AUDIO_DIR" (path->string (build-path scratch "cache")))
        (proc scratch archive))))

  (test-case "#:root reads <root>/LibriSpeech/<split>, as LIBRISPEECH(root, url=split), and fetches nothing"
    (call-with-tripwire-cache
     (lambda (scratch archive)
       (define root (build-path scratch "corpus"))
       (write-librispeech-tree! root)
       (define us (librispeech-utterances "dev-clean" #:root (path->string root)))
       (check-equal? (for/list ([u (in-list us)])
                       (list (utterance-id u) (utterance-path u) (utterance-transcript u)))
                     (for/list ([cut (in-list librispeech-cuts)])
                       (match-define (list speaker chapter utt _frames transcript) cut)
                       (define id (format "~a-~a-~a" speaker chapter utt))
                       (list id
                             (build-path root "LibriSpeech" "dev-clean" speaker chapter
                                         (format "~a.flac" id))
                             transcript)))
       (check-true (file-exists? archive) "the cached archive is left alone")
       (check-false (directory-exists? (build-path scratch "cache" "librispeech" "dev-clean")))
       (check-exn exn:fail? (lambda () (librispeech-utterances "dev-clean"))
                  "without #:root the corrupt cached archive is read"))))

  (test-case "#:root without the split raises a filesystem error naming the missing directory"
    (call-with-tripwire-cache
     (lambda (scratch archive)
       (define root (build-path scratch "corpus"))
       (write-librispeech-tree! root)
       (for ([missing (in-list `((,(build-path scratch "nowhere") "dev-clean")
                                 (,root "test-clean")))])
         (define dir (build-path (car missing) "LibriSpeech" (cadr missing)))
         (check-exn (lambda (e)
                      (and (exn:fail:filesystem? e)
                           (regexp-match? (regexp-quote
                                           (format "dataset not found at ~a; leave out #:root" dir))
                                          (exn-message e))))
                    (lambda () (librispeech-utterances (cadr missing) #:root (car missing)))))
       (check-true (file-exists? archive)))))

  (test-case "without #:root a missing split names its directory and no #:root"
    (call-with-tripwire-cache
     (lambda (scratch archive)
       (define dest (build-path scratch "cache" "librispeech" "dev-clean"))
       (make-directory* dest)
       (define dir (build-path dest "LibriSpeech" "dev-clean"))
       (check-exn (lambda (e)
                    (and (exn:fail:filesystem? e)
                         (regexp-match? (regexp-quote (format "dataset not found at ~a" dir))
                                        (exn-message e))
                         (not (regexp-match? #rx"#:root" (exn-message e)))))
                  (lambda () (librispeech-utterances "dev-clean")))
       (check-true (file-exists? archive)))))

  (test-case "#:root takes a path string, a path or a string, and blames its caller"
    (check-exn #rx"contract violation.*path-string\\?.*blaming: [^\n]*librispeech-test\\.rkt"
               (lambda () (librispeech-utterances "dev-clean" #:root 5)))
    (with-temporary-directory (scratch)
      (write-librispeech-tree! scratch)
      (check-pred path? scratch)
      (check-equal? (length (librispeech-utterances "dev-clean" #:root scratch))
                    (length librispeech-cuts))))

  (test-case "the committed fixture as an utterance"
    (define u (librispeech-fixture-utterance))
    (define-values (samples rate transcript) (load-librispeech-fixture))
    (check-equal? (utterance-id u) "1272-128104-0000")
    (check-equal? (utterance-transcript u)
                  (string-append "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES"
                                 " AND WE ARE GLAD TO WELCOME HIS GOSPEL"))
    (check-equal? transcript (utterance-transcript u))
    (define-values (loaded loaded-rate) (load-utterance u))
    (check-equal? loaded-rate 16000)
    (check-equal? (tensor-shape loaded) (tensor-shape samples))
    (check-equal? (tensor->list loaded) (tensor->list samples)))

  (when (getenv "RKTORCH_LIBRISPEECH_LIVE")
    (test-case "dev-clean enumerates and loads (live)"
      (define us (librispeech-utterances "dev-clean"))
      (check-true (> (length us) 2000))
      (define u (car us))
      (check-regexp-match #rx"^[0-9]+-[0-9]+-[0-9]+$" (utterance-id u))
      (check-true (file-exists? (utterance-path u)))
      (check-true (positive? (string-length (utterance-transcript u))))
      (define-values (samples rate) (load-utterance u))
      (check-equal? rate 16000)
      (check-equal? (car (tensor-shape samples)) 1))))
