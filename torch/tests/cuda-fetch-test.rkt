#lang racket/base

(module+ test
  (require (only-in racket/file
                    call-with-file-lock/timeout display-to-file file->string make-directory*)
           (only-in racket/path path-only)
           (only-in racket/port eof-evt open-output-nowhere)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in "../foreign/raw/cuda-package.rkt"
                    cuda-wheel cuda-wheel-members current-cuda-root locate-wheel wheel-directory
                    wheel-member)
           (only-in "../private/cuda-fetch.rkt" fetch-wheels!)
           (only-in "private/cuda-wheels.rkt" archived-wheel download-names place-wheel!)
           (only-in "private/local-server.rkt"
                    answer call-with-server loopback? response tls-loopback?)
           (only-in "private/native-layout.rkt" with-native-layout)
           (only-in "private/within.rkt" bounded-test))

  (define-values (blas blas-body)
    (archived-wheel "nvidia-cublas" "13.1.1.3" "libcublasLt.so.13" "libcublas.so.13"))
  (define-values (dnn dnn-body)
    (archived-wheel "nvidia-cudnn-cu13" "9.24.0.43" "libcudnn.so.9"))

  (define blas-home "nvidia-cublas-13.1.1.3")
  (define dnn-home "nvidia-cudnn-cu13-9.24.0.43")

  (define (served body)
    (answer (response "200 OK" body)))

  (define (from url wheel)
    (struct-copy cuda-wheel wheel [url url]))

  (define (user-names)
    (download-names ((current-cuda-root) 'user)))

  (struct outcome (failure said names requests))

  (define (fetch handlers wheels
                 #:scope [scope 'user]
                 #:tls? [tls? #f]
                 #:timeout [timeout 30]
                 #:lock-timeout [lock-timeout 30])
    (call-with-server
     handlers
     #:tls? tls?
     (lambda (url requests)
       (define said (open-output-string))
       (define failure
         (with-handlers ([exn:fail? exn-message])
           (parameterize ([current-output-port said])
             (fetch-wheels! (for/list ([wheel (in-list wheels)]) (from url wheel))
                            scope #:timeout timeout #:lock-timeout lock-timeout #:pause void))
           #f))
       (outcome failure (get-output-string said) (user-names) (length (requests))))))

  (define (check-refused got message)
    (check-regexp-match message (outcome-failure got))
    (check-true (string-prefix? (outcome-failure got) "nvidia-cublas: "))
    (check-equal? (outcome-names got) '())
    (check-false (locate-wheel blas)))

  (define ((stalling-after bytes) _head in out)
    (write-bytes bytes out)
    (flush-output out)
    (sync (eof-evt in)))

  (when loopback?
    (bounded-test "a download with the pinned hash leaves only the listed libraries"
      (with-native-layout (_staged _collects)
        (define got (fetch (list (served blas-body) (served dnn-body)) (list blas dnn)))
        (check-false (outcome-failure got))
        (check-equal? (outcome-names got) (list blas-home dnn-home))
        (define directory (locate-wheel blas))
        (check-equal? directory
                      (build-path ((current-cuda-root) 'user) "torch-cuda" blas-home))
        (check-equal? (map path->string (directory-list directory))
                      '("libcublas.so.13" "libcublasLt.so.13"))
        (check-equal? (file->string (build-path directory "libcublas.so.13")) "libcublas.so.13")
        (check-regexp-match
         (pregexp (string-append "^torch: downloading 2 of NVIDIA's packages \\(0[.]0 GB\\) from PyPI,"
                                 " under NVIDIA's licences, https://docs[.]nvidia[.]com/cuda/eula/\n"
                                 "torch: downloading nvidia-cublas 13[.]1[.]1[.]3 \\(0[.]0 MB\\)\n"
                                 "torch: unpacking nvidia-cublas\n"
                                 "torch: downloading nvidia-cudnn-cu13 [^\n]+\n"
                                 "torch: unpacking nvidia-cudnn-cu13\n$"))
         (outcome-said got))))

    (bounded-test "a wrong hash is refused before anything is unpacked"
      (with-native-layout (_staged _collects)
        (check-refused (fetch (list (served blas-body))
                              (list (struct-copy cuda-wheel blas [sha256 (make-string 64 #\0)])))
                       #rx"does not match the published file.*expected sha256: \"0000")))

    (bounded-test "a download cut short is retried, then refused"
      (with-native-layout (_staged _collects)
        (define cut (answer (response "200 OK" (subbytes blas-body 0 100)
                                      #:declared (bytes-length blas-body))))
        (define got (fetch (list cut) (list blas)))
        (check-refused got #rx"got 100 of [0-9]+ bytes")
        (check-equal? (outcome-requests got) 4)))

    (bounded-test "a download that does not end is dropped past the pinned size"
      (with-native-layout (_staged _collects)
        (define (endless _head _in out)
          (write-bytes #"HTTP/1.1 200 OK\r\n\r\n" out)
          (let loop ()
            (write-bytes (make-bytes 65536) out)
            (loop)))
        (check-refused (fetch (list endless) (list blas))
                       (pregexp (format "does not match the published file.*\n  bytes: ~a\n"
                                        (add1 (bytes-length blas-body)))))))

    (bounded-test "an HTTP error is named"
      (with-native-layout (_staged _collects)
        (check-refused (fetch (list (answer (response "404 Not Found"))) (list blas))
                       #rx"the server answered 404 Not Found")))

    (bounded-test "a server that never answers is given up on"
      (with-native-layout (_staged _collects)
        (check-refused (fetch (list (stalling-after #"")) (list blas) #:timeout 0.3)
                       #rx"the server did not answer for 0[.]3 s")))

    (bounded-test "a server that stops sending is given up on"
      (with-native-layout (_staged _collects)
        (check-refused (fetch (list (stalling-after (subbytes (response "200 OK" blas-body) 0 200)))
                              (list blas)
                              #:timeout 0.3)
                       #rx"the server sent nothing for 0[.]3 s")))

    (bounded-test "a wheel whose files are not of the pinned sizes is refused"
      (with-native-layout (_staged _collects)
        (define members
          (cons (wheel-member "nvidia/cu13/lib/libcublasLt.so.13" 5)
                (cdr (cuda-wheel-members blas))))
        (check-refused (fetch (list (served blas-body))
                              (list (struct-copy cuda-wheel blas [members members])))
                       #rx"are not of the pinned sizes")))

    (bounded-test "a run after a failure downloads only what is missing"
      (with-native-layout (_staged _collects)
        (define wheels (list blas dnn))
        (define failed
          (fetch (list (served blas-body) (answer (response "404 Not Found"))) wheels))
        (check-regexp-match #rx"^nvidia-cudnn-cu13: .*404" (outcome-failure failed))
        (check-equal? (outcome-names failed) (list blas-home))
        (define resumed (fetch (list (served dnn-body)) wheels))
        (check-false (outcome-failure resumed))
        (check-equal? (outcome-requests resumed) 1)
        (check-equal? (outcome-names resumed) (list blas-home dnn-home))
        (check-regexp-match #rx"^torch: downloading 1 of" (outcome-said resumed))
        (define again (fetch (list (served dnn-body)) wheels))
        (check-equal? (outcome-requests again) 0)
        (check-equal? (outcome-said again) "")))

    (bounded-test "a library of the wrong size, and the part of a killed download, are replaced"
      (with-native-layout (_staged _collects)
        (define directory (place-wheel! blas))
        (display-to-file "short" (build-path directory "libcublas.so.13") #:exists 'truncate)
        (check-false (locate-wheel blas))
        (define part (path-add-extension directory #".part" #"."))
        (make-directory* (build-path part "lib"))
        (display-to-file "left" (build-path part "lib" "libcublas.so.13"))
        (define got (fetch (list (served blas-body)) (list blas)))
        (check-false (outcome-failure got))
        (check-equal? (outcome-names got) (list blas-home))
        (check-equal? (file->string (build-path directory "libcublas.so.13")) "libcublas.so.13")))

    (bounded-test "two downloads into one root make one request, and the second says it waits"
      (with-native-layout (_staged _collects)
        (define asked (make-semaphore))
        (define go-on (make-semaphore))
        (define (held _head _in out)
          (semaphore-post asked)
          (sync go-on)
          (write-bytes (response "200 OK" blas-body) out))
        (call-with-server
         (list held)
         (lambda (url requests)
           (define wheels (list (from url blas)))
           (define (start said)
             (thread (lambda ()
                       (parameterize ([current-output-port said])
                         (fetch-wheels! wheels 'user)))))
           (define holder (start (open-output-string)))
           (sync asked)
           (define-values (said-in said) (make-pipe))
           (define waiter (start said))
           (check-regexp-match #rx"downloading 1 of" (read-line said-in 'any))
           (check-regexp-match #rx"waiting for another download .*[.]lock" (read-line said-in 'any))
           (semaphore-post go-on)
           (thread-wait holder)
           (thread-wait waiter)
           (close-output-port said)
           (check-true (eof-object? (read-line said-in 'any)))
           (check-equal? (length (requests)) 1)
           (check-equal? (user-names) (list blas-home))
           (check-not-false (locate-wheel blas))))))

    (bounded-test "a lock that is never released is given up on, by name"
      (with-native-layout (_staged _collects)
        (define directory (wheel-directory 'user blas))
        (define lock (path-add-extension directory #".lock" #"."))
        (make-directory* (path-only directory))
        (define got
          (call-with-file-lock/timeout
           #f 'exclusive
           (lambda () (fetch (list (served blas-body)) (list blas) #:lock-timeout 0.1))
           (lambda () (fail "the test could not take the lock"))
           #:lock-file lock))
        (check-equal? (outcome-failure got)
                      (format "torch: another process still holds the lock file ~a after 0.1 s" lock))
        (check-equal? (outcome-requests got) 0)))

    (bounded-test "a user's download may rest on the installation's, but not the other way round"
      (with-native-layout (_staged _collects)
        (place-wheel! blas 'installation)
        (check-equal? (outcome-requests (fetch (list (served blas-body)) (list blas))) 0))
      (with-native-layout (_staged _collects)
        (place-wheel! blas 'user)
        (define got (fetch (list (served blas-body)) (list blas) #:scope 'installation))
        (check-equal? (outcome-requests got) 1)
        (check-equal? (locate-wheel blas '(installation)) (wheel-directory 'installation blas))))

    (bounded-test "a Racket with no share directory says so"
      (with-native-layout (_staged _collects)
        (parameterize ([current-cuda-root (lambda (_scope) #f)])
          (check-exn #rx"no share directory"
                     (lambda ()
                       (parameterize ([current-output-port (open-output-nowhere)])
                         (fetch-wheels! (list blas) 'installation))))))))

  (when tls-loopback?
    (bounded-test "the server's certificate is verified"
      (with-native-layout (_staged _collects)
        (define got (fetch (list (served blas-body)) (list blas) #:tls? #t))
        (check-refused got #rx"the server's certificate was refused|found no root certificates")
        (check-equal? (outcome-requests got) 0)))))
