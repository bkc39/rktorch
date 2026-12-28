#lang racket/base

(module+ test
  (require (only-in file/sha1 bytes->hex-string)
           (only-in net/url path->url url->string)
           (only-in net/url-connect current-https-protocol)
           (only-in openssl ssl-default-verify-sources ssl-make-client-context)
           (only-in racket/async-channel async-channel-put make-async-channel)
           (only-in racket/contract/combinator exn:fail:contract:blame?)
           (only-in racket/file delete-directory/files file->bytes)
           (only-in racket/port eof-evt)
           (only-in racket/string string-join)
           (only-in rackunit
                    check-equal? check-exn check-regexp-match check-true test-case)
           (only-in "../private/download.rkt"
                    call-with-verified-download download-cached published-file-check)
           (only-in (submod "../private/download.rkt" private) retry-after)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/local-server.rkt"
                    answer call-with-proxy call-with-server chunked-without-end
                    loopback? response test-certificate tls-loopback?))

  (define (sha256-hex bs) (bytes->hex-string (sha256-bytes bs)))

  (define (refused-for-validation? e)
    (and (exn:fail:network? e)
         (regexp-match? #rx"^test: fetched [^ ]+ failed validation; not caching"
                        (exn-message e))))

  (with-temporary-directory (dir)
    (define source (build-path dir "source.bin"))
    (call-with-output-file source (lambda (out) (write-bytes #"0123456789" out)))
    (define url (url->string (path->url source)))
    (define missing-url (url->string (path->url (build-path dir "missing.bin"))))

    (test-case "a limited fetch keeps the prefix of a source that sends it all"
      (define installed
        (call-with-verified-download 'test url dir 4 (sha256-hex #"0123")
                                     file->bytes
                                     #:headers (list "Range: bytes=0-3")
                                     #:limit 4))
      (check-equal? installed #"0123"))

    (test-case "a published file's size and digest are checked when they are given"
      (define digest (sha256-hex #"0123"))
      (for ([arguments (in-list `(("4" ,digest) (4 ,(string-upcase digest)) (4 "0123")))])
        (check-exn exn:fail:contract:blame?
                   (lambda () (apply published-file-check 'test url arguments)))))

    (test-case "without the limit the whole response is checked, and refused"
      (check-exn #rx"does not match the published file.*bytes: 10"
                 (lambda ()
                   (call-with-verified-download 'test url dir 4
                                                (sha256-hex #"0123")
                                                file->bytes)))
      (check-equal? (directory-list dir) (list (string->path "source.bin"))
                    "a refused download leaves no temporary file"))

    (test-case "a download its check admits is installed, then served from the cache"
      (define cache (build-path dir "admitted"))
      (define seen #f)
      (define installed
        (download-cached 'test cache "corpus.bin" url
                         #:valid? (lambda (path)
                                    (set! seen (file->bytes path))
                                    #t)))
      (check-equal? installed (build-path cache "corpus.bin"))
      (check-equal? seen #"0123456789" "the check sees the downloaded file")
      (check-equal? (file->bytes installed) #"0123456789")
      (check-equal? (directory-list cache) (list (string->path "corpus.bin"))
                    "nothing but the installed file is left")
      (check-equal? (download-cached 'test cache "corpus.bin" missing-url
                                     #:valid? (lambda (_path) #f))
                    installed
                    "a cached name is neither fetched nor checked again"))

    (test-case "a download its check refuses leaves nothing in the cache"
      (define cache (build-path dir "refused"))
      (check-exn refused-for-validation?
                 (lambda ()
                   (download-cached 'test cache "corpus.bin" url
                                    #:valid? (lambda (_path) #f))))
      (check-equal? (directory-list cache) '())
      (check-exn #rx"the check's own complaint"
                 (lambda ()
                   (download-cached 'test cache "corpus.bin" url
                                    #:valid? (lambda (_path)
                                               (error "the check's own complaint")))))
      (check-equal? (directory-list cache) '()
                    "a check that raises refuses the download as well"))

    (test-case "a nested name creates its directory and fetches beside it"
      (define cache (build-path dir "nested"))
      (define installed (download-cached 'test cache "a/b/corpus.bin" url))
      (check-equal? (file->bytes installed) #"0123456789")
      (check-equal? (directory-list (build-path cache "a" "b"))
                    (list (string->path "corpus.bin")))))

  (define body-poll-seconds 10)
  (define hang-up-timeout (* 6 body-poll-seconds))

  (define ((answer-and-hold bytes closed) _head in out)
    (async-channel-put
     closed
     (with-handlers ([exn:fail:network? (lambda (_reset) #t)])
       (write-bytes bytes out)
       (flush-output out)
       (and (sync/timeout hang-up-timeout (eof-evt in)) #t))))

  (define unread-body (make-bytes 5000000 65))

  (define (echo-head head _in out)
    (write-bytes (response "200 OK" (string->bytes/utf-8 (string-join head "\n")))
                 out))

  (struct outcome (bytes-or-exn pauses requests cache-names))

  (define (fetch url [requests (lambda () '())] #:headers [headers '()])
    (with-temporary-directory (cache)
      (define pauses '())
      (define result
        (with-handlers ([exn:fail? values])
          (file->bytes
           (download-cached 'test cache "corpus.txt" url
                            #:headers headers
                            #:pause (lambda (seconds)
                                      (set! pauses (cons seconds pauses)))))))
      (outcome result (reverse pauses) (requests)
               (map path->string (directory-list cache)))))

  (define (fetch-from handlers #:headers [headers '()])
    (call-with-server
     handlers
     (lambda (url requests) (fetch url requests #:headers headers))))

  (define (check-fetched got body pauses)
    (check-equal? (outcome-bytes-or-exn got) body)
    (check-equal? (outcome-pauses got) pauses)
    (check-equal? (outcome-cache-names got) '("corpus.txt")))

  (define (check-refused got message pauses)
    (define result (outcome-bytes-or-exn got))
    (check-true (exn:fail:network? result))
    (check-regexp-match message (if (exn? result) (exn-message result) result))
    (check-equal? (outcome-pauses got) pauses)
    (check-equal? (length (outcome-requests got)) (add1 (length pauses)))
    (check-equal? (outcome-cache-names got) '()))

  (define corpus (answer (response "200 OK" #"corpus")))

  (define unavailable
    (answer (response "503 Service Unavailable" #"<html>busy</html>")))

  (define (moved path)
    (answer (response "302 Found" #"<html>moved</html>"
                      #:fields (list (string-append "Location: " path)))))

  (test-case "Retry-After is a number of seconds or an HTTP date"
    (define now 784111777)
    (define (wait value)
      (retry-after (string-append "HTTP/1.1 503 Busy\r\nRetry-After: " value "\r\n\r\n")
                   now))
    (for ([(value seconds)
           (in-hash (hash "7" 7
                          "Sun, 06 Nov 1994 08:49:37 GMT" 0
                          "Sun, 06 Nov 1994 08:49:57 GMT" 20
                          "Mon, 07 Nov 1994 08:49:37 GMT" 86400
                          "Sun, 06 Nov 1994 08:49:07 GMT" -30
                          "Thu, 29 Feb 1996 00:00:00 GMT" 41440223
                          "Thu, 30 Feb 1995 00:00:00 GMT" #f
                          "Sun, 06 Nov 1994 25:49:37 GMT" #f
                          "Sun, 06 Nev 1994 08:49:37 GMT" #f
                          "Sun, 06 Nov 1994 08:49:37 EST" #f
                          "Sunday, 06-Nov-94 08:49:37 GMT" #f))])
      (check-equal? (wait value) seconds value)))

  (define (fetch-by-proxy handlers url)
    (call-with-proxy handlers (lambda (requests) (fetch url requests))))

  (define certificate-refused
    #rx"^test: download of https://[^ ]+ failed: the server's certificate was refused: .*certificate verify failed")

  (define (check-certificate-refused got [message certificate-refused])
    (check-regexp-match message (exn-message (outcome-bytes-or-exn got)))
    (check-equal? (outcome-pauses got) '())
    (check-equal? (outcome-cache-names got) '()))

  (define (call-with-unrelated-root proc)
    (with-temporary-directory (dir)
      (copy-file test-certificate (build-path dir "0123abcd.0"))
      (parameterize ([ssl-default-verify-sources (list (list 'directory dir))])
        (proc))))

  (when tls-loopback?
    (test-case "a self-signed certificate is refused by default, and not retried"
      (define got
        (call-with-unrelated-root
         (lambda () (call-with-server (list corpus) fetch #:tls? #t))))
      (check-certificate-refused got)
      (check-equal? (outcome-requests got) '()))

    (test-case "a certificate from a trusted authority for the host is accepted"
      (parameterize ([ssl-default-verify-sources (list test-certificate)])
        (check-fetched (fetch-by-proxy (list corpus) "https://lambda/corpus.txt")
                       #"corpus" '())))

    (test-case "a trusted certificate for another host is refused"
      (parameterize ([ssl-default-verify-sources (list test-certificate)])
        (check-fetched (fetch-by-proxy (list corpus) "https://lambda/corpus.txt")
                       #"corpus" '())
        (check-certificate-refused
         (fetch-by-proxy (list corpus) "https://elsewhere.test/corpus.txt"))
        (check-certificate-refused
         (call-with-server (list corpus) fetch #:tls? #t))))

    (test-case "a redirect to a host that fails the check is refused"
      (parameterize ([ssl-default-verify-sources (list test-certificate)])
        (define got
          (fetch-by-proxy (list (moved "https://elsewhere.test/corpus.txt") corpus)
                          "https://lambda/corpus.txt"))
        (check-certificate-refused got)
        (check-equal? (length (outcome-requests got)) 1)))

    (test-case "a redirect to plain http is followed, unverified"
      (parameterize ([ssl-default-verify-sources (list test-certificate)])
        (define got
          (fetch-by-proxy (list (moved "http://elsewhere.test/corpus.txt") corpus)
                          "https://lambda/corpus.txt"))
        (check-fetched got #"corpus" '())
        (check-regexp-match #rx"^GET http://elsewhere.test/corpus.txt "
                            (car (cadr (outcome-requests got))))))

    (test-case "the caller's own current-https-protocol is used, and is left as it was"
      (define own (ssl-make-client-context 'auto))
      (parameterize ([current-https-protocol own])
        (check-fetched (call-with-server (list corpus) fetch #:tls? #t) #"corpus" '())
        (check-equal? (current-https-protocol) own))
      (parameterize ([current-https-protocol 'secure])
        (check-certificate-refused
         (call-with-unrelated-root
          (lambda () (call-with-server (list corpus) fetch #:tls? #t)))))
      (check-equal? (current-https-protocol) 'auto))

    (define (check-no-roots . sources)
      (parameterize ([ssl-default-verify-sources sources])
        (for ([protocol '(auto secure)])
          (parameterize ([current-https-protocol protocol])
            (check-certificate-refused
             (call-with-server (list corpus) fetch #:tls? #t)
             #rx"failed: found no root certificates .* set SSL_CERT_FILE")))))

    (test-case "without root certificates the refusal says so"
      (with-temporary-directory (empty-directory)
        (check-no-roots (build-path empty-directory "absent.pem")
                        (list 'directory empty-directory)
                        (list 'directory (build-path empty-directory "absent")))))

    (test-case "a directory counts as roots only for its hash-named files"
      (with-temporary-directory (dir)
        (define source (list 'directory dir))
        (copy-file test-certificate (build-path dir "ca-certificates.crt"))
        (check-no-roots source)
        (copy-file test-certificate (build-path dir "0123abcd.0"))
        (parameterize ([ssl-default-verify-sources (list source)])
          (check-certificate-refused
           (call-with-server (list corpus) fetch #:tls? #t)))))

    (test-case "an unreadable directory counts as no roots"
      (with-temporary-directory (dir)
        (dynamic-wind
         (lambda () (file-or-directory-permissions dir #o000))
         (lambda () (check-no-roots (list 'directory dir)))
         (lambda () (file-or-directory-permissions dir #o700))))))

  (cond
    [loopback?
     (test-case "the headers reach the server"
       (define got (fetch-from (list echo-head)
                               #:headers (list "X-Rktorch-Test: passed")))
       (check-regexp-match #rx#"(?m:^X-Rktorch-Test: passed$)"
                           (outcome-bytes-or-exn got)))

     (test-case "a temporary refusal is retried"
       (check-fetched (fetch-from (list unavailable corpus)) #"corpus" '(1)))

     (test-case "a lasting 503 raises its status and caches nothing"
       (check-refused
        (fetch-from (list unavailable))
        #rx"^test: download of http://[^ ]*/corpus.txt failed: .* 503 Service Unavailable$"
        '(1 2 4)))

     (test-case "a refusal that would last is not retried"
       (for ([status '("404 Not Found" "403 Forbidden" "204 No Content"
                       "206 Partial Content" "304 Not Modified")])
         (check-refused (fetch-from (list (answer (response status #"<html>")) corpus))
                        (regexp-quote (string-append "the server answered " status))
                        '())))

     (test-case "an answer that is not HTTP is refused"
       (check-refused (fetch-from (list (answer #"hello\r\n\r\ncorpus")))
                      #rx"not HTTP" '()))

     (test-case "Retry-After lengthens the pause, up to a cap"
       (define (too-many seconds)
         (answer (response "429 Too Many Requests"
                           #:fields (list (string-append "retry-after: " seconds)))))
       (check-fetched (fetch-from (append (map too-many '("7" "3600" "0")) (list corpus)))
                      #"corpus" '(7 30 4))
       (check-fetched (fetch-from (append (map too-many '("-9" "soon" "9.5"))
                                          (list corpus)))
                      #"corpus" '(1 2 4))
       (check-fetched (fetch-from (list (too-many "Sun, 06 Nov 1994 08:49:37 GMT")
                                        (too-many "Fri, 31 Dec 2100 23:59:59 GMT")
                                        corpus))
                      #"corpus" '(1 30)))

     (test-case "the status is the one at the end of the redirects"
       (define got (fetch-from (list (moved "/a") (moved "/b") unavailable
                                     (moved "/a") echo-head)
                               #:headers (list "X-Rktorch-Test: passed")))
       (check-regexp-match #rx#"^GET /a .*\nX-Rktorch-Test: passed"
                           (outcome-bytes-or-exn got))
       (check-equal? (outcome-pauses got) '(1)))

     (test-case "redirects without an end are refused"
       (define got (fetch-from (list (moved "/again"))))
       (check-regexp-match #rx"the server answered 302 Found"
                           (exn-message (outcome-bytes-or-exn got)))
       (check-equal? (length (outcome-requests got)) 6)
       (check-equal? (outcome-cache-names got) '()))

     (test-case "a range asked for may come as a 206"
       (check-fetched (fetch-from (list (answer (response "206 Partial Content" #"corp")))
                                  #:headers (list "Range: bytes=0-3"))
                      #"corp" '()))

     (test-case "a limited fetch ends at its limit, not at the declared length"
       (with-temporary-directory (cache)
         (call-with-server
          (list (answer (response "200 OK" #:declared 6 #"cor"))
                (answer (response "200 OK" #:declared 600 #"corpus")))
          (lambda (url _requests)
            (check-equal? (call-with-verified-download 'test url cache 4
                                                       (sha256-hex #"corp")
                                                       file->bytes
                                                       #:limit 4
                                                       #:pause void)
                          #"corp")))))

     (test-case "a body short of its Content-Length, or cut in its first chunk, is retried"
       (define cut (answer (response "200 OK" #:declared 6 #"cor")))
       (define chunk-cut
         (answer #"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\ncor"))
       (define chunk-missing
         (answer #"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n"))
       (check-fetched (fetch-from (list cut chunk-cut chunk-missing corpus))
                      #"corpus" '(1 2 4))
       (check-refused (fetch-from (list cut)) #rx"got 3 of 6 bytes" '(1 2 4))
       (check-refused (fetch-from (list chunk-cut)) #rx"cut short" '(1 2 4)))

     (test-case "a published file cut between chunks is refused, and not cached"
       (define body #"corpus, whole")
       (define (load url cache)
         (download-cached 'test cache "corpus.txt" url
                          #:valid? (published-file-check 'test url (bytes-length body)
                                                         (sha256-hex body))))
       (call-with-server
        (list (answer (chunked-without-end #"corpus")) (answer (response "200 OK" body)))
        (lambda (url _requests)
          (with-temporary-directory (cache)
            (check-exn #rx"does not match the published file.*bytes: 6.*expected bytes: 13"
                       (lambda () (load url cache)))
            (check-equal? (directory-list cache) '())
            (check-equal? (file->bytes (load url cache)) body)))))

     (test-case "a connection closed without an answer is retried"
       (check-refused (fetch-from (list (answer #""))) #rx"Connection ended early"
                      '(1 2 4)))

     (test-case "a malformed header is the caller's error, and is not retried"
       (define got (fetch-from (list corpus) #:headers '(5)))
       (check-true (exn:fail:contract? (outcome-bytes-or-exn got)))
       (check-equal? (outcome-pauses got) '())
       (check-equal? (outcome-cache-names got) '()))

     (test-case "a chunk size that does not parse is not retried"
       (check-refused
        (fetch-from
         (list (answer #"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")))
        #rx"Could not parse"
        '()))

     (test-case "a refused connection is retried, then raised"
       (define pauses '())
       (define closed-url (call-with-server (list corpus) (lambda (url _requests) url)))
       (with-temporary-directory (cache)
         (check-exn #rx"^test: download of http://.*connection failed"
                    (lambda ()
                      (download-cached 'test cache "corpus.txt" closed-url
                                       #:pause (lambda (seconds)
                                                 (set! pauses (cons seconds pauses))))))
         (check-equal? pauses '(4 2 1))))

     (test-case "a local failure is not retried"
       (with-temporary-directory (dir)
         (define cache (build-path dir "cache"))
         (define (remove-cache-and-answer head in out)
           (delete-directory/files cache)
           ((answer (response "200 OK" #"corpus")) head in out))
         (call-with-server
          (list remove-cache-and-answer)
          (lambda (url _requests)
            (check-exn exn:fail:filesystem?
                       (lambda ()
                         (download-cached 'test cache "corpus.txt" url
                                          #:pause (lambda (_seconds)
                                                    (error "retried")))))))))

     (test-case "a refused answer's connection is closed, its body unread"
       (with-temporary-directory (cache)
         (define closed (make-async-channel))
         (call-with-server
          (list (answer-and-hold (response "404 Not Found" unread-body)
                                 closed))
          (lambda (url _requests)
            (check-exn #rx"404 Not Found"
                       (lambda () (download-cached 'test cache "corpus.txt" url)))
            (check-true (sync/timeout (* 2 hang-up-timeout) closed))))))

     (test-case "a break leaves neither the temporary file nor the connection"
       (with-temporary-directory (cache)
         (define closed (make-async-channel))
         (call-with-server
          (list (answer-and-hold (response "200 OK" #:declared 6000000 unread-body)
                                 closed))
          (lambda (url _requests)
            (define broken? #f)
            (define client
              (thread
               (lambda ()
                 (with-handlers ([exn:break? (lambda (_e) (set! broken? #t))])
                   (download-cached 'test cache "corpus.txt" url)))))
            (define (partial-file-arrived?)
              (for/or ([name (directory-list cache #:build? #t)])
                (positive? (file-size name))))
            (define deadline
              (+ (current-inexact-monotonic-milliseconds) (* 1000 body-poll-seconds)))
            (let wait ()
              (unless (or (partial-file-arrived?)
                          (> (current-inexact-monotonic-milliseconds) deadline))
                (sleep 0.01)
                (wait)))
            (break-thread client)
            (thread-wait client)
            (check-true broken?)
            (check-equal? (directory-list cache) '())
            (check-true (sync/timeout (* 2 hang-up-timeout) closed))))))]
    [else
     (displayln "[download-test] skipped the server tests (no loopback listener)")]))
