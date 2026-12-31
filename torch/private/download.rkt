#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in net/head extract-field)
         (only-in net/url
                  call/input-url get-pure-port get-pure-port/headers
                  string->url url-scheme)
         (only-in net/url-connect current-https-protocol)
         (only-in openssl ssl-default-verify-sources)
         (only-in racket/contract/base ->)
         (only-in racket/date find-seconds)
         (only-in racket/file make-directory*)
         (only-in racket/list index-of)
         (only-in racket/match match match* match-define)
         (only-in racket/port make-limited-input-port)
         (only-in "contract.rkt" define/contract-out)
         (only-in "util.rkt" with-temporary-file))

(provide call-with-verified-download
         download-cached)

(module+ private
  (provide retry-after))

(define retry-delays '(1 2 4))
(define longest-retry-after 30)

(struct download-failure exn:fail:network (transient? retry-after))

;; net/http-client surfaces a chunk cut short as its own write-bytes misuse
(define (cut-chunk? e)
  (regexp-match? #rx"^(write-bytes: .*out of range|http-pipe-chunk: Unexpected EOF)"
                 (exn-message e)))

(define (connection-fault? e)
  (and (exn:fail? e)
       (not (exn:fail:filesystem? e))
       (or (not (exn:fail:contract? e)) (cut-chunk? e))))

(define (certificate-fault? e)
  (regexp-match? #rx"certificate (verify failed|not valid)" (exn-message e)))

(define (verifying-protocol)
  (define protocol (current-https-protocol))
  (if (eq? protocol 'auto) 'secure protocol))

;; OpenSSL reads only the files of a directory that are named by hash
(define (holds-hashed-certificate? dir)
  (with-handlers ([exn:fail:filesystem? (lambda (_e) #f)])
    (for/or ([name (in-list (directory-list dir))])
      (regexp-match? #px"^[0-9a-f]{8}\\.[0-9]+$" name))))

(define (root-source-present? source)
  (match source
    [(? path-string? file) (file-exists? file)]
    [(list 'directory dir) (holds-hashed-certificate? dir)]
    [_ #t]))

(define (without-roots?)
  (and (eq? (verifying-protocol) 'secure)
       (not (ormap root-source-present? (ssl-default-verify-sources)))))

(define (connection-fault-message e)
  (cond
    [(cut-chunk? e) "the response was cut short"]
    [(not (certificate-fault? e)) (exn-message e)]
    [(without-roots?)
     (string-append "found no root certificates to check the server's certificate against;"
                    " install the system's CA certificates or set SSL_CERT_FILE\n  "
                    (exn-message e))]
    [else
     (string-append "the server's certificate was refused: it is not from a trusted"
                    " authority, not for this host, or out of date\n  "
                    (exn-message e))]))

(define (transient-fault? e)
  (or (cut-chunk? e)
      (and (exn:fail:network? e) (not (certificate-fault? e)))))

(define (complete-status? code headers)
  (match code
    ["200" #t]
    ["206" (ormap (lambda (h) (regexp-match? #rx"^(?i:range):" h)) headers)]
    [_ #f]))

(define (transient-status? code)
  (regexp-match? #rx"^(429|5..)$" code))

(define (natural-field name header)
  (match (regexp-match #px"^\\s*([0-9]+)\\s*$"
                       (or (extract-field name header) ""))
    [(list _ digits) (string->number digits)]
    [_ #f]))

(define months
  '("Jan" "Feb" "Mar" "Apr" "May" "Jun" "Jul" "Aug" "Sep" "Oct" "Nov" "Dec"))

(define (http-date->seconds text)
  (match (regexp-match #px"^\\s*\\w{3}, (\\d\\d) (\\w{3}) (\\d{4}) (\\d\\d):(\\d\\d):(\\d\\d) GMT\\s*$"
                       text)
    [(list _ day (app (lambda (name) (index-of months name)) (? values month)) rest ...)
     (match-define (list d y h m s) (map string->number (cons day rest)))
     (with-handlers ([exn:fail? (lambda (_e) #f)])
       (find-seconds s m h d (add1 month) y #f))]
    [_ #f]))

(define (retry-after header now)
  (define date (http-date->seconds (or (extract-field "Retry-After" header) "")))
  (if date (- date now) (natural-field "Retry-After" header)))

(define (body-length header limit)
  (define declared
    (and (not (extract-field "Transfer-Encoding" header))
         (natural-field "Content-Length" header)))
  (if (and declared limit) (min declared limit) declared))

(define (time-out why seconds)
  (raise (exn:fail:network (format "~a for ~a s" why seconds) (current-continuation-marks))))

(define (copy-until-stalled in out timeout)
  (define buffer (make-bytes 65536))
  (let loop ()
    (match (and (sync/timeout timeout in) (read-bytes-avail!* buffer in))
      [#f (time-out "the server sent nothing" timeout)]
      [(? eof-object?) (void)]
      [count
       (write-bytes buffer out 0 count)
       (loop)])))

(define (save in path limit timeout)
  (call-with-output-file path #:exists 'truncate
    (lambda (out)
      (copy-until-stalled (if limit (make-limited-input-port in limit #f) in) out timeout))))

;; the caller's custodian ends the thread of a connection that was given up
(define (call-within timeout thunk)
  (define worker
    (thread (lambda ()
              (with-handlers ([exn:fail? values])
                (call-with-values thunk list)))
            #:keep 'results))
  (match (and (sync/timeout timeout worker) (thread-wait worker))
    [#f (time-out "the server did not answer" timeout)]
    [(? exn:fail? e) (raise e)]
    [results (apply values results)]))

;; net/url leaves a thread reading the socket after its port is closed, and
;; drops the connections it was redirected from; only the custodian ends them
(define (call-with-connection thunk)
  (define custodian (make-custodian))
  (dynamic-wind
   void
   (lambda ()
     (parameterize ([current-custodian custodian]
                    [current-https-protocol (verifying-protocol)])
       (thunk)))
   (lambda () (custodian-shutdown-all custodian))))

(define (http-failure who url path headers limit timeout)
  (define (failure why #:transient? [transient? #t] #:retry-after [seconds #f])
    (download-failure (format "~a: download of ~a failed: ~a" who url why)
                      (current-continuation-marks)
                      transient?
                      seconds))
  (define (receive)
    (define-values (in header)
      (call-within timeout
                   (lambda ()
                     (get-pure-port/headers (string->url url) headers
                                            #:redirections 5 #:status? #t))))
    (match (regexp-match #px"^HTTP/\\S+ +(([0-9]{3})[^\r\n]*)" header)
      [(list _ _ (? (lambda (code) (complete-status? code headers))))
       (save in path limit timeout)
       (define expected (body-length header limit))
       (define got (file-size path))
       (and expected
            (< got expected)
            (failure (format "got ~a of ~a bytes" got expected)))]
      [(list _ status code)
       (failure (format "the server answered ~a" status)
                #:transient? (transient-status? code)
                #:retry-after (retry-after header (current-seconds)))]
      [_ (failure "the server's answer is not HTTP" #:transient? #f)]))
  (with-handlers ([connection-fault?
                   (lambda (e)
                     (failure (connection-fault-message e)
                              #:transient? (transient-fault? e)))])
    (call-with-connection receive)))

(define (fetch-http who url path headers limit timeout pause)
  (let retry ([delays retry-delays])
    (match* ((http-failure who url path headers limit timeout) delays)
      [(#f _) (void)]
      [((download-failure _ _ #t seconds) (cons delay later))
       (pause (max delay (min (or seconds 0) longest-retry-after)))
       (retry later)]
      [(failure _) (raise failure)])))

;; the temporary file shares the cache's directory so the install's rename
;; stays on one filesystem and is atomic
(define (call-with-download who url dir proc
                            #:headers headers
                            #:limit [limit #f]
                            #:timeout [timeout #f]
                            #:pause pause)
  (define source (string->url url))
  (make-directory* dir)
  (with-temporary-file (tmp #:template "download-~a.part" #:directory dir)
    (if (member (url-scheme source) '("http" "https"))
        (fetch-http who url tmp headers limit timeout pause)
        (call/input-url source get-pure-port
                        (lambda (in) (save in tmp limit timeout))))
    (proc tmp)))

(define/contract-out ((published-file-check who url size sha256) path)
  (-> symbol? string? exact-nonnegative-integer? #px"^[0-9a-f]{64}$"
      (-> path-string? #t))
  (define got (file-size path))
  (define digest
    (call-with-input-file path
      (lambda (in) (bytes->hex-string (sha256-bytes in)))))
  (unless (and (= got size) (string=? digest sha256))
    (raise-arguments-error who "download does not match the published file"
                           "url" url
                           "bytes" got
                           "expected bytes" size
                           "sha256" digest
                           "expected sha256" sha256))
  #t)

(define (call-with-verified-download who url dir size sha256 install
                                     #:headers [headers '()]
                                     #:limit [limit #f]
                                     #:timeout [timeout #f]
                                     #:pause [pause sleep])
  (define matches? (published-file-check who url size sha256))
  (call-with-download
   who url dir #:headers headers #:limit limit #:timeout timeout #:pause pause
   (lambda (tmp)
     (matches? tmp)
     (install tmp))))

(define (download-cached who dir name url
                         #:headers [headers '()]
                         #:valid? [valid? (lambda (_path) #t)]
                         #:pause [pause sleep])
  (define dest (build-path dir name))
  (unless (file-exists? dest)
    (define-values (parent _name _dir?) (split-path dest))
    (call-with-download
     who url parent #:headers headers #:pause pause
     (lambda (tmp)
       (unless (valid? tmp)
         (raise (exn:fail:network
                 (format "~a: fetched ~a failed validation; not caching (bad response from ~a?)"
                         who name url)
                 (current-continuation-marks))))
       (rename-file-or-directory tmp dest #t))))
  dest)
