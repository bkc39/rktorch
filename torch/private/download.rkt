#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in net/head extract-field)
         (only-in net/url
                  call/input-url get-pure-port get-pure-port/headers
                  string->url url-scheme)
         (only-in racket/file make-directory*)
         (only-in racket/match match match*)
         (only-in racket/port copy-port make-limited-input-port)
         (only-in "util.rkt" with-temporary-file))

(provide call-with-verified-download
         download-cached)

(define retry-delays '(1 2 4))
(define longest-retry-after 30)

(struct download-failure exn:fail:network (transient? retry-after))

(define (connection-fault? e)
  (and (exn:fail? e) (not (exn:fail:filesystem? e))))

;; net/http-client surfaces a chunk cut short as its own write-bytes misuse
(define (connection-fault-message e)
  (if (exn:fail:contract? e)
      "the response was cut short"
      (exn-message e)))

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

(define (body-length header limit)
  (define declared
    (and (not (extract-field "Transfer-Encoding" header))
         (natural-field "Content-Length" header)))
  (if (and declared limit) (min declared limit) declared))

(define (save in path limit)
  (call-with-output-file path #:exists 'truncate
    (lambda (out)
      (copy-port (if limit (make-limited-input-port in limit #f) in) out))))

;; net/url leaves a thread reading the socket after its port is closed, and
;; drops the connections it was redirected from; only the custodian ends them
(define (call-with-custodian thunk)
  (define custodian (make-custodian))
  (dynamic-wind
   void
   (lambda () (parameterize ([current-custodian custodian]) (thunk)))
   (lambda () (custodian-shutdown-all custodian))))

(define (http-failure who url path headers limit)
  (define (failure why #:transient? [transient? #t] #:retry-after [retry-after #f])
    (download-failure (format "~a: download of ~a failed: ~a" who url why)
                      (current-continuation-marks)
                      transient?
                      retry-after))
  (define (receive)
    (define-values (in header)
      (get-pure-port/headers (string->url url) headers
                             #:redirections 5 #:status? #t))
    (match (regexp-match #px"^HTTP/\\S+ +(([0-9]{3})[^\r\n]*)" header)
      [(list _ _ (? (lambda (code) (complete-status? code headers))))
       (save in path limit)
       (define expected (body-length header limit))
       (define got (file-size path))
       (and expected
            (< got expected)
            (failure (format "got ~a of ~a bytes" got expected)))]
      [(list _ status code)
       (failure (format "the server answered ~a" status)
                #:transient? (transient-status? code)
                #:retry-after (natural-field "Retry-After" header))]
      [_ (failure "the server's answer is not HTTP" #:transient? #f)]))
  (with-handlers ([connection-fault?
                   (lambda (e) (failure (connection-fault-message e)))])
    (call-with-custodian receive)))

(define (fetch-http who url path headers limit pause)
  (let retry ([delays retry-delays])
    (match* ((http-failure who url path headers limit) delays)
      [(#f _) (void)]
      [((download-failure _ _ #t retry-after) (cons delay later))
       (pause (max delay (min (or retry-after 0) longest-retry-after)))
       (retry later)]
      [(failure _) (raise failure)])))

;; the temporary file shares the cache's directory so the install's rename
;; stays on one filesystem and is atomic
(define (call-with-download who url dir proc
                            #:headers headers
                            #:limit [limit #f]
                            #:pause pause)
  (define source (string->url url))
  (make-directory* dir)
  (with-temporary-file (tmp #:template "download-~a.part" #:directory dir)
    (if (member (url-scheme source) '("http" "https"))
        (fetch-http who url tmp headers limit pause)
        (call/input-url source get-pure-port
                        (lambda (in) (save in tmp limit))))
    (proc tmp)))

(define (call-with-verified-download who url dir size sha256 install
                                     #:headers [headers '()]
                                     #:limit [limit #f]
                                     #:pause [pause sleep])
  (call-with-download
   who url dir #:headers headers #:limit limit #:pause pause
   (lambda (tmp)
     (define got (file-size tmp))
     (define digest
       (call-with-input-file tmp
         (lambda (in) (bytes->hex-string (sha256-bytes in)))))
     (unless (and (= got size) (string=? digest sha256))
       (raise-arguments-error who "download does not match the published file"
                              "url" url
                              "bytes" got
                              "expected bytes" size
                              "sha256" digest
                              "expected sha256" sha256))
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
