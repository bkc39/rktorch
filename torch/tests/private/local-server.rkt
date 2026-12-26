#lang racket/base

(require (only-in net/url current-no-proxy-servers current-proxy-servers)
         (only-in net/url-connect current-https-protocol)
         (only-in openssl
                  ports->ssl-ports ssl-available? ssl-make-client-context
                  ssl-make-server-context)
         (only-in racket/file find-files)
         (only-in racket/list last)
         (only-in racket/match match)
         (only-in racket/string string-join)
         (only-in racket/tcp tcp-accept tcp-addresses tcp-close tcp-listen)
         (only-in "../../private/util.rkt" with-temporary-directory))

(provide answer
         call-with-proxy
         call-with-server
         chunked-without-end
         loopback?
         read-proxied-head
         refused-cut-download
         response
         test-certificate
         tls-loopback?)

;; Racket's own self-signed test certificate, for the host "lambda"; it
;; expires on 2029-07-19
(define test-certificate (collection-file-path "test.pem" "openssl"))

(define (listen-on-loopback)
  (tcp-listen 0 8 #t "127.0.0.1"))

(define loopback?
  (with-handlers ([exn:fail:network? (lambda (_e) #f)])
    (tcp-close (listen-on-loopback))
    #t))

(define tls-loopback? (and loopback? ssl-available?))

(define (response status
                  #:fields [fields '()]
                  #:declared [declared #f]
                  [body #""])
  (define head
    (list* (format "HTTP/1.1 ~a" status)
           (format "Content-Length: ~a" (or declared (bytes-length body)))
           fields))
  (bytes-append (string->bytes/utf-8 (string-join head "\r\n"))
                #"\r\n\r\n"
                body))

(define (chunked-without-end body)
  (bytes-append #"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                (string->bytes/utf-8 (number->string (bytes-length body) 16))
                #"\r\n" body #"\r\n"))

(define ((answer bytes) _head _in out)
  (write-bytes bytes out))

(define (read-request-head in)
  (let loop ([lines '()])
    (define line (read-line in 'return-linefeed))
    (if (or (eof-object? line) (string=? line ""))
        (reverse lines)
        (loop (cons line lines)))))

(define (read-plain-head in out)
  (values (read-request-head in) in out))

(define (accept-tls in out)
  (ports->ssl-ports in out
                    #:mode 'accept
                    #:context (ssl-make-server-context
                               'auto
                               #:private-key (list 'pem test-certificate)
                               #:certificate-chain test-certificate)
                    #:close-original? #t))

(define (read-tls-head in out)
  (define-values (tls-in tls-out) (accept-tls in out))
  (read-plain-head tls-in tls-out))

(define (read-proxied-head in out)
  (match (read-request-head in)
    [(cons (regexp #rx"^CONNECT ") _)
     (write-bytes #"HTTP/1.1 200 OK\r\n\r\n" out)
     (flush-output out)
     (read-tls-head in out)]
    [head (values head in out)]))

;; the last handler serves every later connection
(define (call-with-server handlers proc
                          #:tls? [tls? #f]
                          #:read-head [read-head (if tls? read-tls-head read-plain-head)])
  (define listener (listen-on-loopback))
  (define-values (_host port _remote-host _remote-port)
    (tcp-addresses listener #t))
  (define heads '())
  (define (serve handler)
    (define-values (raw-in raw-out) (tcp-accept listener))
    (with-handlers ([exn:fail? void])
      (define-values (head in out) (read-head raw-in raw-out))
      (set! heads (cons head heads))
      (handler head in out)
      (close-output-port out))
    (close-output-port raw-out)
    (close-input-port raw-in))
  (define server
    (thread
     (lambda ()
       (for-each serve handlers)
       (let loop ()
         (serve (last handlers))
         (loop)))))
  (dynamic-wind
   void
   (lambda ()
     (proc (format "~a://127.0.0.1:~a/corpus.txt" (if tls? "https" "http") port)
           (lambda () (reverse heads))))
   (lambda ()
     (kill-thread server)
     (tcp-close listener))))

;; every host is answered by the handlers, over TLS with the test certificate
(define (call-with-proxy handlers proc)
  (call-with-server
   handlers
   #:read-head read-proxied-head
   (lambda (url requests)
     (define port (string->number (cadr (regexp-match #rx":([0-9]+)/" url))))
     (parameterize ([current-proxy-servers
                     (for/list ([scheme '("http" "https")])
                       (list scheme "127.0.0.1" port))]
                    [current-no-proxy-servers '()])
       (proc requests)))))

(define (refused-cut-download cache-variable load #:body [body #"cut"])
  (with-temporary-directory (cache)
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))]
                   [current-https-protocol (ssl-make-client-context 'auto)])
      (putenv cache-variable (path->string cache))
      (call-with-proxy
       (list (answer (chunked-without-end body)))
       (lambda (_requests)
         (define outcome
           (with-handlers ([exn:fail? exn-message])
             (load)
             "loaded"))
         (values outcome (find-files file-exists? cache)))))))
