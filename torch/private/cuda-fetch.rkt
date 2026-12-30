#lang racket/base

(require (only-in file/unzip read-zip-directory unzip-entry)
         (only-in racket/contract/base -> ->* any listof)
         (only-in racket/file call-with-file-lock/timeout delete-directory/files make-directory*)
         (only-in racket/match match-define)
         (only-in racket/path path-only)
         (only-in racket/port copy-port)
         (only-in threading ~>)
         (only-in "../foreign/raw/cuda-package.rkt"
                  cuda-wheel
                  cuda-wheel-members
                  cuda-wheel-size
                  cuda-wheel?
                  holds-wheel?
                  locate-wheel
                  member-file
                  scope/c
                  wheel-directory
                  wheel-member-path)
         (only-in "contract.rkt" define/contract-out)
         (only-in "download.rkt" call-with-verified-download))

(define licences "https://docs.nvidia.com/cuda/eula/")

(define (say form . arguments)
  (printf "torch: ~a\n" (apply format form arguments))
  (flush-output))

(define (call-with-part target proc)
  (define part (path-add-extension target #".part" #"."))
  (define (remove-part!)
    (delete-directory/files part #:must-exist? #f))
  (dynamic-wind remove-part! (lambda () (proc part)) remove-part!))

;; The system frees the lock of a process that dies.
(define (call-with-download-lock target timeout thunk)
  (define lock (path-add-extension target #".lock" #"."))
  (define deadline (+ (current-inexact-monotonic-milliseconds) (* 1000 timeout)))
  (make-directory* (path-only target))
  (let wait ([announced? #f])
    (call-with-file-lock/timeout
     #f 'exclusive thunk
     (lambda ()
       (when (>= (current-inexact-monotonic-milliseconds) deadline)
         (error 'torch "another process still holds the lock file ~a after ~a s" lock timeout))
       (unless announced?
         (say "waiting for another download (~a)" lock))
       (wait #t))
     #:lock-file lock
     #:max-delay 1)))

(define (unpack! archive wheel directory)
  (define entries (read-zip-directory archive))
  (make-directory* directory)
  (for ([member (in-list (cuda-wheel-members wheel))])
    (unzip-entry archive entries (string->bytes/utf-8 (wheel-member-path member))
                 (lambda (_name _directory? in)
                   (call-with-output-file (member-file directory member)
                     (lambda (out) (copy-port in out)))))))

(define (install! wheel target timeout pause)
  (match-define (cuda-wheel name _ url sha256 size _) wheel)
  (define who (string->symbol name))
  (call-with-part
   target
   (lambda (part)
     (call-with-verified-download
      who url part size sha256
      #:limit (add1 size)
      #:timeout timeout
      #:pause pause
      (lambda (archive)
        (say "unpacking ~a" name)
        (define unpacked (build-path part "lib"))
        (unpack! archive wheel unpacked)
        (unless (holds-wheel? unpacked wheel)
          (error who "the files in ~a are not of the pinned sizes" url))
        (delete-directory/files target #:must-exist? #f)
        (rename-file-or-directory unpacked target))))))

(define (fetch-wheel! wheel scope present? timeout lock-timeout pause)
  (match-define (cuda-wheel name version _ _ size _) wheel)
  (define target
    (or (wheel-directory scope wheel)
        (error 'torch "this Racket has no share directory to download into")))
  (call-with-download-lock
   target
   lock-timeout
   (lambda ()
     (unless (present? wheel)
       (say "downloading ~a ~a (~a MB)" name version (real->decimal-string (/ size 1e6) 1))
       (install! wheel target timeout pause)))))

(define/contract-out (fetch-wheels! wheels scope
                                    #:timeout [timeout 60]
                                    #:lock-timeout [lock-timeout 1800]
                                    #:pause [pause sleep])
  (->* [(listof cuda-wheel?) scope/c]
       [#:timeout real? #:lock-timeout real? #:pause (-> real? any)]
       any)
  (define scopes (if (eq? scope 'user) '(user installation) '(installation)))
  (define (present? wheel)
    (locate-wheel wheel scopes))
  (define missing (filter (lambda (wheel) (not (present? wheel))) wheels))
  (unless (null? missing)
    (say "downloading ~a of NVIDIA's packages (~a GB) from PyPI, under NVIDIA's licences, ~a"
         (length missing)
         (~> (map cuda-wheel-size missing) (apply + _) (/ 1e9) (real->decimal-string 1))
         licences))
  (for ([wheel (in-list missing)])
    (fetch-wheel! wheel scope present? timeout lock-timeout pause)))
