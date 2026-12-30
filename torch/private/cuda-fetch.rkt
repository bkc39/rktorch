#lang racket/base

(require (only-in file/unzip read-zip-directory unzip-entry)
         (only-in racket/contract/base -> ->* any listof or/c)
         (only-in racket/file call-with-file-lock/timeout delete-directory/files make-directory*)
         (only-in racket/path path-only)
         (only-in racket/port copy-port)
         (only-in "../foreign/raw/cuda-package.rkt"
                  cuda-wheel-members
                  cuda-wheel-name
                  cuda-wheel-sha256
                  cuda-wheel-size
                  cuda-wheel-url
                  cuda-wheel-version
                  cuda-wheel?
                  holds-wheel?
                  locate-wheel
                  member-file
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
(define (call-with-download-lock target thunk)
  (define lock (path-add-extension target #".lock" #"."))
  (make-directory* (path-only target))
  (let wait ([announced? #f])
    (call-with-file-lock/timeout
     #f 'exclusive thunk
     (lambda ()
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
  (define who (string->symbol (cuda-wheel-name wheel)))
  (call-with-part
   target
   (lambda (part)
     (call-with-verified-download
      who (cuda-wheel-url wheel) part (cuda-wheel-size wheel) (cuda-wheel-sha256 wheel)
      #:limit (add1 (cuda-wheel-size wheel))
      #:timeout timeout
      #:pause pause
      (lambda (archive)
        (define unpacked (build-path part "lib"))
        (unpack! archive wheel unpacked)
        (unless (holds-wheel? unpacked wheel)
          (error who "the files in ~a are not of the pinned sizes" (cuda-wheel-url wheel)))
        (delete-directory/files target #:must-exist? #f)
        (rename-file-or-directory unpacked target))))))

(define (fetch-wheel! wheel scope present? timeout pause)
  (define target
    (or (wheel-directory scope wheel)
        (error 'torch "this Racket has no share directory to download into")))
  (call-with-download-lock
   target
   (lambda ()
     (unless (present? wheel)
       (say "downloading ~a ~a (~a MB)" (cuda-wheel-name wheel) (cuda-wheel-version wheel)
            (real->decimal-string (/ (cuda-wheel-size wheel) 1e6) 1))
       (install! wheel target timeout pause)))))

(define/contract-out (fetch-wheels! wheels scope #:timeout [timeout 60] #:pause [pause sleep])
  (->* [(listof cuda-wheel?) (or/c 'user 'installation)]
       [#:timeout real? #:pause (-> real? any)]
       any)
  (define scopes (if (eq? scope 'user) '(user installation) '(installation)))
  (define (present? wheel)
    (locate-wheel wheel scopes))
  (define missing (filter (lambda (wheel) (not (present? wheel))) wheels))
  (unless (null? missing)
    (say "downloading ~a of NVIDIA's packages (~a GB) from PyPI, under NVIDIA's licences, ~a"
         (length missing)
         (real->decimal-string (/ (apply + (map cuda-wheel-size missing)) 1e9) 1)
         licences))
  (for ([wheel (in-list missing)])
    (fetch-wheel! wheel scope present? timeout pause)))
