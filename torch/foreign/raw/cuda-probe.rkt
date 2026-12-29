#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in racket/contract/base -> ->* >=/c any/c or/c) ;; noqa
         (only-in racket/format ~a)
         (only-in racket/match == match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-join)
         (only-in "../../private/contract.rkt" define/checked-out)
         (only-in "process-wide.rkt" once-per-process))

(define-runtime-path driver-program "cuda-driver.rkt")

(define (call-with-custodian proc)
  (define custodian (make-custodian))
  (dynamic-wind
   void
   (lambda () (parameterize ([current-custodian custodian]) (proc)))
   (lambda () (custodian-shutdown-all custodian))))

(define (start-program program)
  (define discard (open-output-file "/dev/null" #:exists 'append))
  (define-values (process out in _err)
    (parameterize ([current-subprocess-custodian-mode 'kill])
      (subprocess #f #f discard (find-exe) "-O" "none" program)))
  (close-output-port in)
  (values process out))

(define (driver-answer? datum)
  (match datum
    ['none #t]
    [(list 'error (? exact-integer?)) #t]
    [(list 'driver
           (? exact-integer?)
           (list (list (? exact-integer?) (? exact-integer?)) ...)
           (or #f (? string?)))
     #t]
    [_ #f]))

(define/checked-out (driver-state? v)
  (-> any/c boolean?)
  (match v
    [(or 'crashed 'unreadable (list 'timeout (? real?))) #t]
    [_ (driver-answer? v)]))

(define (read-answer out)
  (define answer
    (with-handlers ([exn:fail:read? (lambda (_) 'unreadable)])
      (read out)))
  (cond
    [(eof-object? answer) 'crashed]
    [(driver-answer? answer) answer]
    [else 'unreadable]))

;; In a process of its own: a broken driver can hang or crash, and a cuInit here
;; would leave every forked child with a CUDA it cannot use.
(define/checked-out (probe-driver #:program [program driver-program] #:within [seconds 20])
  (->* [] [#:program path-string? #:within (>=/c 0)] driver-state?)
  (with-handlers ([exn:fail? (lambda (_) 'crashed)])
    (call-with-custodian
     (lambda ()
       (define-values (process out) (start-program program))
       (cond
         [(not (sync/timeout seconds process)) (list 'timeout seconds)]
         [(zero? (subprocess-status process)) (read-answer out)]
         [else 'crashed])))))

(define/checked-out (cuda-driver-state)
  (-> driver-state?)
  (once-per-process #"rktorch-cuda-driver" probe-driver))

(define/checked-out (driver-state-directory state)
  (-> driver-state? (or/c string? #f))
  (match state
    [(list 'driver _ _ directory) directory]
    [_ #f]))

(define oldest-cuda 13000)
(define oldest-capability '(7 5))
(match-define (list oldest-major oldest-minor) oldest-capability)
(define driver-mismatch 803)
(define no-device 100)

(define (cuda-version->string version)
  (~a (quotient version 1000) "." (quotient (remainder version 1000) 10)))

(define (recent-enough? capability)
  (match-define (list major minor) capability)
  (or (> major oldest-major)
      (and (= major oldest-major) (>= minor oldest-minor))))

(define (capability->string capability)
  (match-define (list major minor) capability)
  (~a major "." minor))

(define (no-device-reason)
  (define visible (getenv "CUDA_VISIBLE_DEVICES"))
  (~a "the NVIDIA driver shows no GPU"
      (if visible (format " (CUDA_VISIBLE_DEVICES is ~s)" visible) "")))

(define see-nvidia-smi "check that `nvidia-smi` works")

(define/checked-out (unusable-driver-reason state)
  (-> driver-state? (or/c string? #f))
  (match state
    ['none "no NVIDIA driver (libcuda.so.1) was found"]
    [(list 'driver version _ _)
     #:when (< version oldest-cuda)
     (format "the NVIDIA driver supports CUDA ~a, and CUDA ~a needs driver 580 or later"
             (cuda-version->string version) (cuda-version->string oldest-cuda))]
    [(or (list 'driver _ '() _) (list 'error (== no-device))) (no-device-reason)]
    [(list 'driver _ capabilities _)
     (and (not (ormap recent-enough? capabilities))
          (format "no GPU is Turing or newer (compute capability ~a): this machine has ~a"
                  (capability->string oldest-capability)
                  (string-join (map capability->string capabilities) ", ")))]
    [(list 'error (== driver-mismatch))
     (string-append "the NVIDIA kernel module and libraries are of different versions"
                    " (error 803): reboot")]
    [(list 'error code)
     (format "the NVIDIA driver answered with error ~a: ~a" code see-nvidia-smi)]
    [(list 'timeout seconds)
     (format "the NVIDIA driver did not answer within ~a s: ~a" seconds see-nvidia-smi)]
    ['crashed (format "asking the NVIDIA driver for its GPUs crashed: ~a" see-nvidia-smi)]
    [_ (format "the NVIDIA driver's answer could not be read: ~a" see-nvidia-smi)]))
