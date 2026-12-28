#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in racket/format ~a)
         (only-in racket/match == match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-join)
         (only-in "process-wide.rkt" once-per-process))

(provide cuda-driver-state
         driver-state-directory
         probe-driver
         unusable-driver-reason)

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
      (subprocess #f #f discard (find-exe) program)))
  (close-output-port in)
  (values process out))

(define (answer-of process out)
  (define answer (and (zero? (subprocess-status process)) (read out)))
  (if (or (not answer) (eof-object? answer)) 'crashed answer))

;; In a process of its own: a broken driver can hang or crash, and a cuInit here
;; would leave every forked child with a CUDA it cannot use.
(define (probe-driver #:program [program driver-program] #:within [seconds 20])
  (with-handlers ([exn:fail? (lambda (_) 'crashed)])
    (call-with-custodian
     (lambda ()
       (define-values (process out) (start-program program))
       (if (sync/timeout seconds process)
           (answer-of process out)
           (list 'timeout seconds))))))

(define (cuda-driver-state)
  (once-per-process #"rktorch-cuda-driver" probe-driver))

(define (driver-state-directory state)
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

(define (unusable-driver-reason state)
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
    [_ (format "asking the NVIDIA driver for its GPUs crashed: ~a" see-nvidia-smi)]))
