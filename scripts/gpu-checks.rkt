#lang racket/base

;; racket gpu-checks.rkt <cuda|cpu> <recorded-loss> <tolerance>
;; scripts/release/gpu-gate.sh runs it on the installed packages.

(require (only-in racket/file file->lines)
         (only-in racket/list first last)
         (only-in racket/match match)
         (only-in racket/string string-join)
         (only-in torch
                  - @ abs conv2d cuda-available? device-type item manual-seed! max randn
                  to-device ~>)
         (only-in torch/foreign/raw/cuda-package installed-manifest preload-files)
         (only-in torch/generated linalg-solve)
         (only-in torch/scribblings/examples/04-mlp run-example))

(define (check name measure)
  (define-values (value ok?)
    (with-handlers ([exn:fail? (λ (e) (values (exn-message e) #f))])
      (measure)))
  (printf "| ~a | ~a | ~a |\n"
          name
          (regexp-replace* #px"\\s*[|\n]\\s*" (format "~a" value) " / ")
          (if ok? "PASS" "FAIL")))

(define (mapped-files)
  (for*/list ([line (in-list (file->lines "/proc/self/maps"))]
              [file (in-value (regexp-match #rx"/.*$" line))]
              #:when file)
    (car file)))

(define (shim-from collection)
  (define shim (path->string (collection-file-path "libtorchrkt.so" collection)))
  (values shim (and (member shim (mapped-files)) #t)))

(define (nvidia-files-mapped)
  (define files (map path->string (preload-files (installed-manifest))))
  (match (remove* (mapped-files) files)
    ['() (values (format "all ~a" (length files)) #t)]
    [missing (values (string-join missing ", " #:before-first "not mapped: ") #f)]))

(define (agrees-with-cpu f . arguments)
  (define (on device)
    (~> (apply f (map (λ (t) (to-device t device)) arguments))
        (to-device 'cpu)))
  (define difference (~> (- (on 'cuda) (on 'cpu)) abs max item))
  (values (format "differs from the CPU's by at most ~a" difference) (<= difference 1e-4)))

(define (train)
  (define-values (losses _net device) (run-example))
  (values losses (device-type device)))

(define (losses-near record tolerance)
  (define-values (losses device) (train))
  (values (format "last loss ~a on ~a; the record is ~a, within ~a" (last losses) device record tolerance)
          (and (eq? device 'cuda) (~> (last losses) (- record) magnitude (<= tolerance)))))

(define (losses-fall)
  (define-values (losses device) (train))
  (values (format "loss ~a, then ~a, on ~a" (first losses) (last losses) device)
          (and (eq? device 'cpu) (< (last losses) (first losses)))))

(define (check-cuda record tolerance)
  (manual-seed! 0)
  (check "`(cuda-available?)`" (λ () (values (cuda-available?) (cuda-available?))))
  (check "the shim is the CUDA package's" (λ () (shim-from "torch-native-cuda")))
  (check "matmul" (λ () (agrees-with-cpu @ (randn 64 64) (randn 64 64))))
  (check "conv2d (cuDNN)" (λ () (agrees-with-cpu conv2d (randn 2 3 16 16) (randn 4 3 3 3))))
  (check "linear solve (cuSOLVER)"
         (λ () (agrees-with-cpu (λ (a b) (linalg-solve a b #t)) (randn 8 8) (randn 8 2))))
  (check "NVIDIA's libraries are mapped" nvidia-files-mapped)
  (check "04-mlp" (λ () (losses-near record tolerance))))

(define (check-cpu)
  (check "`(cuda-available?)`" (λ () (values (cuda-available?) (not (cuda-available?)))))
  (check "the shim is the CPU package's" (λ () (shim-from "torch-native")))
  (check "04-mlp" losses-fall))

(module+ main
  (match (current-command-line-arguments)
    [(vector "cuda" record tolerance)
     (check-cuda (string->number record) (string->number tolerance))]
    [(vector "cpu" _ _) (check-cpu)]))
