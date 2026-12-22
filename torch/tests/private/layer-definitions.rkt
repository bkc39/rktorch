#lang racket/base

(require (only-in racket/file file->string)
         (only-in racket/match match match-lambda)
         (only-in racket/path file-name-from-path path-has-extension?)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in threading ~> ~>>))

(provide defined-names
         definitions-by-module)

(define-runtime-path torch-dir "../..")

(define definer-rx #px"\\(define-(?:layer|trainer|callback)\\s")

(define (definer? v)
  (memq v '(define-layer define-trainer define-callback)))

(define header-name
  (match-lambda
    [(list* (? definer?) (cons (? symbol? name) _) _) (list name)]
    [(list* (? definer?) (? symbol? name) (or '() (? pair?)) _) (list name)]
    [_ '()]))

(define (defined-names v)
  (match v
    [(cons head tail) (append (header-name v) (defined-names head) (names-within tail))]
    [_ '()]))

(define (names-within tail)
  (match tail
    [(cons v more) (append (defined-names v) (names-within more))]
    [_ '()]))

(define (read-module path)
  (parameterize ([read-accept-reader #t] [read-accept-lang #t])
    (call-with-input-file path read)))

(define (searched-directory? dir)
  (~> dir file-name-from-path path->string (member '("compiled" "tests")) not))

(define (exporting-module relative)
  (match (map path->string (explode-path relative))
    [(cons "nn" _) 'torch/nn]
    [(cons "train" _) 'torch/train]
    [_ (~>> (path-replace-extension relative #"") (format "torch/~a") string->symbol)]))

(define (source-files)
  (parameterize ([current-directory torch-dir])
    (for/list ([relative (in-directory #f searched-directory?)]
               #:when (path-has-extension? relative #".rkt"))
      relative)))

(define (definitions-by-module)
  (for*/fold ([table (hasheq)])
             ([relative (in-list (source-files))]
              [path (in-value (build-path torch-dir relative))]
              #:when (~>> path file->string (regexp-match? definer-rx)))
    (hash-update table (exporting-module relative)
                 (lambda (names) (append (~> path read-module defined-names) names))
                 '())))
