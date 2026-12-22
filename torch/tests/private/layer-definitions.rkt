#lang racket/base

(require (only-in racket/function curry)
         (only-in racket/list append-map)
         (only-in racket/match match match-lambda)
         (only-in racket/path file-name-from-path path-has-extension? path-only)
         (only-in threading ~> ~>>))

(provide defined-names
         definitions-by-module
         modules-in
         read-module)

(define torch-dir (path-only (collection-file-path "main.rkt" "torch")))

(define (definer? v)
  (memq v '(define-layer define-layer* define-trainer define-callback)))

(define header-name
  (match-lambda
    [(list* (? definer?) (cons (? symbol? name) _) _) (list name)]
    [(list* (? definer?) (? symbol? name) (or '() (? pair?)) _) (list name)]
    [_ '()]))

(define (defined-names v)
  (match v
    [(cons (or 'syntax 'quasisyntax) _) '()]
    [(? list?) (append (header-name v) (append-map defined-names v))]
    [_ '()]))

(define (read-module path)
  (parameterize ([read-accept-reader #t] [read-accept-lang #t])
    (call-with-input-file path read)))

(define (searched-directory? dir)
  (~> dir file-name-from-path path->string (member '("compiled" "tests")) not))

(define (library-module relative)
  (~>> (path-replace-extension relative #"") (format "torch/~a") string->symbol))

(define (modules-in dir)
  (for/list ([file (in-list (directory-list (build-path torch-dir dir)))]
             #:when (path-has-extension? file #".rkt"))
    (library-module (build-path dir file))))

(define (exporting-module relative)
  (match (map path->string (explode-path relative))
    [(cons "nn" _) 'torch/nn]
    [(cons "train" _) 'torch/train]
    [_ (library-module relative)]))

(define (source-files)
  (parameterize ([current-directory torch-dir])
    (for/list ([relative (in-directory #f searched-directory?)]
               #:when (path-has-extension? relative #".rkt"))
      relative)))

(define (definitions-by-module)
  (for*/fold ([table (hasheq)])
             ([relative (in-list (source-files))]
              [names (in-value (~> (build-path torch-dir relative) read-module defined-names))]
              #:when (pair? names))
    (hash-update table (exporting-module relative) (curry append names) '())))
