#lang racket/base

(require (only-in racket/file file->list)
         (only-in racket/format ~s)
         (only-in racket/function curry)
         (only-in racket/list append-map filter-map remove-duplicates split-at)
         (only-in racket/match match* match-define match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-append* string-join)
         (only-in threading ~>>)
         (only-in torch set-num-threads!)
         (only-in "frozen-files.rkt" write-frozen!)
         (only-in "layer-keys.rkt" constructor-signature record-case record-path))

(provide cases constructors)

(define-runtime-path cases-path "../layer-cases.rktd")

(define cases
  (append-map (match-lambda [(cons module calls) (map (curry list module) calls)])
              (file->list cases-path)))

(define case-constructor
  (match-lambda
    [`(,_ (let-values . ,_)) #f]
    [`(,module (,name . ,_)) (list module name)]))

(define constructors
  (~>> cases (filter-map case-constructor) remove-duplicates))

(define (format-item label item)
  (match* (label item)
    [((or 'arity 'next-draw 'object-name) _) (format " ~s" item)]
    [('callbacks (cons key names))
     (format "\n  (~s~a)" key (string-append* (map (curry format "\n   ~s") names)))]
    [(_ _) (format "\n  ~s" item)]))

(define (print-field field)
  (match-define (cons label items) field)
  (printf "\n (~s~a)" label (string-append* (map (curry format-item label) items))))

(define (print-record header fields)
  (printf "(~a" (string-join (map ~s header)))
  (for-each print-field fields)
  (displayln ")"))

(define (write-records!)
  (set-num-threads! 1)
  (define signatures (map (curry apply constructor-signature) constructors))
  (define fields-by-case (map (curry apply record-case) cases))
  (with-output-to-file record-path #:exists 'truncate/replace
    (lambda ()
      (for ([signature (in-list signatures)])
        (define-values (header fields) (split-at signature 3))
        (print-record header fields))
      (for-each print-record cases fields-by-case))))

(module+ main
  (write-frozen! "record-layer-keys" (list record-path) write-records!))
