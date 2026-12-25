#lang racket/base

(require (only-in json read-json)
         (only-in racket/dict in-dict)
         (only-in racket/file file->string)
         (only-in racket/list append-map)
         (only-in racket/match match)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt"
                  arange narrow ones reshape tensor tensor->bytes to transpose zeros)
         (only-in "../../nn.rkt" Linear mse-loss parameters sgd)
         "../../train.rkt"
         (only-in "safetensors-reader.rkt" read-safetensors))

(provide Answering
         dtypes
         files-in
         index-name
         index-of
         inputs
         named-entries
         shaped-outputs
         shard-bytes
         shard-files
         shard-name)

(define-trainer Answering (net answer)
  (define-init (procedure) (set! net (Linear 2 1)) (set! answer procedure))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (void))
  (define-test-step (x y) (void))
  (define-predict-step (x _y) (answer net (run-batch-index run) x)))

(define (inputs batches)
  (define rows (* 2 batches))
  (dataloader (tensor-dataset (reshape (to (arange (* 2 rows)) 'float32) rows 2) (ones rows 1))
              #:batch-size 2))

(define dtypes '(float32 float64 float16 bfloat16 int64 bool uint8))

(define (shaped-outputs i dt)
  (define grid (to (reshape (arange 12) 3 4) dt))
  (define special (to (tensor (list (+ i 0.0) 1.5 -0.0 2.0)) dt))
  (list (cons 'scalar (reshape (narrow special 0 1 1)))
        (cons 'empty (zeros 0 #:dtype dt))
        (cons 'empty-rows (zeros 0 4 #:dtype dt))
        (cons 'plain special)
        (cons 'again special)
        (cons 'transposed (transpose grid 0 1))
        (cons 'middle (narrow grid 1 1 2))
        (cons 'corner (transpose (narrow grid 1 2 2) 0 1))))

(define index-name "predictions.safetensors.index.json")

(define (shard-name k)
  (define digits (number->string k))
  (string-append "predictions-" (make-string (- 5 (string-length digits)) #\0) digits
                 ".safetensors"))

(define (files-in dir)
  (sort (map path->string (directory-list dir)) string<?))

(define (shard-files dir)
  (filter (lambda (name) (regexp-match? #rx"^predictions-" name)) (files-in dir)))

(define (index-of dir)
  (call-with-input-file (build-path dir index-name) read-json))

(define (shard-bytes dir name)
  (for/sum ([t (in-hash-values (read-safetensors (build-path dir name)))])
    (bytes-length (tensor->bytes t))))

(define (named-entries outputs)
  (define (keyed i keys tensors)
    (for/list ([key keys] [t tensors]) (cons (format "~a.~a" i key) t)))
  (append-map
   (lambda (i out)
     (match out
       [(? list?) (keyed i (in-naturals) out)]
       [(? hash?) (keyed i (hash-keys out #t) (map cdr (hash->list out #t)))]
       [_ (list (cons (number->string i) out))]))
   (build-list (length outputs) values)
   outputs))
