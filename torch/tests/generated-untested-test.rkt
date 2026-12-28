#lang racket/base

(module+ test
  (require (only-in racket/list append* make-list)
           rackunit
           (prefix-in g:
                      (only-in "../generated.rkt"
                               copy-sparse-to-sparse fbgemm-linear-fp16-weight
                               fbgemm-linear-fp16-weight-fp32-activation
                               fbgemm-linear-int8-weight
                               fbgemm-linear-int8-weight-fp32-activation
                               fbgemm-pack-gemm-matrix-fp16 fbgemm-pack-quantized-matrix
                               fbgemm-pack-quantized-matrix-kn gather gru-cell hspmm lstm-cell
                               lstm-input mkldnn-rnn-layer native-norm
                               native-norm-scalaropt-dim-dtype quantized-gru-cell
                               quantized-lstm-cell quantized-rnn-relu-cell
                               quantized-rnn-tanh-cell resize-as-sparse rnn-relu-cell
                               rnn-tanh-cell smm sparse-resize sparse-resize-and-clear sspaddmm))
           (only-in "../main.rkt"
                    * + backward! grad randn requires-grad! sum tensor tensor->list tensor-shape
                    zeros ~>))

  (define tolerance 1e-5)

  (define (sparse shape columns values)
    (define x (requires-grad! (apply zeros shape)))
    (~> x
        (g:gather 1 (tensor columns #:dtype 'int64) #t)
        (* (tensor values))
        sum
        backward!)
    (grad x))

  (define (dense t)
    (~> (apply zeros (tensor-shape t)) (+ t) tensor->list))

  (define s (sparse '(3 4) '((1) (0) (3)) '((2.0) (3.0) (5.0))))
  (define s-dense '(0.0 2.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 5.0))
  (define d (tensor '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0))))
  (define s-times-d '(6.0 8.0 3.0 6.0 35.0 40.0))

  (test-case "a gradient of gather is sparse, and every sparse op is called on one"
    (check-exn exn:fail? (lambda () (tensor->list s)))
    (check-equal? (dense s) s-dense))

  (test-case "a sparse matrix times a dense one"
    (check-equal? (dense (g:smm s d)) s-times-d)
    (check-equal? (dense (g:hspmm s d)) s-times-d)
    (define added (sparse '(3 2) '((0) (1) (0)) '((1.0) (10.0) (100.0))))
    (check-equal? (dense (g:sspaddmm added s d 2 3)) '(20.0 24.0 9.0 38.0 305.0 120.0)))

  (test-case "the norm of a sparse tensor"
    (check-equal? (tensor->list (g:native-norm s 1)) '(10.0))
    (check-within (tensor->list (g:native-norm s 2)) (list (sqrt 38.0)) tolerance)
    (check-equal? (tensor->list (g:native-norm-scalaropt-dim-dtype s 1 '(0 1) #f #f)) '(10.0)))

  (test-case "a sparse tensor copied or resized"
    (define other (sparse '(3 4) '((0) (2) (1)) '((7.0) (8.0) (9.0))))
    (define wide (sparse '(3 6) '((0) (2) (1)) '((7.0) (8.0) (9.0))))
    (define s-in-wide
      '(0.0 2.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 5.0 0.0 0.0))
    (check-equal? (dense (g:copy-sparse-to-sparse s other #f)) (dense other))
    (for ([resized (in-list (list (g:sparse-resize s '(3 6) 2 0) (g:resize-as-sparse s wide)))])
      (check-equal? (tensor-shape resized) '(3 6))
      (check-equal? (dense resized) s-in-wide))
    (check-equal? (dense (g:sparse-resize-and-clear s '(2 2) 2 0)) '(0.0 0.0 0.0 0.0))
    (check-equal? (dense s) s-dense))

  (define (call-if-built-in name use)
    (with-handlers ([(lambda (e) (and (exn:fail? e) (regexp-match? name (exn-message e))))
                     (lambda (e)
                       (printf "[generated-untested-test] skipped: ~a\n" (exn-message e)))])
      (use)))

  (test-case "a linear layer over FBGEMM's packed fp16 weights"
    (define weight (tensor '((1.0 -2.0 0.5) (0.25 3.0 -1.0))))
    (define x (tensor '((1.0 2.0 4.0) (-1.0 0.5 8.0))))
    (define bias (tensor '(10.0 20.0)))
    (call-if-built-in
     #rx"FBGEMM"
     (lambda ()
       (define packed (g:fbgemm-pack-gemm-matrix-fp16 weight))
       (for ([linear (in-list (list g:fbgemm-linear-fp16-weight
                                    g:fbgemm-linear-fp16-weight-fp32-activation))])
         (check-within (tensor->list (linear x packed bias)) '(9.0 22.25 12.0 13.25) tolerance)))))

  (define ih-weights '((1 -2 3) (0 5 -1)))
  (define hh-weights '((2 1) (-1 3)))

  (define (int8-weights rows)
    (tensor rows #:dtype 'int8))

  (define (offsets rows)
    (tensor (for/list ([row (in-list rows)]) (apply + row)) #:dtype 'int32))

  (test-case "a linear layer over FBGEMM's packed int8 weights"
    (define weight (int8-weights ih-weights))
    (define x (tensor '((-128.0 1.0 127.0) (2.0 3.0 4.0))))
    (define bias (tensor '(10.0 20.0)))
    (call-if-built-in
     #rx"FBGEMM"
     (lambda ()
       (for* ([packed (in-list (list (g:fbgemm-pack-quantized-matrix weight)
                                     (g:fbgemm-pack-quantized-matrix-kn weight 3 2)))]
              [linear (in-list (list g:fbgemm-linear-int8-weight
                                     g:fbgemm-linear-int8-weight-fp32-activation))])
         (check-equal? (tensor->list (linear x weight packed (offsets ih-weights) 0.5 0 bias))
                       '(135.5 -41.0 14.0 25.5))))))

  (test-case "a recurrent cell over FBGEMM's packed int8 weights answers as the float cell does"
    (define scale (/ 1.0 1024.0))
    (define x (tensor '((-128.0 1.0 127.0) (2.0 3.0 4.0))))
    (define hx (tensor '((-128.0 127.0) (7.0 1.0))))
    (define cx (tensor '((1.0 2.0) (3.0 -1.0))))
    (define (answers cell . arguments)
      (map tensor->list (call-with-values (lambda () (apply cell arguments)) list)))
    (call-if-built-in
     #rx"FBGEMM"
     (lambda ()
       (for ([quantized (in-list (list g:quantized-rnn-relu-cell g:quantized-rnn-tanh-cell
                                       g:quantized-gru-cell g:quantized-lstm-cell))]
             [float (in-list (list g:rnn-relu-cell g:rnn-tanh-cell g:gru-cell g:lstm-cell))]
             [gates (in-list '(1 1 3 4))]
             [state (in-list (list hx hx hx (list hx cx)))])
         (define ih (append* (make-list gates ih-weights)))
         (define hh (append* (make-list gates hh-weights)))
         (define (scaled rows)
           (* scale (tensor rows #:dtype 'float32)))
         (define biases
           (list (~> (make-list gates '(0.25 -0.5)) append* tensor)
                 (~> (make-list gates '(0.125 1.0)) append* tensor)))
         (define weights (map int8-weights (list ih hh)))
         (for ([actual (in-list (apply answers quantized x state
                                       (append weights biases
                                               (map g:fbgemm-pack-quantized-matrix weights)
                                               (map offsets (list ih hh))
                                               (list scale scale 0 0))))]
               [expected (in-list (apply answers float x state (scaled ih) (scaled hh) biases))])
           (check-within actual expected tolerance))))))

  (test-case "oneDNN's LSTM layer answers as lstm-input does"
    (define x (randn 5 2 3))
    (define weights (list (randn 16 3) (randn 16 4) (randn 16) (randn 16)))
    (define state (list (randn 1 2 4) (randn 1 2 4)))
    (define lstm-mode 2)
    (call-if-built-in
     #rx"MKLDNN"
     (lambda ()
       (define-values (output hidden cell _workspace)
         (apply g:mkldnn-rnn-layer x
                (append weights state (list #f '() lstm-mode 4 1 #t #f #f #f))))
       (define answers
         (call-with-values (lambda () (g:lstm-input x state weights #t 1 0.0 #f #f #f)) list))
       (for ([actual (in-list (list output hidden cell))] [expected (in-list answers)])
         (check-equal? (tensor-shape actual) (tensor-shape expected))
         (check-within (tensor->list actual) (tensor->list expected) tolerance))))))
