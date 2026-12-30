#lang racket/base

;; The parity cases need Python torch (inside `nix develop`) and self-skip
;; without it.

(module+ test
  (require (only-in ffi/unsafe _int _intptr _pointer cast ptr-ref)
           (only-in racket/file make-temporary-file)
           (only-in racket/list append-map)
           (only-in racket/match match-define)
           rackunit
           (only-in "../foreign/error.rkt" exn:fail:rktorch:oom)
           (only-in "../generated.rkt" cudnn-rnn-flatten-weight)
           "../main.rkt"
           "../nn.rkt"
           (only-in (submod "../nn/recurrent.rkt" private)
                    cudnn-refusal? flatten-refused? flattened-signature
                    record-flattened! storage-signature)
           (only-in "private/blame.rkt" blames-caller?)
           "private/python-env.rkt")

  (define (flat ts)
    (append-map tensor->list ts))

  (define (check-close actual expected label [tolerance tol])
    (check-equal? (length actual) (length expected)
                  (format "~a: value count" label))
    (for ([a (in-list actual)] [e (in-list expected)] [i (in-naturals)])
      (check-= a e tolerance (format "~a: value ~a" label i))))

  (test-case "LSTM names its parameters as nn.LSTM does"
    (define net (LSTM 3 4 #:num-layers 2 #:bidirectional? #t))
    (check-equal? (map car (named-parameters net))
                  (for*/list ([layer '(0 1)]
                              [suffix '("" "_reverse")]
                              [stem '("weight_ih" "weight_hh"
                                      "bias_ih" "bias_hh")])
                    (format "~a_l~a~a" stem layer suffix)))
    (check-equal? (tensor-shape (cdr (assoc "weight_ih_l0" (named-parameters net))))
                  '(16 3))
    (check-equal? (tensor-shape
                   (cdr (assoc "weight_ih_l1_reverse" (named-parameters net))))
                  '(16 8))
    (check-equal? (length (parameters (GRU 3 4 #:bias? #f))) 2)
    (check-pred lstm? net)
    (check-false (gru? net))
    (check-pred layer? net))

  (test-case "forward answers output and final state as values"
    (define lstm (LSTM 3 4))
    (define-values (out h c) (lstm (randn 5 2 3)))
    (check-equal? (tensor-shape out) '(5 2 4))
    (check-equal? (tensor-shape h) '(1 2 4))
    (check-equal? (tensor-shape c) '(1 2 4))
    (define gru (GRU 3 4 #:batch-first? #t #:bidirectional? #t))
    (define-values (gru-out gru-h) (gru (randn 2 5 3)))
    (check-equal? (tensor-shape gru-out) '(2 5 8))
    (check-equal? (tensor-shape gru-h) '(2 2 4)))

  (test-case "a carried state continues the sequence"
    (manual-seed! 0)
    (define gru (GRU 3 4))
    (define x (randn 6 2 3))
    (define-values (whole _h) (gru x))
    (define-values (_first h-mid) (gru (narrow x 0 0 3)))
    (define-values (second _h-end) (gru (narrow x 0 3 3) h-mid))
    (check-close (tensor->list second) (tensor->list (narrow whole 0 3 3))
                 "second half" 1e-6))

  (test-case "the state arguments come all together or not at all"
    (define lstm (LSTM 3 4))
    (check-exn #rx"LSTM: arity mismatch.*expected: 1 or 3\n  given: 2"
               (lambda () (lstm (randn 5 2 3) (zeros 1 2 4))))
    (check-exn exn:fail:contract:arity?
               (lambda () (lstm (randn 5 2 3) (zeros 1 2 4))))
    (check-exn #rx"GRU: arity mismatch.*expected: 1 or 2\n  given: 3"
               (lambda () ((GRU 3 4) (randn 5 2 3) (zeros 1 2 4) (zeros 1 2 4))))
    (check-exn #rx"LSTM: contract violation.*rank-3 tensor"
               (lambda () (lstm (randn 5 3))))
    (check-exn #rx"LSTM: contract violation.*rank-3 tensor"
               (lambda () (lstm '(1 2 3))))
    (check-exn exn:fail:contract:arity?
               (lambda () ((GRU 3 4))))
    (check-exn #rx"LSTM"
               (lambda () ((LSTM 3 4))))
    (check-exn #rx"GRU: contract violation.*rank-3 tensor"
               (lambda () ((GRU 3 4) (randn 5 2 3) (zeros 2 4))))
    (check-exn #rx"RNN: arity mismatch.*expected: 1 or 2\n  given: 3"
               (lambda () ((RNN 3 4) (randn 5 2 3) (zeros 1 2 4) (zeros 1 2 4))))
    (check-exn #rx"RNN: contract violation.*rank-3 tensor"
               (lambda () ((RNN 3 4) (randn 5 3)))))

  (define blames-the-caller? (blames-caller? "caller"))

  (define (rank-violation? e)
    (and (blames-the-caller? e)
         (regexp-match? #rx"contract violation\n  expected: \"rank-3 tensor\""
                        (exn-message e))))

  (define ((violation? who sentence) e)
    (and (blames-the-caller? e)
         (regexp-match? (format "^~a: contract violation.*~a\n"
                                who (regexp-quote sentence))
                        (exn-message e))))

  (define (check-size-error who sentence layer . args)
    (check-exn (violation? who sentence)
               (lambda () (apply layer args))
               sentence))

  (test-case "an LSTM's states each have the shape the input calls for"
    (define lstm (LSTM 3 4 #:batch-first? #t))
    (define x (randn 5 2 3))
    (define good (zeros 1 5 4))
    (for ([shape '((1 2 4) (1 1 4) (2 5 4) (1 5 3))]
          [got '("[1, 2, 4]" "[1, 1, 4]" "[2, 5, 4]" "[1, 5, 3]")])
      (define bad (apply zeros shape))
      (check-size-error
       "LSTM"
       (string-append "Expected hidden[0] size (1, 5, 4), got " got)
       lstm x bad good)
      (check-size-error
       "LSTM"
       (string-append "Expected hidden[1] size (1, 5, 4), got " got)
       lstm x good bad))
    (define-values (_out h c) (lstm x good good))
    (check-equal? (map tensor-shape (list h c)) '((1 5 4) (1 5 4))))

  (test-case "a GRU's or an RNN's state has the shape the input calls for"
    (define x (randn 5 2 3))
    (for* ([make (in-list (list GRU RNN))]
           [(dims got) (in-parallel '((1 5 4) (2 2 4) (1 2 5))
                                    '("[1, 5, 4]" "[2, 2, 4]" "[1, 2, 5]"))])
      (check-size-error (object-name make)
                        (string-append "Expected hidden size (1, 2, 4), got " got)
                        (make 3 4) x (apply zeros dims))))

  (test-case "a state counts every layer and direction"
    (define x (randn 5 2 3))
    (define short (zeros 2 2 4))
    (check-size-error
     "LSTM" "Expected hidden[0] size (4, 2, 4), got [2, 2, 4]"
     (LSTM 3 4 #:num-layers 2 #:bidirectional? #t) x short short)
    (check-size-error
     "GRU" "Expected hidden size (4, 2, 4), got [2, 2, 4]"
     (GRU 3 4 #:num-layers 2 #:bidirectional? #t) x short)
    (check-size-error
     "RNN" "Expected hidden size (4, 2, 4), got [2, 2, 4]"
     (RNN 3 4 #:num-layers 2 #:bidirectional? #t) x short))

  (test-case "the input's last dimension is the layer's input size"
    (for ([width '(1 2 5)])
      (define message
        (format "input.size(-1) must be equal to input_size. Expected 3, got ~a"
                width))
      (define x (randn 5 2 width))
      (check-size-error "LSTM" message (LSTM 3 4) x)
      (check-size-error "GRU" message (GRU 3 4) x)
      (check-size-error "RNN" message (RNN 3 4) x)))

  (test-case "the input and every state have rank three"
    (define x (randn 5 2 3))
    (define good (zeros 1 2 4))
    (define flat-state (zeros 2 4))
    (define deep-state (zeros 1 1 2 4))
    (for ([(layer args)
           (in-parallel
            (list (LSTM 3 4) (LSTM 3 4) (LSTM 3 4) (LSTM 3 4) (GRU 3 4)
                  (LSTM 3 4) (LSTM 3 4) (GRU 3 4))
            (list (list x flat-state good) (list x good flat-state)
                  (list x flat-state flat-state) (list x good deep-state)
                  (list x deep-state)
                  (list (randn 5 3) good good)
                  (list (randn 1 5 2 3) good good) (list (randn 5 3) good)))])
      (check-exn rank-violation? (lambda () (apply layer args)))))

  (test-case "the ranks are reported first, then the width, then each state"
    (define lstm (LSTM 3 4))
    (define bad (zeros 1 5 4))
    (define worse (zeros 1 2 5))
    (check-exn rank-violation?
               (lambda () (lstm (randn 5 2 5) bad (zeros 2 4))))
    (check-size-error
     "LSTM"
     "input.size(-1) must be equal to input_size. Expected 3, got 5"
     lstm (randn 5 2 5) bad worse)
    (check-size-error
     "LSTM" "Expected hidden[0] size (1, 2, 4), got [1, 5, 4]"
     lstm (randn 5 2 3) bad worse))

  (test-case "a copied, rebuilt, moved or loaded layer still checks"
    (define source (LSTM 3 4))
    (define moved (to (LSTM 3 4) 'float64))
    (define loaded (LSTM 3 4))
    (define path (make-temporary-file "rkt-lstm-~a.safetensors"))
    (save-state! source path)
    (load-state! loaded path)
    (delete-file path)
    (define (same-child _name child) child)
    (for ([layer (list (layer-copy source)
                       (layer-rebuild source same-child values)
                       moved
                       loaded)])
      (match-define (list x good bad)
        (for/list ([shape '((5 2 3) (1 2 4) (1 5 4))])
          (apply zeros shape #:dtype (~> (parameters layer) car dtype))))
      (check-size-error
       "LSTM" "Expected hidden[1] size (1, 2, 4), got [1, 5, 4]"
       layer x good bad)
      (define-values (_out h _c) (layer x good good))
      (check-equal? (tensor-shape h) '(1 2 4))))

  (test-case "inter-layer dropout is a training-mode behaviour"
    (manual-seed! 0)
    (define gru (GRU 3 4 #:num-layers 2 #:dropout 0.5))
    (define x (randn 5 2 3))
    (define (run)
      (define-values (out _h) (gru x))
      (tensor->list out))
    (check-not-equal? (run) (run))
    (eval! gru)
    (check-equal? (run) (run)))

  (test-case "to moves a recurrent layer through its own move path"
    (define gru (GRU 3 4))
    (check-eq? (to gru 'float64) gru)
    (check-equal? (map dtype (parameters gru))
                  '(float64 float64 float64 float64))
    (define-values (out _h) (gru (randn 5 2 3 #:dtype 'float64)))
    (check-equal? (dtype out) 'float64))

  (test-case "the input dtype has to be the layer's"
    (define lstm (LSTM 3 4))
    (to lstm 'float64)
    ;; ATen picks oneDNN on the input's dtype and then reads the weights, so
    ;; this is the documented mkldnn message rather than a mismatch report
    (check-exn exn:fail? (lambda () (lstm (randn 5 2 3)))))

  (test-case "a bare recurrent layer is a forward trough, once"
    (define (trough-minors)
      (cdr (assq 'trough-minors (finalizer-diagnostics))))
    (define no-backoff +inf.0)
    (define gru (GRU 512 512 #:batch-first? #t))
    (define x (zeros 1 8 512))
    (parameterize ([native-collect-margin (* 1 1024 1024)]
                   [native-collect-budget no-backoff])
      (define before (trough-minors))
      (define-values (out _h) (with-no-grad (gru x)))
      (check-equal? (- (trough-minors) before) 1
                    "a hand-written gen:layer must reach the forward trough")
      (check-equal? (tensor-shape out) '(1 8 512))
      (define with-grad (trough-minors))
      (define-values (train-out _th) (gru x))
      (check-equal? (trough-minors) with-grad
                    "with gradients on a layer call is the peak, not a trough")
      (check-equal? (tensor-shape train-out) '(1 8 512))))

  (for ([make (in-list (list GRU RNN))])
    (define who (object-name make))

    (test-case (format "~a: a forward records the weights' addresses" who)
      (define layer (make 3 4))
      (define weights (parameters layer))
      (check-false (flattened-signature (car weights)))
      (define-values (out _h) (layer (randn 5 2 3)))
      (check-equal? (tensor-shape out) '(5 2 4))
      (check-equal? (flattened-signature (car weights))
                    (storage-signature weights)))

    (test-case (format "~a: a move that changes nothing keeps the weights' addresses" who)
      (define layer (make 3 4))
      (define weights (parameters layer))
      (define-values (_out _h) (layer (randn 5 2 3)))
      (to layer 'cpu)
      (check-equal? (flattened-signature (car weights))
                    (storage-signature weights)))

    (test-case (format "~a: a move that rebinds the storage is re-recorded by the next forward" who)
      (define layer (make 3 4))
      (define weights (parameters layer))
      (define (recorded) (flattened-signature (car weights)))
      (define-values (_out _h) (layer (randn 5 2 3)))
      (to layer 'float64)
      (check-not-equal? (recorded) (storage-signature weights))
      (define-values (wide _wh) (layer (randn 5 2 3 #:dtype 'float64)))
      (check-equal? (dtype wide) 'float64)
      (check-equal? (recorded) (storage-signature weights))))

  (test-case "a nested recurrent layer re-records after its parent moves"
    (define-layer Wrap (inner) ;; noqa
      #:init ()
      (set! inner (LSTM 3 4))
      #:forward (x)
      (let-values ([(out _h _c) (inner x)]) out))
    (define net (Wrap))
    (define weights (parameters net))
    (define (recorded) (flattened-signature (car weights)))
    (~> (randn 5 2 3) net void)
    (check-equal? (recorded) (storage-signature weights))
    (to net 'float64)
    (~> (randn 5 2 3 #:dtype 'float64) net void)
    (check-equal? (recorded) (storage-signature weights)))

  (test-case "element addresses alone do not pass for the recorded packing"
    (define gru (GRU 3 4))
    (define weights (parameters gru))
    (define real (storage-signature weights))
    (define one-storage (cdr (car real)))
    (record-flattened! (car weights)
                       (for/list ([entry (in-list real)])
                         (cons (car entry) one-storage)))
    (define-values (out _h) (gru (randn 5 2 3)))
    (check-equal? (tensor-shape out) '(5 2 4))
    (check-equal? (flattened-signature (car weights)) real
                  "copies at the packed offsets read as still packed"))

  (test-case "only an answer from cudnn reads as a refusal to flatten"
    (define (raised message make)
      (make message (current-continuation-marks)))
    (define fault
      (with-handlers ([(lambda (_) #t) values])
        (ptr-ref (cast 8 _intptr _pointer) _int)))
    (check-true (cudnn-refusal? (raised "cudnn refused" exn:fail)))
    (check-false (cudnn-refusal? fault)
                 "a native fault would be swallowed as a refusal")
    (check-false (cudnn-refusal? (raised "out of memory" exn:fail:rktorch:oom)))
    (check-false (cudnn-refusal? (raised "bad argument" exn:fail:contract)))
    (check-false (cudnn-refusal? 'not-an-exception)))

  (test-case "constructor contracts"
    (check-exn exn:fail:contract? (lambda () (LSTM 0 4)))
    (check-pred gru? (GRU 3 4 #:num-layers 2 #:dropout 1.0))
    (check-exn exn:fail:contract? (lambda () (GRU 3 4 #:dropout 1.5)))
    (check-exn exn:fail:contract? (lambda () (GRU 3 4 #:num-layers 0))))

  (test-case "a checkpoint round-trips through the PyTorch names"
    (define source (LSTM 3 4 #:bidirectional? #t))
    (define target (LSTM 3 4 #:bidirectional? #t))
    (define path (make-temporary-file "rkt-lstm-~a.safetensors"))
    (save-state! source path)
    (load-state! target path)
    (delete-file path)
    (check-equal? (map car (state-dict source))
                  (map car (named-parameters source)))
    (check-equal? (flat (parameters target)) (flat (parameters source))))

  (test-case "clip-grad-norm! scales every gradient by one factor"
    (define a (tensor '(3.0 0.0) #:requires-grad? #t))
    (define b (tensor '(0.0 4.0) #:requires-grad? #t))
    (define unused (tensor '(1.0) #:requires-grad? #t))
    (backward! (sum (+ (* a a 0.5) (* b b 0.5))))
    (define total (clip-grad-norm! (list a b unused) 1.0))
    (check-= (item total) 5.0 1e-6)
    (check-close (tensor->list (grad a)) '(0.6 0.0) "grad a" 1e-5)
    (check-close (tensor->list (grad b)) '(0.0 0.8) "grad b" 1e-5)
    (check-false (has-grad? unused)))

  (test-case "gradients already inside the bound are left alone"
    (define a (tensor '(0.3 0.4) #:requires-grad? #t))
    (backward! (sum (* a a 0.5)))
    (check-= (item (clip-grad-norm! (list a) 1.0)) 0.5 1e-6)
    (check-close (tensor->list (grad a)) '(0.3 0.4) "grad" 1e-6))

  (test-case "clip-grad-norm! with nothing to clip answers zero"
    (check-= (item (clip-grad-norm! '() 1.0)) 0.0 0.0)
    (check-exn exn:fail:contract? (lambda () (clip-grad-norm! '() -1))))

  (test-case "a bound of zero zeroes the gradients and still answers the norm"
    (define a (tensor '(3.0 4.0) #:requires-grad? #t))
    (backward! (sum (* a a 0.5)))
    (check-= (item (clip-grad-norm! (list a) 0)) 5.0 1e-6)
    (check-equal? (tensor->list (grad a)) '(0.0 0.0)))

  (define (check-layer-parity expected make label)
    (manual-seed! 0)
    (define net (make))
    (check-equal? (map car (named-parameters net)) (hash-ref expected 'names)
                  (format "~a: parameter names" label))
    (check-equal? (map tensor-shape (parameters net)) (hash-ref expected 'shapes)
                  (format "~a: parameter shapes" label))
    (check-close (flat (parameters net)) (hash-ref expected 'params)
                 (format "~a: seeded init" label))
    (define x (randn 2 5 3))
    (define results (call-with-values (lambda () (net x)) list))
    (check-equal? (tensor-shape (car results)) (hash-ref expected 'out_shape)
                  (format "~a: output shape" label))
    (check-close (tensor->list (car results)) (hash-ref expected 'out)
                 (format "~a: output" label) 1e-5)
    (for ([state (in-list (cdr results))]
          [py (in-list (hash-ref expected 'states))]
          [i (in-naturals)])
      (check-close (tensor->list state) py (format "~a: state ~a" label i) 1e-5))
    (backward! (for/fold ([acc (sum (car results))])
                         ([state (in-list (cdr results))])
                 (+ acc (sum state))))
    (define total (clip-grad-norm! (parameters net) 0.5))
    (check-= (item total) (hash-ref expected 'total_norm) 1e-3
             (format "~a: total norm" label))
    (check-close (flat (map grad (parameters net))) (hash-ref expected 'grads)
                 (format "~a: clipped gradients" label) 1e-5))

  (define makers (hash "LSTM" LSTM "GRU" GRU "RNN" RNN))

  (define (check-shape-parity expected)
    (define make (hash-ref makers (hash-ref expected 'layer)))
    (define net
      (make 3 4
            #:num-layers (hash-ref expected 'num_layers)
            #:bidirectional? (hash-ref expected 'bidirectional)
            #:batch-first? (hash-ref expected 'batch_first)))
    (define shapes (cons (hash-ref expected 'input) (hash-ref expected 'states)))
    (define args (for/list ([shape (in-list shapes)]) (apply zeros shape)))
    (define (forward) (call-with-values (lambda () (apply net args)) void))
    (define label (format "~a on ~a" (hash-ref expected 'layer) shapes))
    (define message (hash-ref expected 'message))
    (cond
      [(eq? message 'null) (check-not-exn forward label)]
      [(hash-ref expected 'rank)
       (check-exn rank-violation? forward label)]
      [else
       (check-exn (violation? (hash-ref expected 'layer) message)
                  forward
                  label)]))

  (cond
    [(not (python-torch-available?))
     (displayln "[recurrent-layer-test] parity skipped: python3 `torch` not available")]
    [else
     (define j (python-check "recurrent_layers.py"))
     (check-layer-parity (hash-ref j 'lstm)
                         (lambda () (LSTM 3 4 #:num-layers 2 #:bidirectional? #t
                                          #:batch-first? #t))
                         "LSTM")
     (check-layer-parity (hash-ref j 'gru)
                         (lambda () (GRU 3 4 #:num-layers 2 #:bidirectional? #t
                                         #:batch-first? #t))
                         "GRU")
     (check-layer-parity (hash-ref j 'gru_plain)
                         (lambda () (GRU 3 4 #:bias? #f #:batch-first? #t))
                         "GRU without bias")
     (check-layer-parity (hash-ref j 'rnn)
                         (lambda () (RNN 3 4 #:num-layers 2 #:bidirectional? #t
                                         #:batch-first? #t))
                         "RNN")
     (check-layer-parity (hash-ref j 'rnn_relu)
                         (lambda () (RNN 3 4 #:num-layers 2 #:nonlinearity 'relu
                                         #:batch-first? #t))
                         "RNN with relu")
     (check-layer-parity (hash-ref j 'rnn_plain)
                         (lambda () (RNN 3 4 #:bias? #f #:batch-first? #t))
                         "RNN without bias")
     (for-each check-shape-parity
               (hash-ref (python-check "recurrent_shapes.py") 'cases))])

  (define (packed? weights)
    (apply = (map cdr (storage-signature weights))))

  (when (cuda-available?)
    (test-case "cudnn-rnn-flatten-weight packs the weights into one buffer"
      (manual-seed! 0)
      (define gru (to (GRU 3 4 #:num-layers 2 #:bidirectional? #t) 'cuda))
      (define weights (parameters gru))
      (define before (flat (map (lambda (w) (to-device w 'cpu)) weights)))
      (define buffer
        (with-no-grad
          (cudnn-rnn-flatten-weight weights 4 3 3 4 0 2 #f #t)))
      (check-equal? (device-type (device buffer)) 'cuda)
      (check-true (>= (tensor-numel buffer)
                      (for/sum ([w (in-list weights)]) (tensor-numel w))))
      (check-equal? (flat (map (lambda (w) (to-device w 'cpu)) weights)) before)
      (check-exn #rx"cudnn-rnn-flatten-weight"
                 (lambda ()
                   (with-no-grad
                     (cudnn-rnn-flatten-weight (list (car weights))
                                               4 3 3 4 0 2 #f #t)))))

    (test-case "a layer moved to CUDA flattens its weights and still agrees"
      (manual-seed! 0)
      (define lstm (LSTM 3 4 #:num-layers 2))
      (define x (randn 5 2 3))
      (define-values (cpu-out _h _c) (lstm x))
      (define before (flat (parameters lstm)))
      (to lstm 'cuda)
      (define-values (gpu-out _gh _gc) (lstm (to-device x 'cuda)))
      ;; the outputs agree whether or not cudnn took the flat weights, so
      ;; without this a swallowed refusal would leave every check below green
      (check-false (flatten-refused? (car (parameters lstm)))
                   "cudnn refused to flatten and the refusal was swallowed")
      (check-close (tensor->list (to-device gpu-out 'cpu)) (tensor->list cpu-out)
                   "cudnn output" 1e-4)
      (check-close (flat (for/list ([p (in-list (parameters lstm))])
                           (to-device p 'cpu)))
                   before "weights survive flattening" 0.0)
      (backward! (sum gpu-out))
      (for ([p (in-list (parameters lstm))])
        (check-equal? (tensor-shape (grad p)) (tensor-shape p)))
      (check-true (packed? (parameters lstm)))
      (to lstm 'cpu)
      (to lstm 'cuda)
      (check-false (packed? (parameters lstm)))
      (define-values (round-trip _rh _rc) (lstm (to-device x 'cuda)))
      (check-true (packed? (parameters lstm))
                  "the forward after a round trip did not re-pack")
      (check-close (tensor->list (to-device round-trip 'cpu))
                   (tensor->list cpu-out) "after a CPU round trip" 1e-4)
      (define opt (adam (parameters lstm)))
      (step! opt)
      (define-values (after-step _ah _ac) (lstm (to-device x 'cuda)))
      (check-equal? (tensor-shape after-step) '(5 2 4)))))
