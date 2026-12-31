#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           "../nn.rkt"
           (only-in (submod "../nn/recurrent.rkt" private) flatten-refused? storage-signature)
           (only-in "private/blame.rkt" blames-caller? check-refusals)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" check-near contents)
           (only-in "private/within.rkt" bounded-test))

  (define (outputs layer . arguments)
    (call-with-values (lambda () (apply layer arguments)) list))

  (define (expected-shapes layers directions bias? features hidden)
    (for*/list ([layer (in-range layers)]
                [suffix (in-list (if (= 2 directions) '("" "_reverse") '("")))]
                [entry (in-list `(("weight_ih" ,hidden
                                               ,(if (zero? layer) features (* directions hidden)))
                                  ("weight_hh" ,hidden ,hidden)
                                  ,@(if bias? `(("bias_ih" ,hidden) ("bias_hh" ,hidden)) '())))])
      (match-define (cons stem dims) entry)
      (cons (format "~a_l~a~a" stem layer suffix) dims)))

  (test-case "law 36: RNN's parameters, their names and the shapes of its answers"
    (define-values (steps batch features hidden) (values 5 2 3 4))
    (for* ([layers (in-list '(1 2))]
           [bidirectional? (in-list '(#f #t))]
           [bias? (in-list '(#t #f))]
           [batch-first? (in-list '(#f #t))])
      (define directions (if bidirectional? 2 1))
      (define rnn (RNN features hidden #:num-layers layers #:bidirectional? bidirectional?
                       #:bias? bias? #:batch-first? batch-first?))
      (define named
        (for/list ([entry (in-list (named-parameters rnn))])
          (match-define (cons name parameter) entry)
          (cons name (shape parameter))))
      (check-equal? named (expected-shapes layers directions bias? features hidden))
      (check-equal? (map car (state-dict rnn)) (map car named))
      (check-equal? (for/sum ([p (in-list (parameters rnn))]) (numel p))
                    (for*/sum ([layer (in-range layers)] [_ (in-range directions)])
                      (define in (if (zero? layer) features (* directions hidden)))
                      (* hidden (+ in hidden (if bias? 2 0)))))
      (define leading (if batch-first? (list batch steps) (list steps batch)))
      (check-equal? (map shape (outputs rnn (apply randn (append leading (list features)))))
                    (list (append leading (list (* directions hidden)))
                          (list (* layers directions) batch hidden)))))

  (define (weighted nonlinearity)
    (define rnn (RNN 1 1 #:bias? #f #:nonlinearity nonlinearity))
    (with-no-grad
      (for ([p (in-list (parameters rnn))] [value (in-list '(1.0 0.5))])
        (fill! p value)))
    rnn)

  (define (sequence . values)
    (reshape (tensor values) -1 1 1))

  (test-case "law 37: RNN computes h = f(W x + U h)"
    (define first-state (tanh 1.0))
    (define last-state (tanh (+ 2.0 (/ first-state 2))))
    (define-values (output state) ((weighted 'tanh) (sequence 1.0 2.0)))
    (check-near output `(float32 (2 1 1) (,first-state ,last-state)))
    (check-near state `(float32 (1 1 1) (,last-state)))
    (define-values (positive _state) ((weighted 'relu) (sequence 1.0 -2.0 2.0)))
    (check-near positive '(float32 (3 1 1) (1.0 0.0 2.0))))

  (test-case "law 38: under seed 0 RNN has PyTorch's weights and answers"
    (define x (tensor '(((1.0 2.0)) ((3.0 -1.0)))))
    (define (seeded nonlinearity)
      (manual-seed! 0)
      (RNN 2 3 #:nonlinearity nonlinearity))
    (define (last-state rnn)
      (define-values (_output state) (rnn x))
      state)
    (define rnn (seeded 'tanh))
    (check-near (~> (parameters rnn) car (ref 0))
                '(float32 (2) (-0.004322517663240433 0.3097158372402191))
                1e-5)
    (check-near (last-state rnn) '(float32 (1 1 3) (-0.809106 -0.71583915 -0.1966947)) 1e-5)
    (check-near (last-state (seeded 'relu)) '(float32 (1 1 3) (0.0 0.0 0.0)))
    (check-equal? (map contents (parameters (seeded 'relu))) (map contents (parameters rnn))))

  (test-case "law 39: a carried state continues a sequence"
    (define rnn (RNN 3 4 #:num-layers 2))
    (define x (randn 6 2 3))
    (define-values (whole _state) (rnn x))
    (define-values (_first middle) (rnn (narrow x 0 0 3)))
    (define-values (second _end) (rnn (narrow x 0 3 3) middle))
    (check-near second (contents (narrow whole 0 3 3))))

  (define makers (list RNN LSTM GRU))

  (define ((dtype-violation? who given wanted) e)
    (and ((blames-caller? "caller") e)
         (regexp-match? (format "^~a: contract violation.*input dtype \\(~a\\) does not match ~a"
                                who given (format "weight dtype \\(~a\\)" wanted))
                        (exn-message e))))

  (test-case "law 41: an input of another dtype than the weights' is refused, blaming the caller"
    (for ([make (in-list makers)])
      (define who (object-name make))
      (define layer (make 3 4))
      (define (check-refused given wanted)
        (check-exn (dtype-violation? who given wanted)
                   (lambda () (layer (ones 5 2 3 #:dtype given)))))
      (check-refused 'float64 'float32)
      (check-refused 'int64 'float32)
      (check-refused 'bfloat16 'float32)
      (to layer 'float64)
      (check-refused 'float32 'float64)
      (check-equal? (~> (ones 5 2 3 #:dtype 'float64) (outputs layer _) car dtype) 'float64)))

  (test-case "law 41: autocast takes an input of another dtype"
    (for ([make (in-list makers)])
      (define layer (make 3 4))
      (define halves (ones 5 2 3 #:dtype 'bfloat16))
      (with-autocast #:device 'cpu
        (check-equal? (~> (outputs layer halves) car shape) '(5 2 4)))))

  (test-case "law 42: rnn? is true of an RNN alone"
    (check-equal? (for/list ([make (in-list makers)]) (rnn? (make 3 4))) '(#t #f #f))
    (check-false (rnn? 3)))

  (test-case "law 43: a constructor refuses what it cannot use, blaming the caller"
    (check-refusals "recurrent-rnn-test"
                    `((RNN ,(lambda () (RNN 0 3))
                           ,(lambda () (RNN 2 3 #:num-layers 0))
                           ,(lambda () (RNN 2 3 #:nonlinearity 'gelu))
                           ,(lambda () (RNN 2 3 #:dropout 1.5))))))

  (test-case "law 44: gradients agree with finite differences"
    (for ([nonlinearity (in-list '(tanh relu))])
      (manual-seed! 1)
      (define rnn (RNN 2 3 #:nonlinearity nonlinearity #:num-layers 2 #:bidirectional? #t))
      (to rnn 'float64)
      (define (joined x state)
        (cat (map (lambda (t) (reshape t -1)) (outputs rnn x state)) 0))
      (check-true (gradcheck joined (list (randn 3 2 2) (randn 4 2 3)))
                  (symbol->string nonlinearity))))

  (when (cuda-available?)
    (test-case "law 38: on CUDA each nonlinearity packs its weights and answers as on the CPU"
      (for ([nonlinearity (in-list '(tanh relu))])
        (manual-seed! 0)
        (define rnn (RNN 3 4 #:nonlinearity nonlinearity #:num-layers 2 #:bidirectional? #t))
        (define x (randn 5 2 3))
        (define expected (outputs rnn x))
        (to rnn 'cuda)
        (define answers (outputs rnn (to-device x 'cuda)))
        (define weights (parameters rnn))
        (check-false (flatten-refused? (car weights)))
        (check-true (apply = (map cdr (storage-signature weights))))
        (for ([got (in-list answers)] [want (in-list expected)])
          (check-within (contents (to-device got 'cpu)) (contents want) 1e-4))
        (~> (car answers) sum backward!)
        (check-equal? (map (lambda (p) (shape (grad p))) weights) (map shape weights)))))

  (bounded-test "law 46: calls and refused calls leave nothing"
    (define rnn (RNN 3 4))
    (define x (ones 5 2 3))
    (define wide (ones 5 2 5))
    (check-nothing-stays 1000 65536 (lambda () (outputs rnn x)))
    (check-nothing-stays 100 65536
                         (lambda () (check-exn exn:fail:contract? (lambda () (rnn wide)))))))
