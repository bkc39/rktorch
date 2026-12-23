#lang racket/base

(require (only-in racket/file file->value)
         (only-in racket/flonum flsingle)
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in racket/string string-prefix?)
         (only-in "../../main.rkt" +)
         (only-in "../../nn.rkt"
                  Linear Sequential adam adamw mse-loss param-group parameters rmsprop sgd step!
                  step-lr)
         "../../train.rkt"
         (only-in "plain-sgd.rkt" plain-sgd)
         (only-in "trainer-kit.rkt" apply-keywords step-each!))

(provide fit-keywords
         fixture
         Handmade
         monitor-row
         norms
         rated-trainer
         single)

(define-runtime-path fixture-path "../lightning-monitors.rktd")

(define fixture (file->value fixture-path))

(define (single x) (flsingle (exact->inexact x)))

(define (keyword-values options #:except [except '()])
  (for/list ([(name v) (in-hash options)] #:unless (memq name except))
    (cons (string->keyword (symbol->string name)) v)))

(define (fit-keywords case)
  (keyword-values (hash-ref case 'fit) #:except '(batches)))

(define (monitor-row metrics prefix)
  (for/hasheq ([(k v) (in-hash metrics)] #:when (string-prefix? (symbol->string k) prefix))
    (values k v)))

(define (norms metrics)
  (for*/hasheq ([prefix (in-list '("param-norm/" "grad-norm/" "update-ratio/"))]
                [(k v) (in-hash (monitor-row metrics prefix))])
    (values k v)))

(define-trainer Handmade (net)
  (define-init () (set! net (Linear 2 1)))
  (define-optimizers (plain-sgd (parameters net) 0.1))
  (define-training-step (x y) (mse-loss (net x) y)))

(define constructors (hasheq 'Adam adam 'AdamW adamw 'RMSprop rmsprop 'SGD sgd))

(define (optimizer-from spec layers)
  (match-define (list name groups) spec)
  ((hash-ref constructors name)
   (for/list ([settings (in-list groups)] [layer (in-list layers)])
     (apply-keywords param-group (keyword-values settings) (parameters layer)))
   #:lr 0.0))

(define (optimizers-from specs layers)
  (match specs
    ['() '()]
    [(cons (and spec (list _ groups)) more)
     (cons (optimizer-from spec layers)
           (optimizers-from more (list-tail layers (length groups))))]))

(define (scheduler-from spec optimizers)
  (scheduler-config (step-lr (list-ref optimizers (hash-ref spec 'optimizer))
                             #:step-size (hash-ref spec 'step-size)
                             #:gamma (hash-ref spec 'gamma))
                    #:interval (hash-ref spec 'interval)))

(define (configured case layers)
  (define optimizers (optimizers-from (hash-ref case 'optimizers) layers))
  (apply values
         (append optimizers
                 (for/list ([spec (in-list (hash-ref case 'schedulers))])
                   (scheduler-from spec optimizers)))))

(define (total-loss layers x y)
  (for/fold ([total 0.0]) ([layer (in-list layers)])
    (+ total (mse-loss (layer x) y))))

(define-trainer Rated (net layers case)
  (define-init (ls c)
    (set! net (apply Sequential ls))
    (set! layers ls)
    (set! case c))
  (define-optimizers (configured case layers))
  (define-training-step (x y) (total-loss layers x y)))

(define-trainer RatedByHand (net layers case) #:automatic-optimization? #f
  (define-init (ls c)
    (set! net (apply Sequential ls))
    (set! layers ls)
    (set! case c))
  (define-optimizers (configured case layers))
  (define-training-step (x y)
    (step-each! run (run-optimizers run) (lambda () (total-loss layers x y)))
    (for ([c (in-list (run-schedulers run))])
      (step! (scheduler-config-scheduler c)))
    #f))

(define (rated-trainer case)
  (define specs (hash-ref case 'optimizers))
  (define layers
    (append* (for/list ([spec (in-list specs)])
               (match-define (list _ groups) spec)
               (build-list (length groups) (lambda (_) (Linear 2 1))))))
  ((if (= 1 (length specs)) Rated RatedByHand) layers case))
