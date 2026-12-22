#lang racket/base

(require (only-in racket/contract/base flat-contract-predicate)
         (only-in racket/file file->list)
         (only-in racket/function curry)
         (only-in racket/list append*)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in threading ~>)
         (only-in "../../foreign/ops.rkt" any-float-dtype/c)
         (only-in "../../main.rkt"
                  dtype flatten item length manual-seed! narrow randn shape sum tensor->list
                  to-dtype with-default-device)
         (only-in "../../nn.rkt" named-children named-parameters state-dict)
         (only-in "../../private/exports.rkt" export-names)
         (only-in "../../train.rkt" trainer-hparams trainer?)
         (only-in torch/scribblings/examples/04-mlp)
         (only-in torch/scribblings/examples/05-mnist)
         (only-in torch/scribblings/examples/06-gpt)
         (only-in torch/scribblings/examples/07-asr)
         (only-in torch/scribblings/examples/10-dcgan)
         (only-in torch/scribblings/examples/11-vae)
         (only-in torch/scribblings/examples/12-char-rnn)
         (only-in torch/scribblings/examples/13-translation)
         (only-in torch/scribblings/examples/16-style-transfer)
         (only-in torch/scribblings/examples/18-vit)
         (only-in torch/scribblings/examples/19-dino)
         (only-in torch/scribblings/examples/20-fashion-mnist)
         (only-in torch/vision/diffusion)
         (only-in torch/vision/resnet)
         (only-in torch/vision/vgg)
         (only-in torch/vision/vit))

(provide build
         constructor-signature
         exported-procedures
         keys-path
         layer-keys
         (struct-out keys)
         recorded-keys
         recorded-signatures)

(define-runtime-path keys-path "../layer-keys.rktd")

(define-namespace-anchor here)

(struct keys (module call next-draw hparams descendants parameters state) #:transparent)

(define (module-namespace module)
  (define ns (namespace-anchor->empty-namespace here))
  (parameterize ([current-namespace ns])
    (for-each namespace-require (list 'racket/base 'torch 'torch/nn module)))
  ns)

(define (evaluate module datum)
  (eval datum (module-namespace module)))

(define (build module call)
  (with-default-device 'cpu
    (manual-seed! 0)
    (evaluate module call)))

(define (exported-procedures module)
  (define ns (module-namespace module))
  (define names
    (parameterize ([current-namespace ns])
      (export-names module (lambda (phase) (eqv? phase 0)))))
  (for*/hasheq ([name (in-list names)]
                [v (in-value (with-handlers ([exn:fail:syntax? (lambda (_) #f)])
                               (eval name ns)))]
                #:when (procedure? v))
    (values name v)))

(define (arity->datum arity)
  (match arity
    [(? list?) (map arity->datum arity)]
    [(arity-at-least n) `(at-least ,n)]
    [_ arity]))

(define (constructor-signature module name)
  (define constructor (evaluate module name))
  (define-values (required accepted) (procedure-keywords constructor))
  `(constructor ,module ,name
                (arity ,(arity->datum (procedure-arity constructor)))
                (required ,@required)
                (accepted ,@accepted)))

(define float-dtype? (flat-contract-predicate any-float-dtype/c))

(define (state-entry entry)
  (match-define (cons name t) entry)
  (define row
    (if (float-dtype? (dtype t))
        (~> t flatten (to-dtype 'float64))
        (flatten t)))
  (define n (length row))
  (define end-count (min 4 n))
  (list name
        (shape t)
        (dtype t)
        (~> row (narrow 0 0 end-count) tensor->list)
        (item (sum row))
        (~> row (narrow 0 (- n end-count) end-count) tensor->list)))

(define (descendant-names layer)
  (append*
   (for/list ([entry (in-list (named-children layer))])
     (match-define (cons name child) entry)
     (cons name (map (curry string-append name ".") (descendant-names child))))))

(define (hparam-names layer)
  (if (trainer? layer)
      (~> (trainer-hparams layer) hash-keys (sort symbol<?))
      '()))

(define (layer-keys module call)
  (define layer (build module call))
  (define next-draw (with-default-device 'cpu (tensor->list (randn 2))))
  (keys module
        call
        next-draw
        (hparam-names layer)
        (descendant-names layer)
        (map car (named-parameters layer))
        (map state-entry (state-dict layer))))

(define signature?
  (match-lambda
    [(cons 'constructor _) #t]
    [_ #f]))

(define (recorded-signatures)
  (filter signature? (file->list keys-path)))

(define (recorded-keys)
  (for/list ([datum (in-list (file->list keys-path))]
             #:unless (signature? datum))
    (match-define `(,module ,call
                    (next-draw ,next-draw ...)
                    (hparams ,hparams ...)
                    (descendants ,descendants ...)
                    (parameters ,parameters ...)
                    (state ,state ...))
      datum)
    (keys module call next-draw hparams descendants parameters state)))
