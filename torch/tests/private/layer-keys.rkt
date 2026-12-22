#lang racket/base

(require (only-in racket/file file->list)
         (only-in racket/match match-define match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in threading ~>)
         (only-in "../../main.rkt"
                  dtype flatten length manual-seed! narrow shape sum tensor->list to-dtype
                  item with-default-device)
         (only-in "../../nn.rkt" named-children named-parameters state-dict)
         (only-in torch/scribblings/examples/04-mlp)
         (only-in torch/scribblings/examples/05-mnist)
         (only-in torch/scribblings/examples/06-gpt)
         (only-in torch/scribblings/examples/07-asr)
         (only-in torch/scribblings/examples/10-dcgan)
         (only-in torch/scribblings/examples/11-vae)
         (only-in torch/scribblings/examples/12-char-rnn)
         (only-in torch/scribblings/examples/13-translation)
         (only-in torch/scribblings/examples/18-vit)
         (only-in torch/scribblings/examples/19-dino)
         (only-in torch/scribblings/examples/20-fashion-mnist)
         (only-in torch/vision/diffusion)
         (only-in torch/vision/resnet)
         (only-in torch/vision/vgg)
         (only-in torch/vision/vit))

(provide build
         exported-procedures
         keys-path
         layer-keys
         (struct-out keys)
         recorded-keys)

(define-runtime-path keys-path "../layer-keys.rktd")

(define-namespace-anchor here)

(struct keys (module call children parameters state) #:transparent)

(define (evaluate module datum)
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)])
    (for-each namespace-require (list 'racket/base 'torch 'torch/nn module))
    (eval datum)))

(define (build module call)
  (with-default-device 'cpu
    (manual-seed! 0)
    (evaluate module call)))

(define (export-names module)
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)])
    (dynamic-require module (void))
    (define-values (variables syntaxes) (module->exports module))
    (for*/list ([phase (in-list (append variables syntaxes))]
                #:when (eqv? (car phase) 0)
                [export (in-list (cdr phase))])
      (car export))))

(define (exported-procedures module)
  (for*/hasheq ([name (in-list (export-names module))]
                [v (in-value (with-handlers ([exn:fail:syntax? (lambda (_) #f)])
                               (evaluate module name)))]
                #:when (procedure? v))
    (values name v)))

(define (float? t)
  (memq (dtype t) '(float16 bfloat16 float32 float64)))

(define (seeded-values t)
  (define row (~> t flatten (to-dtype 'float64)))
  (list (tensor->list (narrow row 0 0 (min 4 (length row))))
        (item (sum row))))

(define (state-entry entry)
  (match-define (cons name t) entry)
  (list* name (shape t) (dtype t) (if (float? t) (seeded-values t) '())))

(define (layer-keys module call)
  (define layer (build module call))
  (keys module
        call
        (map car (named-children layer))
        (map car (named-parameters layer))
        (map state-entry (state-dict layer))))

(define datum->keys
  (match-lambda
    [`(,module ,call (children ,children ...) (parameters ,parameters ...) (state ,state ...))
     (keys module call children parameters state)]))

(define (recorded-keys)
  (map datum->keys (file->list keys-path)))
