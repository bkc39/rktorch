#lang racket/base

(require (only-in racket/contract/base flat-contract-predicate)
         (only-in racket/file file->list)
         (only-in racket/format ~a)
         (only-in racket/list append-map filter-map filter-not)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in threading ~> ~>>)
         (only-in torch
                  * arange cos dtype flatten item length manual-seed! narrow randn requires-grad?
                  shape sum tensor tensor->list to-dtype with-default-device zeros)
         (only-in torch/data/loader dataloader tensor-dataset)
         (only-in torch/foreign/ops any-float-dtype/c)
         (only-in torch/nn layer-training? layer? named-children named-parameters state-dict)
         (only-in torch/private/exports export-names)
         (only-in torch/private/util with-temporary-directory)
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
         (only-in torch/train callback? read-checkpoint trainer-hparams trainer?)
         (only-in torch/vision/diffusion)
         (only-in torch/vision/resnet)
         (only-in torch/vision/vgg)
         (only-in torch/vision/vit)
         (only-in "pre-117-models.rkt" Observed fit-and-save! observed-rows))

(provide build
         constructor-signature
         exported-procedures
         record-case
         record-path
         recorded-cases
         recorded-signatures
         signature-constructor
         with-descendants)

(define-runtime-path record-path "../layer-keys.rktd")

(define-namespace-anchor here)

(define (module-namespace module)
  (define ns (namespace-anchor->empty-namespace here))
  (parameterize ([current-namespace ns])
    (for-each namespace-require
              (list 'racket/base 'torch 'torch/nn 'torch/data/loader module)))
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
                (accepted ,@accepted)
                (object-name ,(object-name constructor))))

(define signature-constructor
  (match-lambda [(list* 'constructor module name _) (list module name)]))

(define float-dtype? (flat-contract-predicate any-float-dtype/c))

(define (state-entry entry)
  (match-define (cons name t) entry)
  (define flat (flatten t))
  (define doubles (to-dtype flat 'float64))
  (define row (if (float-dtype? (dtype t)) doubles flat))
  (define n (length row))
  (define end-count (min 4 n))
  (define order-weights (cos (arange n #:dtype 'float64)))
  (define (values-from start)
    (~> row (narrow 0 start end-count) tensor->list))
  (list name
        (shape t)
        (dtype t)
        (values-from 0)
        (item (sum row))
        (values-from (- n end-count))
        (~> doubles (* order-weights) sum item)))

(define (with-descendants layer [name ""])
  (define (below child-name)
    (if (equal? name "") child-name (string-append name "." child-name)))
  (cons (cons name layer)
        (append-map (match-lambda
                      [(cons child-name child) (with-descendants child (below child-name))])
                    (named-children layer))))

(define (named-values table)
  (hash-map table
            (lambda (name v) (list name (if (hash? v) (hash->list v #t) v)))
            #t))

(define (names-failing ok? entries)
  (filter-map (match-lambda [(cons name v) (and (not (ok? v)) name)]) entries))

(define (layer-fields layer)
  (match-define (and layers (cons _ descendants)) (with-descendants layer))
  (define parameters (named-parameters layer))
  `((hparams ,@(if (trainer? layer) (named-values (trainer-hparams layer)) '()))
    (descendants ,@(map car descendants))
    (parameters ,@(map car parameters))
    (state ,@(map state-entry (state-dict layer)))
    (frozen ,@(names-failing requires-grad? parameters))
    (evaluating ,@(names-failing layer-training? layers))))

(define (key-names table)
  (~> table hash-keys (map ~a _) (sort string<?)))

(define (saved-callbacks tree)
  (define states (hash-ref tree "callbacks"))
  (for/list ([key (in-list (key-names states))])
    (cons key (key-names (hash-ref states key)))))

(define (saved-metrics tree)
  (~> tree (hash-ref "callback_metrics") key-names))

(define (image-rows channels size)
  (dataloader (tensor-dataset (zeros 4 channels size size) (tensor '(0 1 0 1))) #:batch-size 2))

(define (train-and-validation-rows module)
  (match module
    ['torch/scribblings/examples/10-dcgan
     (values (~> (zeros 4 1 28 28) tensor-dataset (dataloader #:batch-size 2)) #f)]
    [(or 'torch/scribblings/examples/08-diffusion 'torch/scribblings/examples/18-vit)
     (values (image-rows 3 32) (image-rows 3 32))]
    ['torch/scribblings/examples/19-dino (values (image-rows 3 32) #f)]
    [_ (values (image-rows 1 28) (image-rows 1 28))]))

(define (checkpoint-of-fit trainer train val callbacks)
  (fit-and-save! trainer train "trained.ckpt" #:val val #:callbacks callbacks)
  (read-checkpoint "trained.ckpt"))

(define (saved-fields module v)
  (cond
    [(trainer? v)
     (define-values (train val) (train-and-validation-rows module))
     (define tree (checkpoint-of-fit v train val '()))
     `((init-formals ,@(hash-ref tree "init_formals"))
       (init-dropped ,@(hash-ref tree "init_dropped"))
       (hyper-parameters ,@(~> tree (hash-ref "hyper_parameters") named-values))
       (callbacks ,@(saved-callbacks tree))
       (metrics ,@(saved-metrics tree)))]
    [(callback? v)
     (define tree (checkpoint-of-fit (Observed) (observed-rows) (observed-rows) (list v)))
     `((callbacks ,@(saved-callbacks tree))
       (metrics ,@(saved-metrics tree)))]
    [else '()]))

(define (record-case module call)
  (with-temporary-directory (dir #:template "layer-keys-~a")
    (parameterize ([current-directory dir])
      (with-default-device 'cpu
        (define v (build module call))
        `((next-draw ,@(tensor->list (randn 2)))
          ,@(if (layer? v) (layer-fields v) '())
          ,@(saved-fields module v))))))

(define signature?
  (match-lambda
    [(cons 'constructor _) #t]
    [_ #f]))

(define (recorded-signatures)
  (filter signature? (file->list record-path)))

(define (recorded-cases)
  (~>> (file->list record-path)
       (filter-not signature?)
       (map (match-lambda [(list* module call fields) (cons (list module call) fields)]))))
