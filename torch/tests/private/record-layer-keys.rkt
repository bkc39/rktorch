#lang racket/base

(require (only-in racket/format ~s)
         (only-in racket/function curry)
         (only-in racket/list append-map filter-map remove-duplicates split-at)
         (only-in racket/match match-define match-lambda)
         (only-in racket/string string-append* string-join)
         (only-in threading ~>>)
         (only-in "../../main.rkt" set-num-threads!)
         (only-in "frozen-files.rkt" write-frozen!)
         (only-in "layer-keys.rkt" constructor-signature record-case record-path signature?))

(provide cases constructors)

(define calls-by-module
  '((torch/nn
     (Linear 3 2)
     (Linear 3 2 #:bias? #f)
     (Conv1d 2 3 3)
     (Conv1d 2 3 3 #:stride 2 #:padding 1 #:dilation 2)
     (Conv2d 2 3 3)
     (Conv2d 2 3 3 #:bias? #f)
     (Conv2d 2 3 '(3 1) #:stride 2 #:padding 1)
     (ConvTranspose2d 2 3 3)
     (ConvTranspose2d 2 3 3 #:bias? #f)
     (ConvTranspose2d 2 4 3 #:groups 2)
     (MaxPool2d 2)
     (Flatten)
     (Dropout)
     (Embedding 5 3)
     (LayerNorm 4)
     (LayerNorm 4 #:bias? #f)
     (LayerNorm '(2 3))
     (GroupNorm 2 4)
     (BatchNorm1d 3)
     (BatchNorm2d 3)
     (Sequential)
     (Sequential (Linear 2 3) relu (Linear 3 1))
     (Sequential (list (Linear 2 3) (Linear 3 1)))
     (LayerList '())
     (LayerList (list (Linear 2 3) (Linear 3 1)))
     (LayerHash (list (cons "b" (Linear 2 3)) (cons "a" (Linear 3 1))))
     (procedure->Layer abs)
     (procedure->Layer abs #:parameters (list (cons "scale" (Parameter (ones 2))))
                       #:buffers (list (cons "offset" (Buffer (zeros 2))))
                       #:children (list (cons "net" (Linear 2 2))))
     (procedure->Layer (Linear 2 2))
     (LSTM 3 2)
     (LSTM 3 2 #:bias? #f)
     (LSTM 3 2 #:num-layers 2 #:bidirectional? #t)
     (GRU 3 2)
     (GRU 3 2 #:bias? #f)
     (GRU 3 2 #:num-layers 2 #:bidirectional? #t)
     (MultiheadAttention 4 #:heads 2)
     (MultiheadAttention 4 #:heads 2 #:bias? #f)
     (MultiheadAttention 4 #:heads 2 #:key-dim 3 #:value-dim 5)
     (TransformerEncoderLayer 4 #:heads 2)
     (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8 #:bias? #f)
     (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8 #:norm-first? #t)
     (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8
                              #:activation (Sequential (Linear 8 8)))
     (TransformerDecoderLayer 4 #:heads 2)
     (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8 #:bias? #f)
     (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8 #:norm-first? #t)
     (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8
                              #:activation (Sequential (Linear 8 8)))
     (TransformerEncoder 4 #:heads 2 #:layers 2)
     (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t)
     (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t #:bias? #f)
     (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8
                         #:activation (Sequential (Linear 8 8)))
     (TransformerEncoder (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8) #:layers 2
                         #:norm (LayerNorm 4))
     (TransformerEncoder (lambda () (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8))
                         #:layers 2)
     (TransformerDecoder 4 #:heads 2 #:layers 2)
     (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t)
     (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t #:bias? #f)
     (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8
                         #:activation (Sequential (Linear 8 8)))
     (TransformerDecoder (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8) #:layers 2
                         #:norm (LayerNorm 4))
     (TransformerDecoder (lambda () (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8))
                         #:layers 2))
    (torch/vision/resnet
     (BasicBlock 4 4)
     (BasicBlock 4 8)
     (BasicBlock 4 4 #:stride 2)
     (Bottleneck 4 4)
     (Bottleneck 16 4)
     (Bottleneck 16 4 #:stride 2)
     (ResNet)
     (ResNet #:base 4 #:classes 3 #:blocks '(1 2 1 1))
     (ImageNetResNet '(1 1 1 1))
     (ImageNetResNet '(1 1 1 1) #:block 'bottleneck #:classes 3)
     (resnet18)
     (resnet34 #:classes 3)
     (resnet50))
    (torch/vision/vgg
     (VGG16Features)
     (vgg16-features))
    (torch/vision/vit
     (PatchEmbed 3 8 4)
     (VisionTransformer)
     (VisionTransformer #:image-size 8 #:patch 4 #:width 8 #:depth 2 #:heads 2)
     (VisionTransformer #:image-size 8 #:patch 4 #:width 8 #:depth 2 #:heads 2 #:classes 3))
    (torch/vision/diffusion
     (TimeEmbedding 8)
     (ResBlock 32 32 8)
     (ResBlock 32 64 8)
     (AttentionBlock 32)
     (Downsample 32)
     (Upsample 32)
     (UNet)
     (UNet #:base 32 #:mults '(1 2) #:blocks 1)
     (UNet #:base 32 #:mults '(1 2) #:blocks 1 #:classes 3)
     (UNet #:base 32 #:mults '(1 2) #:blocks 1 #:attention '()))
    (torch/train
     (hparam-scheduler 'scale (lambda (t) 1.0))
     (hparam-scheduler 'scale
                       (procedure->Layer (lambda (t) 1.0)
                                         #:children (list (cons "net" (Linear 1 1))))
                       #:interval 'epoch)
     (param-group-scheduler 'lr (lambda (t) 0.1))
     (param-group-scheduler 'lr
                            (procedure->Layer (lambda (t) 0.1)
                                              #:children (list (cons "net" (Linear 1 1))))
                            #:groups '(0) #:interval 'epoch)
     (gradient-accumulation-scheduler (hash 0 2))
     (lambda-callback)
     (lambda-callback #:state-dict (lambda (r) (hash "batches" 0)))
     (lambda-callback #:state-key "mine" #:state-dict (lambda (r) (hash "batches" 0)))
     (model-checkpoint #:dirpath "checkpoints")
     (model-checkpoint #:dirpath "checkpoints" #:monitor 'loss)
     (model-checkpoint #:dirpath "checkpoints" #:monitor 'loss #:mode 'max #:save-last #t
                       #:every-n-train-steps 1)
     (on-exception-checkpoint #:dirpath "checkpoints")
     (ssl-online-evaluator 3 #:classes 2)
     (ssl-online-evaluator 3 #:classes 2 #:name 'probed
                           #:val-features (lambda (features x y) (values features y)))
     (ssl-online-evaluator 3 #:classes 2
                           #:features
                           (procedure->Layer (lambda (features x y) (values features y))
                                             #:children (list (cons "net" (Linear 1 1))))
                           #:val-features
                           (procedure->Layer (lambda (features x y) (values features y))
                                             #:children (list (cons "net" (Linear 1 1)))))
     (probe-evaluator (tensor-dataset (ones 6 3) (tensor '(0 1 0 1 0 1)))
                      #:pool #f #:select-per-class 1 #:k 1 #:max-iter 1)
     (probe-evaluator (tensor-dataset (ones 6 3) (tensor '(0 1 0 1 0 1)))
                      #:pool #f #:select-per-class 1 #:k 1 #:max-iter 1
                      #:floors '(pixels) #:name 'other
                      #:forward (procedure->Layer (lambda (trainer x) x)
                                                  #:children (list (cons "net" (Linear 1 1))))))
    (torch/scribblings/examples/04-mlp
     (let-values ([(_losses net _device) (run-example 'cpu)]) net))
    (torch/scribblings/examples/05-mnist
     (convnet)
     (MnistClassifier))
    (torch/scribblings/examples/06-gpt
     (gpt 5 4)
     (gpt 5 4 #:n-embd 8 #:n-head 2 #:n-layer 1))
    (torch/scribblings/examples/07-asr
     (asr 4 5)
     (asr 4 5 #:n-embd 8 #:n-head 2 #:dropout 0.1))
    (torch/scribblings/examples/10-dcgan
     (generator)
     (generator #:latent 4)
     (discriminator))
    (torch/scribblings/examples/11-vae
     (vae)
     (vae #:latent 2 #:hidden 4))
    (torch/scribblings/examples/12-char-rnn
     (char-rnn 5)
     (char-rnn 5 #:n-embd 4 #:hidden 3 #:num-layers 2 #:dropout 0.1))
    (torch/scribblings/examples/13-translation
     (encoder 5 4 0.1)
     (attention 4)
     (decoder 5 4 0.1)
     (seq2seq 5 6)
     (seq2seq 5 6 #:hidden 4 #:dropout 0.0))
    (torch/scribblings/examples/16-style-transfer
     (frozen-vgg 'cpu #:pretrained? #f))
    (torch/scribblings/examples/18-vit
     (cifar-vit)
     (small-vit)
     (CifarViT (small-vit) #:total-steps 2)
     (CifarViT (small-vit) #:total-steps 2 #:augment (Sequential (Linear 32 32))))
    (torch/scribblings/examples/19-dino
     (dino-net small-config)
     (Dino small-config #:epochs 2 #:epoch-steps 2)
     (Dino small-config #:epochs 2 #:epoch-steps 2
           #:views (procedure->Layer dino-views #:children (list (cons "net" (Linear 2 2))))))
    (torch/scribblings/examples/20-fashion-mnist
     (fashion-net)
     (FashionClassifier))))

(define cases
  (append-map (match-lambda [(cons module calls) (map (curry list module) calls)])
              calls-by-module))

(define case-constructor
  (match-lambda
    [`(,_ (let-values . ,_)) #f]
    [`(,module (,name . ,_)) (list module name)]))

(define constructors
  (~>> cases (filter-map case-constructor) remove-duplicates))

(define (format-each template vs)
  (string-append* (map (curry format template) vs)))

(define (print-field field)
  (match-define (cons label items) field)
  (define template (if (memq label '(arity next-draw object-name)) " ~s" "\n  ~s"))
  (printf "\n (~s~a)" label (format-each template items)))

(define (print-record record)
  (define-values (header fields) (split-at record (if (signature? record) 3 2)))
  (printf "(~a" (string-join (map ~s header)))
  (for-each print-field fields)
  (displayln ")"))

(define (write-records!)
  (set-num-threads! 1)
  (define records
    (append (map (curry apply constructor-signature) constructors)
            (map (curry apply record-case) cases)))
  (with-output-to-file record-path #:exists 'truncate/replace
    (lambda () (for-each print-record records))))

(module+ main
  (write-frozen! "record-layer-keys" (list record-path) write-records!))
