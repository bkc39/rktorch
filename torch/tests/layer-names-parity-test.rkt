#lang racket/base

(module+ test
  (require (only-in json json-null)
           (only-in racket/match == match match-define)
           (only-in racket/string string-replace)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "../nn.rkt" named-parameters)
           (only-in "private/layer-keys.rkt" build)
           (only-in "private/python-env.rkt" python-check python-torch-available?))

  (struct network (module call renames))

  (define (from module call . renames)
    (network module call renames))

  (define (chapter name call . renames)
    (apply from (string->symbol (format "torch/scribblings/examples/~a" name)) call renames))

  (define vit-renames
    '((#rx"^(backbone[.]|)patch[.]" "\\1patch_embed.proj.")))

  (define dino-renames
    '((#rx"[.]qkv[.]" ".self_attn.in_proj_")
      (#rx"(blocks[.][0-9]+)[.]proj[.]" "\\1.self_attn.out_proj.")
      (#rx"[.]fc([12])[.]" ".linear\\1.")
      (#rx"^head[.]last[.]parametrizations[.]weight[.]original1$" "head.last_layer.v")))

  (define networks
    (hasheq
     'mlp (chapter '04-mlp '(let-values ([(_losses net _device) (run-example 'cpu)]) net))
     'convnet (chapter '05-mnist '(convnet))
     'gpt (chapter '06-gpt '(gpt 5 16))
     'asr (chapter '07-asr '(asr 80 5) '(#rx"^dils[.]" "dilations."))
     'unet (from 'torch/vision/diffusion '(UNet #:base 32 #:mults '(1 2) #:blocks 1))
     'conditional-unet
     (from 'torch/vision/diffusion '(UNet #:base 32 #:mults '(1 2) #:blocks 1 #:classes 3))
     'resnet (from 'torch/vision/resnet '(ResNet #:base 4))
     'generator (chapter '10-dcgan '(generator))
     'discriminator (chapter '10-dcgan '(discriminator))
     'vae (chapter '11-vae '(vae))
     'char-rnn (chapter '12-char-rnn '(char-rnn 5))
     'seq2seq (chapter '13-translation '(seq2seq 5 6))
     'vit (apply chapter '18-vit '(small-vit) vit-renames)
     'dino (apply chapter '19-dino '(dino-net small-config) (append vit-renames dino-renames))
     'fashion-classifier (chapter '20-fashion-mnist '(FashionClassifier))))

  (struct difference (reason racket-order pytorch-only))

  (define (block-names block)
    (for*/list ([part (in-list '("self-attn.query" "self-attn.key" "self-attn.value"
                                 "self-attn.out" "linear1" "linear2" "norm1" "norm2"))]
                [kind (in-list '("weight" "bias"))])
      (format "backbone.blocks.~a.~a.~a" block part kind)))

  (define expected-differences
    (hasheq
     'dino
     (difference
      (string-append
       "19_dino.py's hand-written Block registers norm1 qkv proj norm2 fc1 fc2;"
       " TransformerEncoderLayer registers nn.TransformerEncoderLayer's order, norms last."
       " Its weight_norm keeps the gain, fixed at 1, as a frozen parameter.")
      (append '("backbone.cls-token" "backbone.pos-embed"
                "backbone.patch-embed.proj.weight" "backbone.patch-embed.proj.bias")
              (block-names 0)
              (block-names 1)
              '("backbone.norm.weight" "backbone.norm.bias"
                "head.mlp.0.weight" "head.mlp.0.bias"
                "head.mlp.2.weight" "head.mlp.2.bias"
                "head.mlp.4.weight" "head.mlp.4.bias"
                "head.last-layer.v"))
      '("head.last.parametrizations.weight.original0"))))

  (define (with-hyphens name)
    (match (regexp-match #rx"^(.*[.])((?:weight|bias)_[ih]h_l[0-9]+(?:_reverse)?)$" name)
      [(list _ prefix recurrent) (string-append (string-replace prefix "_" "-") recurrent)]
      [#f (string-replace name "_" "-")]))

  (define (split-projections names)
    (match names
      ['() '()]
      [(list* (regexp #rx"^(.*)in_proj_weight$" (list _ prefix)) rest)
       (define-values (kinds others)
         (match rest
           [(cons (== (string-append prefix "in_proj_bias")) others)
            (values '("weight" "bias") others)]
           [_ (values '("weight") rest)]))
       (append (for*/list ([part (in-list '("query" "key" "value"))] [kind (in-list kinds)])
                 (string-append prefix part "." kind))
               (split-projections others))]
      [(cons name rest) (cons name (split-projections rest))]))

  (define ((renamed renames) name)
    (for/fold ([name name]) ([rename (in-list renames)])
      (match-define (list from to) rename)
      (regexp-replace from name to)))

  (define (racket-names pytorch-names renames)
    (~>> pytorch-names
         (map (renamed renames))
         split-projections
         (map (lambda (name) (~> name (string-replace "out_proj." "out.") with-hyphens)))))

  (define (sorted names) (sort names string<?))

  (define (check-names key pytorch-names)
    (match-define (network module call renames) (hash-ref networks key))
    (define ours (map car (named-parameters (build module call))))
    (define theirs (racket-names pytorch-names renames))
    (match (hash-ref expected-differences key #f)
      [#f (check-equal? ours theirs)]
      [(difference reason racket-order pytorch-only)
       (check-equal? ours racket-order reason)
       (check-equal? (sorted (append ours pytorch-only)) (sorted theirs) reason)
       (check-not-equal? ours (remove* pytorch-only theirs)
                         "the orders agree: drop the expected difference")]))

  (cond
    [(python-torch-available?)
     (define pytorch (python-check "layer_names.py"))
     (check-equal? (sort (hash-keys pytorch) symbol<?) (sort (hash-keys networks) symbol<?))
     (for ([(key names) (in-hash pytorch)])
       (match names
         [(== (json-null))
          (printf "[layer-names-parity-test] skipped ~a: python3 lacks a module it imports\n"
                  key)]
         [_
          (test-case (format "L2: ~a's parameters are in PyTorch's order" key)
            (check-names key names))]))]
    [else
     (printf "[layer-names-parity-test] skipped: python3 `torch` ~a\n"
             "not available (run inside `nix develop`)")]))
