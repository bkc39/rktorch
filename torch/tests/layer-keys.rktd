(constructor torch/nn Linear
 (arity 2)
 (required)
 (accepted
  #:bias?
  #:drawn)
 (object-name Linear))
(constructor torch/nn Conv1d
 (arity 3)
 (required)
 (accepted
  #:dilation
  #:padding
  #:stride)
 (object-name Conv1d))
(constructor torch/nn Conv2d
 (arity 3)
 (required)
 (accepted
  #:bias?
  #:padding
  #:stride)
 (object-name Conv2d))
(constructor torch/nn ConvTranspose2d
 (arity 3)
 (required)
 (accepted
  #:bias?
  #:dilation
  #:groups
  #:output-padding
  #:padding
  #:stride)
 (object-name ConvTranspose2d))
(constructor torch/nn MaxPool2d
 (arity 1)
 (required)
 (accepted
  #:padding
  #:stride)
 (object-name MaxPool2d))
(constructor torch/nn Flatten
 (arity 0)
 (required)
 (accepted
  #:end-dim
  #:start-dim)
 (object-name Flatten))
(constructor torch/nn AvgPool2d
 (arity 1)
 (required)
 (accepted
  #:ceil-mode?
  #:count-include-pad?
  #:divisor-override
  #:padding
  #:stride)
 (object-name AvgPool2d))
(constructor torch/nn AdaptiveAvgPool2d
 (arity 1)
 (required)
 (accepted)
 (object-name AdaptiveAvgPool2d))
(constructor torch/nn Dropout
 (arity 0)
 (required)
 (accepted
  #:p)
 (object-name Dropout))
(constructor torch/nn Embedding
 (arity 2)
 (required)
 (accepted)
 (object-name Embedding))
(constructor torch/nn LayerNorm
 (arity 1)
 (required)
 (accepted
  #:bias?
  #:eps)
 (object-name LayerNorm))
(constructor torch/nn GroupNorm
 (arity 2)
 (required)
 (accepted
  #:eps)
 (object-name GroupNorm))
(constructor torch/nn BatchNorm1d
 (arity 1)
 (required)
 (accepted
  #:eps
  #:momentum)
 (object-name BatchNorm1d))
(constructor torch/nn BatchNorm2d
 (arity 1)
 (required)
 (accepted
  #:eps
  #:momentum)
 (object-name BatchNorm2d))
(constructor torch/nn Sequential
 (arity (at-least 0))
 (required)
 (accepted)
 (object-name Sequential))
(constructor torch/nn LayerList
 (arity 1)
 (required)
 (accepted)
 (object-name LayerList))
(constructor torch/nn LayerHash
 (arity 1)
 (required)
 (accepted)
 (object-name LayerHash))
(constructor torch/nn procedure->Layer
 (arity 1)
 (required)
 (accepted
  #:buffers
  #:children
  #:parameters)
 (object-name procedure->Layer))
(constructor torch/nn LSTM
 (arity 2)
 (required)
 (accepted
  #:batch-first?
  #:bias?
  #:bidirectional?
  #:dropout
  #:num-layers)
 (object-name LSTM))
(constructor torch/nn GRU
 (arity 2)
 (required)
 (accepted
  #:batch-first?
  #:bias?
  #:bidirectional?
  #:dropout
  #:num-layers)
 (object-name GRU))
(constructor torch/nn RNN
 (arity 2)
 (required)
 (accepted
  #:batch-first?
  #:bias?
  #:bidirectional?
  #:dropout
  #:nonlinearity
  #:num-layers)
 (object-name RNN))
(constructor torch/nn MultiheadAttention
 (arity 1)
 (required
  #:heads)
 (accepted
  #:batch-first?
  #:bias?
  #:dropout
  #:heads
  #:key-dim
  #:value-dim)
 (object-name MultiheadAttention))
(constructor torch/nn TransformerEncoderLayer
 (arity 1)
 (required
  #:heads)
 (accepted
  #:activation
  #:batch-first?
  #:bias?
  #:dropout
  #:ffn-width
  #:heads
  #:layer-norm-eps
  #:norm-first?)
 (object-name TransformerEncoderLayer))
(constructor torch/nn TransformerDecoderLayer
 (arity 1)
 (required
  #:heads)
 (accepted
  #:activation
  #:batch-first?
  #:bias?
  #:dropout
  #:ffn-width
  #:heads
  #:layer-norm-eps
  #:norm-first?)
 (object-name TransformerDecoderLayer))
(constructor torch/nn TransformerEncoder
 (arity 1)
 (required
  #:layers)
 (accepted
  #:activation
  #:batch-first?
  #:bias?
  #:dropout
  #:ffn-width
  #:heads
  #:layer-norm-eps
  #:layers
  #:norm
  #:norm-first?)
 (object-name TransformerEncoder))
(constructor torch/nn TransformerDecoder
 (arity 1)
 (required
  #:layers)
 (accepted
  #:activation
  #:batch-first?
  #:bias?
  #:dropout
  #:ffn-width
  #:heads
  #:layer-norm-eps
  #:layers
  #:norm
  #:norm-first?)
 (object-name TransformerDecoder))
(constructor torch/vision/resnet BasicBlock
 (arity 2)
 (required)
 (accepted
  #:stride)
 (object-name BasicBlock))
(constructor torch/vision/resnet Bottleneck
 (arity 2)
 (required)
 (accepted
  #:stride)
 (object-name Bottleneck))
(constructor torch/vision/resnet ResNet
 (arity 0)
 (required)
 (accepted
  #:base
  #:blocks
  #:classes)
 (object-name ResNet))
(constructor torch/vision/resnet ImageNetResNet
 (arity 1)
 (required)
 (accepted
  #:block
  #:classes)
 (object-name ImageNetResNet))
(constructor torch/vision/resnet resnet18
 (arity 0)
 (required)
 (accepted
  #:classes
  #:pretrained?)
 (object-name resnet18))
(constructor torch/vision/resnet resnet34
 (arity 0)
 (required)
 (accepted
  #:classes
  #:pretrained?)
 (object-name resnet34))
(constructor torch/vision/resnet resnet50
 (arity 0)
 (required)
 (accepted
  #:classes
  #:pretrained?)
 (object-name resnet50))
(constructor torch/vision/vgg VGG16Features
 (arity 0)
 (required)
 (accepted)
 (object-name VGG16Features))
(constructor torch/vision/vgg vgg16-features
 (arity 0)
 (required)
 (accepted
  #:pretrained?)
 (object-name vgg16-features))
(constructor torch/vision/vit PatchEmbed
 (arity 3)
 (required)
 (accepted)
 (object-name PatchEmbed))
(constructor torch/vision/vit VisionTransformer
 (arity 0)
 (required)
 (accepted
  #:classes
  #:depth
  #:dropout
  #:ffn-width
  #:heads
  #:image-size
  #:in-channels
  #:layer-norm-eps
  #:patch
  #:width)
 (object-name VisionTransformer))
(constructor torch/vision/diffusion TimeEmbedding
 (arity 1)
 (required)
 (accepted)
 (object-name TimeEmbedding))
(constructor torch/vision/diffusion ResBlock
 (arity 3)
 (required)
 (accepted
  #:dropout)
 (object-name ResBlock))
(constructor torch/vision/diffusion AttentionBlock
 (arity 1)
 (required)
 (accepted)
 (object-name AttentionBlock))
(constructor torch/vision/diffusion Downsample
 (arity 1)
 (required)
 (accepted)
 (object-name Downsample))
(constructor torch/vision/diffusion Upsample
 (arity 1)
 (required)
 (accepted)
 (object-name Upsample))
(constructor torch/vision/diffusion UNet
 (arity 0)
 (required)
 (accepted
  #:attention
  #:base
  #:blocks
  #:classes
  #:dropout
  #:mults)
 (object-name UNet))
(constructor torch/train hparam-scheduler
 (arity 2)
 (required)
 (accepted
  #:interval)
 (object-name hparam-scheduler))
(constructor torch/train param-group-scheduler
 (arity 2)
 (required)
 (accepted
  #:groups
  #:interval
  #:optimizer)
 (object-name param-group-scheduler))
(constructor torch/train gradient-accumulation-scheduler
 (arity 1)
 (required)
 (accepted)
 (object-name gradient-accumulation-scheduler))
(constructor torch/train lambda-callback
 (arity 0)
 (required)
 (accepted
  #:load-state!
  #:on-after-backward
  #:on-before-backward
  #:on-before-optimizer-step
  #:on-before-zero-grad
  #:on-exception
  #:on-fit-end
  #:on-fit-start
  #:on-load-checkpoint
  #:on-predict-batch-end
  #:on-predict-batch-start
  #:on-predict-end
  #:on-predict-epoch-end
  #:on-predict-epoch-start
  #:on-predict-start
  #:on-sanity-check-end
  #:on-sanity-check-start
  #:on-save-checkpoint
  #:on-test-batch-end
  #:on-test-batch-start
  #:on-test-end
  #:on-test-epoch-end
  #:on-test-epoch-start
  #:on-test-start
  #:on-train-batch-end
  #:on-train-batch-start
  #:on-train-end
  #:on-train-epoch-end
  #:on-train-epoch-start
  #:on-train-start
  #:on-validation-batch-end
  #:on-validation-batch-start
  #:on-validation-end
  #:on-validation-epoch-end
  #:on-validation-epoch-start
  #:on-validation-start
  #:setup
  #:state-dict
  #:state-key
  #:teardown)
 (object-name lambda-callback))
(constructor torch/train model-checkpoint
 (arity 0)
 (required
  #:dirpath)
 (accepted
  #:auto-insert-metric-name?
  #:dirpath
  #:enable-version-counter?
  #:every-n-epochs
  #:every-n-train-steps
  #:filename
  #:mode
  #:monitor
  #:save-last
  #:save-on-train-epoch-end
  #:save-top-k
  #:save-weights-only?
  #:verbose?)
 (object-name model-checkpoint))
(constructor torch/train on-exception-checkpoint
 (arity 0)
 (required
  #:dirpath)
 (accepted
  #:dirpath
  #:filename)
 (object-name on-exception-checkpoint))
(constructor torch/train ssl-online-evaluator
 (arity 1)
 (required
  #:classes)
 (accepted
  #:classes
  #:features
  #:lr
  #:name
  #:seed
  #:val-features)
 (object-name ssl-online-evaluator))
(constructor torch/train probe-evaluator
 (arity 1)
 (required)
 (accepted
  #:batch-size
  #:classes
  #:every-n-epochs
  #:floors
  #:forward
  #:k
  #:max-iter
  #:name
  #:pool
  #:select-per-class
  #:split-seed
  #:temperature
  #:weight-decays)
 (object-name probe-evaluator))
(constructor torch/train early-stopping
 (arity 1)
 (required)
 (accepted
  #:check-finite?
  #:check-on-train-epoch-end
  #:divergence-threshold
  #:min-delta
  #:mode
  #:patience
  #:stopping-threshold
  #:strict?
  #:verbose?)
 (object-name early-stopping))
(constructor torch/train timer
 (arity 0)
 (required)
 (accepted
  #:duration
  #:interval
  #:verbose?)
 (object-name timer))
(constructor torch/train spike-guard
 (arity 0)
 (required)
 (accepted
  #:atol
  #:check-finite?
  #:dirpath
  #:max-consecutive-skips
  #:mode
  #:rtol
  #:warmup
  #:window)
 (object-name spike-guard))
(constructor torch/train ema-weight-averaging
 (arity 0)
 (required)
 (accepted
  #:decay
  #:update-every-n-steps
  #:update-starting-at-step
  #:use-buffers?)
 (object-name ema-weight-averaging))
(constructor torch/train hparam-monitor
 (arity 0)
 (required)
 (accepted
  #:hparams
  #:log-momentum?
  #:log-weight-decay?
  #:logging-interval)
 (object-name hparam-monitor))
(constructor torch/train update-monitor
 (arity 0)
 (required)
 (accepted
  #:block-of
  #:every-n-steps)
 (object-name update-monitor))
(constructor torch/train throughput-monitor
 (arity 0)
 (required)
 (accepted
  #:batch-size-fn
  #:length-fn
  #:window-size)
 (object-name throughput-monitor))
(constructor torch/train model-summary
 (arity 0)
 (required)
 (accepted
  #:max-depth
  #:out)
 (object-name model-summary))
(constructor torch/train prediction-writer
 (arity 1)
 (required)
 (accepted
  #:exists
  #:max-shard-size)
 (object-name prediction-writer))
(constructor torch/train backbone-finetuning
 (arity 0)
 (required)
 (accepted
  #:backbone
  #:backbone-initial-lr
  #:backbone-initial-ratio-lr
  #:lambda-func
  #:optimizer
  #:should-align?
  #:train-bn?
  #:unfreeze-backbone-at-epoch)
 (object-name backbone-finetuning))
(constructor torch/scribblings/examples/05-mnist convnet
 (arity 0)
 (required)
 (accepted)
 (object-name convnet))
(constructor torch/scribblings/examples/05-mnist MnistClassifier
 (arity 0)
 (required)
 (accepted)
 (object-name MnistClassifier))
(constructor torch/scribblings/examples/06-gpt gpt
 (arity 2)
 (required)
 (accepted
  #:n-embd
  #:n-head
  #:n-layer)
 (object-name gpt))
(constructor torch/scribblings/examples/07-asr asr
 (arity 2)
 (required)
 (accepted
  #:dropout
  #:n-embd
  #:n-head)
 (object-name asr))
(constructor torch/scribblings/examples/08-diffusion DDPM
 (arity 1)
 (required)
 (accepted
  #:average?
  #:lr)
 (object-name DDPM))
(constructor torch/scribblings/examples/09-resnet CifarResNet
 (arity 1)
 (required
  #:max-lr)
 (accepted
  #:augment
  #:max-lr
  #:one-cycle?)
 (object-name CifarResNet))
(constructor torch/scribblings/examples/10-dcgan generator
 (arity 0)
 (required)
 (accepted
  #:latent)
 (object-name generator))
(constructor torch/scribblings/examples/10-dcgan discriminator
 (arity 0)
 (required)
 (accepted)
 (object-name discriminator))
(constructor torch/scribblings/examples/10-dcgan DCGAN
 (arity 0)
 (required)
 (accepted)
 (object-name DCGAN))
(constructor torch/scribblings/examples/11-vae vae
 (arity 0)
 (required)
 (accepted
  #:hidden
  #:latent)
 (object-name vae))
(constructor torch/scribblings/examples/12-char-rnn char-rnn
 (arity 1)
 (required)
 (accepted
  #:dropout
  #:hidden
  #:n-embd
  #:num-layers)
 (object-name char-rnn))
(constructor torch/scribblings/examples/13-translation encoder
 (arity 3)
 (required)
 (accepted)
 (object-name encoder))
(constructor torch/scribblings/examples/13-translation attention
 (arity 1)
 (required)
 (accepted)
 (object-name attention))
(constructor torch/scribblings/examples/13-translation decoder
 (arity 3)
 (required)
 (accepted)
 (object-name decoder))
(constructor torch/scribblings/examples/13-translation seq2seq
 (arity 2)
 (required)
 (accepted
  #:dropout
  #:hidden)
 (object-name seq2seq))
(constructor torch/scribblings/examples/16-style-transfer frozen-vgg
 (arity 1)
 (required)
 (accepted
  #:pretrained?)
 (object-name frozen-vgg))
(constructor torch/scribblings/examples/18-vit cifar-vit
 (arity (0 1))
 (required)
 (accepted)
 (object-name cifar-vit))
(constructor torch/scribblings/examples/18-vit small-vit
 (arity 0)
 (required)
 (accepted)
 (object-name small-vit))
(constructor torch/scribblings/examples/18-vit CifarViT
 (arity 1)
 (required
  #:total-steps)
 (accepted
  #:augment
  #:max-lr
  #:total-steps)
 (object-name CifarViT))
(constructor torch/scribblings/examples/19-dino dino-net
 (arity 1)
 (required)
 (accepted)
 (object-name dino-net))
(constructor torch/scribblings/examples/19-dino Dino
 (arity 1)
 (required
  #:epoch-steps
  #:epochs)
 (accepted
  #:epoch-steps
  #:epochs
  #:views)
 (object-name Dino))
(constructor torch/scribblings/examples/20-fashion-mnist fashion-net
 (arity 0)
 (required)
 (accepted)
 (object-name fashion-net))
(constructor torch/scribblings/examples/20-fashion-mnist FashionClassifier
 (arity 0)
 (required)
 (accepted)
 (object-name FashionClassifier))
(torch/nn (Linear 3 2)
 (next-draw -1.0845223665237427 -1.3985954523086548)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (2 3) float32 (-0.004322517663240433 0.3097158372402191 -0.4751853346824646 -0.4248946011066437) -0.6622348614037037 (-0.4751853346824646 -0.4248946011066437 -0.2223689705133438 0.15482072532176971) 0.9706738484586815)
  ("bias" (2) float32 (-0.011439144611358643 0.45777493715286255) 0.4463357925415039 (-0.011439144611358643 0.45777493715286255) 0.23589770950097574))
 (frozen)
 (evaluating))
(torch/nn (Linear 3 2 #:bias? #f)
 (next-draw 1.2644586563110352 -0.6874263882637024)
 (hparams)
 (descendants)
 (parameters
  "weight")
 (state
  ("weight" (2 3) float32 (-0.004322517663240433 0.3097158372402191 -0.4751853346824646 -0.4248946011066437) -0.6622348614037037 (-0.4751853346824646 -0.4248946011066437 -0.2223689705133438 0.15482072532176971) 0.9706738484586815))
 (frozen)
 (evaluating))
(torch/nn (Conv1d 2 3 3)
 (next-draw -1.37397038936615 2.8474254608154297)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3 2 3) float32 (-0.0030564817134290934 0.21900218725204468 -0.3360067903995514 -0.3004458546638489) -0.6916992862243205 (-0.16828937828540802 0.0151229752227664 0.16139492392539978 0.2449582815170288) 0.10171456397495382)
  ("bias" (3) float32 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.3062624931335449 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.4345290038638494))
 (frozen)
 (evaluating))
(torch/nn (Conv1d 2 3 3 #:stride 2 #:padding 1 #:dilation 2)
 (next-draw -1.37397038936615 2.8474254608154297)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3 2 3) float32 (-0.0030564817134290934 0.21900218725204468 -0.3360067903995514 -0.3004458546638489) -0.6916992862243205 (-0.16828937828540802 0.0151229752227664 0.16139492392539978 0.2449582815170288) 0.10171456397495382)
  ("bias" (3) float32 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.3062624931335449 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.4345290038638494))
 (frozen)
 (evaluating))
(torch/nn (Conv2d 2 3 3)
 (next-draw 1.8739570379257202 -1.3836137056350708)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3 2 3 3) float32 (-0.0017646604683250189 0.12644097208976746 -0.19399359822273254 -0.17346249520778656) -0.6255482046399266 (0.15074589848518372 0.23431941866874695 0.09354602545499802 0.031841691583395004) 0.6975766464144191)
  ("bias" (3) float32 (0.15803514420986176 -0.13878203928470612 0.043921709060668945) 0.06317481398582458 (0.15803514420986176 -0.13878203928470612 0.043921709060668945) 0.06477300808991093))
 (frozen)
 (evaluating))
(torch/nn (Conv2d 2 3 3 #:bias? #f)
 (next-draw -0.6859184503555298 -1.5051417350769043)
 (hparams)
 (descendants)
 (parameters
  "weight")
 (state
  ("weight" (3 2 3 3) float32 (-0.0017646604683250189 0.12644097208976746 -0.19399359822273254 -0.17346249520778656) -0.6255482046399266 (0.15074589848518372 0.23431941866874695 0.09354602545499802 0.031841691583395004) 0.6975766464144191))
 (frozen)
 (evaluating))
(torch/nn (Conv2d 2 3 (quote (3 1)) #:stride 2 #:padding 1)
 (next-draw -1.37397038936615 2.8474254608154297)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3 2 3 1) float32 (-0.0030564817134290934 0.21900218725204468 -0.3360067903995514 -0.3004458546638489) -0.6916992862243205 (-0.16828937828540802 0.0151229752227664 0.16139492392539978 0.2449582815170288) 0.10171456397495382)
  ("bias" (3) float32 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.3062624931335449 (-0.276768296957016 -0.17777696251869202 0.14828276634216309) -0.4345290038638494))
 (frozen)
 (evaluating))
(torch/nn (ConvTranspose2d 2 3 3)
 (next-draw 1.8739570379257202 -1.3836137056350708)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (2 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -0.5107579621253535 (0.12308351695537567 0.1913210153579712 0.07638001441955566 0.025998631492257118) 0.5695689614676398)
  ("bias" (3) float32 (0.12903515994548798 -0.11331506073474884 0.03586192429065704) 0.05158202350139618 (0.12903515994548798 -0.11331506073474884 0.03586192429065704) 0.05288694499486482))
 (frozen)
 (evaluating))
(torch/nn (ConvTranspose2d 2 3 3 #:bias? #f)
 (next-draw -0.6859184503555298 -1.5051417350769043)
 (hparams)
 (descendants)
 (parameters
  "weight")
 (state
  ("weight" (2 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -0.5107579621253535 (0.12308351695537567 0.1913210153579712 0.07638001441955566 0.025998631492257118) 0.5695689614676398))
 (frozen)
 (evaluating))
(torch/nn (ConvTranspose2d 2 4 3 #:groups 2)
 (next-draw 0.3703935444355011 1.4565025568008423)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (2 2 3 3) float32 (-0.0017646604683250189 0.12644097208976746 -0.19399359822273254 -0.17346249520778656) -1.0138443040195853 (-0.15277740359306335 -0.10850150138139725 -0.1646711379289627 -0.22074954211711884) 0.5173394059926657)
  ("bias" (4) float32 (-0.13758894801139832 0.20260919630527496 0.10517467558383942 0.11423841863870621) 0.28443334251642227 (-0.13758894801139832 0.20260919630527496 0.10517467558383942 0.11423841863870621) -0.18498201786247404))
 (frozen)
 (evaluating))
(torch/nn (MaxPool2d 2)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (Flatten)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (AvgPool2d 2)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (AdaptiveAvgPool2d 1)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (Dropout)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (Embedding 5 3)
 (next-draw 0.1227012425661087 -0.5663174986839294)
 (hparams)
 (descendants)
 (parameters
  "weight")
 (state
  ("weight" (5 3) float32 (1.5409960746765137 -0.293428897857666 -2.1787893772125244 0.5684312582015991) -3.968993365764618 (0.18203648924827576 -0.8566746115684509 1.1006041765213013 -1.0711873769760132) 4.1605796121557015))
 (frozen)
 (evaluating))
(torch/nn (LayerNorm 4)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (LayerNorm 4 #:bias? #f)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight")
 (state
  ("weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552))
 (frozen)
 (evaluating))
(torch/nn (LayerNorm (quote (2 3)))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (2 3) float32 (1.0 1.0 1.0 1.0) 6.0 (1.0 1.0 1.0 1.0) -0.23581846267983364)
  ("bias" (2 3) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (GroupNorm 2 4)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (BatchNorm1d 3)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3) float32 (1.0 1.0 1.0) 3.0 (1.0 1.0 1.0) 1.1241554693209974)
  ("bias" (3) float32 (0.0 0.0 0.0) 0.0 (0.0 0.0 0.0) 0.0)
  ("running-mean" (3) float32 (0.0 0.0 0.0) 0.0 (0.0 0.0 0.0) 0.0)
  ("running-var" (3) float32 (1.0 1.0 1.0) 3.0 (1.0 1.0 1.0) 1.1241554693209974)
  ("num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (BatchNorm2d 3)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters
  "weight"
  "bias")
 (state
  ("weight" (3) float32 (1.0 1.0 1.0) 3.0 (1.0 1.0 1.0) 1.1241554693209974)
  ("bias" (3) float32 (0.0 0.0 0.0) 0.0 (0.0 0.0 0.0) 0.0)
  ("running-mean" (3) float32 (0.0 0.0 0.0) 0.0 (0.0 0.0 0.0) 0.0)
  ("running-var" (3) float32 (1.0 1.0 1.0) 3.0 (1.0 1.0 1.0) 1.1241554693209974)
  ("num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (Sequential)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (Sequential (Linear 2 3) relu (Linear 3 1))
 (next-draw -0.33539512753486633 0.45635277032852173)
 (hparams)
 (descendants
  "0"
  "1"
  "2")
 (parameters
  "0.weight"
  "0.bias"
  "2.weight"
  "2.bias")
 (state
  ("0.weight" (3 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("0.bias" (3) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.48389595095068216 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.31502835230473847)
  ("2.weight" (1 3) float32 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) -0.1351957470178604 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) 0.10572795937551824)
  ("2.bias" (1) float32 (-0.55157071352005) -0.55157071352005 (-0.55157071352005) -0.55157071352005))
 (frozen)
 (evaluating))
(torch/nn (Sequential (list (Linear 2 3) (Linear 3 1)))
 (next-draw -0.33539512753486633 0.45635277032852173)
 (hparams)
 (descendants
  "0"
  "1")
 (parameters
  "0.weight"
  "0.bias"
  "1.weight"
  "1.bias")
 (state
  ("0.weight" (3 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("0.bias" (3) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.48389595095068216 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.31502835230473847)
  ("1.weight" (1 3) float32 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) -0.1351957470178604 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) 0.10572795937551824)
  ("1.bias" (1) float32 (-0.55157071352005) -0.55157071352005 (-0.55157071352005) -0.55157071352005))
 (frozen)
 (evaluating))
(torch/nn (LayerList (quote ()))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (LayerList (list (Linear 2 3) (Linear 3 1)))
 (next-draw -0.33539512753486633 0.45635277032852173)
 (hparams)
 (descendants
  "0"
  "1")
 (parameters
  "0.weight"
  "0.bias"
  "1.weight"
  "1.bias")
 (state
  ("0.weight" (3 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("0.bias" (3) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.48389595095068216 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.31502835230473847)
  ("1.weight" (1 3) float32 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) -0.1351957470178604 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) 0.10572795937551824)
  ("1.bias" (1) float32 (-0.55157071352005) -0.55157071352005 (-0.55157071352005) -0.55157071352005))
 (frozen)
 (evaluating))
(torch/nn (LayerHash (list (cons "b" (Linear 2 3)) (cons "a" (Linear 3 1))))
 (next-draw -0.33539512753486633 0.45635277032852173)
 (hparams)
 (descendants
  "b"
  "a")
 (parameters
  "b.weight"
  "b.bias"
  "a.weight"
  "a.bias")
 (state
  ("b.weight" (3 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("b.bias" (3) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.48389595095068216 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095) 0.31502835230473847)
  ("a.weight" (1 3) float32 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) -0.1351957470178604 (0.1527741253376007 -0.1744827926158905 -0.11348707973957062) 0.10572795937551824)
  ("a.bias" (1) float32 (-0.55157071352005) -0.55157071352005 (-0.55157071352005) -0.55157071352005))
 (frozen)
 (evaluating))
(torch/nn (procedure->Layer abs)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (procedure->Layer abs #:parameters (list (cons "scale" (Parameter (ones 2)))) #:buffers (list (cons "offset" (Buffer (zeros 2)))) #:children (list (cons "net" (Linear 2 2))))
 (next-draw 1.2644586563110352 -0.6874263882637024)
 (hparams)
 (descendants
  "net")
 (parameters
  "scale"
  "net.weight"
  "net.bias")
 (state
  ("scale" (2) float32 (1.0 1.0) 2.0 (1.0 1.0) 1.5403023058681398)
  ("net.weight" (2 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.7283393302932382 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) 0.9570241946246043)
  ("net.bias" (2) float32 (-0.27234524488449097 0.1896158903837204) -0.08272935450077057 (-0.27234524488449097 0.1896158903837204) -0.1698953420809264)
  ("offset" (2) float32 (0.0 0.0) 0.0 (0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (procedure->Layer (Linear 2 2))
 (next-draw 1.2644586563110352 -0.6874263882637024)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating))
(torch/nn (LSTM 3 2)
 (next-draw -0.02087947353720665 -0.7184800505638123)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0")
 (state
  ("weight_ih_l0" (8 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.7577338665723801 (0.2568332850933075 0.5871729254722595 -0.14552269876003265 0.5291363000869751) -0.7980334049266886)
  ("weight_hh_l0" (8 2) float32 (-0.11397384107112885 0.07482186704874039 0.6402683854103088 -0.6559619903564453) -1.4304989948868752 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 1.506421705288557)
  ("bias_ih_l0" (8) float32 (0.0371878482401371 -0.3625219762325287 0.11963163316249847 -0.6602218747138977) -0.8806583993136883 (-0.5109314918518066 -0.36453473567962646 0.44614049792289734 0.4145916998386383) 1.41664162238498)
  ("bias_hh_l0" (8) float32 (-0.3135983347892761 -0.02551409974694252 0.45223769545555115 0.7029582262039185) 1.2500059120357037 (0.28063806891441345 0.09552507102489471 0.4741054177284241 -0.41634613275527954) -1.2265071037438013))
 (frozen)
 (evaluating))
(torch/nn (LSTM 3 2 #:bias? #f)
 (next-draw 0.3703935444355011 1.4565025568008423)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0")
 (state
  ("weight_ih_l0" (8 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.7577338665723801 (0.2568332850933075 0.5871729254722595 -0.14552269876003265 0.5291363000869751) -0.7980334049266886)
  ("weight_hh_l0" (8 2) float32 (-0.11397384107112885 0.07482186704874039 0.6402683854103088 -0.6559619903564453) -1.4304989948868752 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 1.506421705288557))
 (frozen)
 (evaluating))
(torch/nn (LSTM 3 2 #:num-layers 2 #:bidirectional? #t)
 (next-draw -0.6790193319320679 1.4250833988189697)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0"
  "weight_ih_l0_reverse"
  "weight_hh_l0_reverse"
  "bias_ih_l0_reverse"
  "bias_hh_l0_reverse"
  "weight_ih_l1"
  "weight_hh_l1"
  "bias_ih_l1"
  "bias_hh_l1"
  "weight_ih_l1_reverse"
  "weight_hh_l1_reverse"
  "bias_ih_l1_reverse"
  "bias_hh_l1_reverse")
 (state
  ("weight_ih_l0" (8 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.7577338665723801 (0.2568332850933075 0.5871729254722595 -0.14552269876003265 0.5291363000869751) -0.7980334049266886)
  ("weight_hh_l0" (8 2) float32 (-0.11397384107112885 0.07482186704874039 0.6402683854103088 -0.6559619903564453) -1.4304989948868752 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 1.506421705288557)
  ("bias_ih_l0" (8) float32 (0.0371878482401371 -0.3625219762325287 0.11963163316249847 -0.6602218747138977) -0.8806583993136883 (-0.5109314918518066 -0.36453473567962646 0.44614049792289734 0.4145916998386383) 1.41664162238498)
  ("bias_hh_l0" (8) float32 (-0.3135983347892761 -0.02551409974694252 0.45223769545555115 0.7029582262039185) 1.2500059120357037 (0.28063806891441345 0.09552507102489471 0.4741054177284241 -0.41634613275527954) -1.2265071037438013)
  ("weight_ih_l0_reverse" (8 3) float32 (0.13176512718200684 -0.5482237935066223 -0.4900858998298645 -0.3652797341346741) 1.1821535136550665 (0.1407245248556137 -0.6148877739906311 0.06504851579666138 -0.4423697888851166) 2.303818924160675)
  ("weight_hh_l0_reverse" (8 2) float32 (-0.6589910984039307 0.6282590627670288 0.5376555323600769 -0.7053587436676025) -0.5432935804128647 (0.5061976313591003 0.2643950879573822 -0.699848473072052 -0.45869797468185425) 0.7249311977432356)
  ("bias_ih_l0_reverse" (8) float32 (0.3530690371990204 0.1479984074831009 -0.5516026616096497 -0.40716585516929626) 0.19768595695495605 (0.6652101874351501 0.47646117210388184 -0.30831632018089294 -0.17796801030635834) 0.3358087302951529)
  ("bias_hh_l0_reverse" (8) float32 (-0.6735885739326477 -0.012709634378552437 -0.5324930548667908 -0.5454315543174744) -1.5670158434659243 (-0.03896130621433258 0.10616858303546906 -0.28958162665367126 0.4195813238620758) 0.17497128178155597)
  ("weight_ih_l1" (8 4) float32 (-0.43030211329460144 0.6416075229644775 0.4845801889896393 -0.5962910652160645) 0.31773226521909237 (0.6698042154312134 0.4490523338317871 0.6713367104530334 -0.05113913118839264) -1.052465251497217)
  ("weight_hh_l1" (8 2) float32 (-0.6352092027664185 -0.3352232277393341 0.4814727008342743 -0.0045838067308068275) -3.2491741040721536 (0.4410805106163025 -0.5533177256584167 -0.1494896411895752 -0.2867124378681183) -2.610218214128276)
  ("bias_ih_l1" (8) float32 (-0.13619956374168396 -0.13883525133132935 -0.6345221996307373 -0.6105427742004395) -1.676457330584526 (-0.11064770072698593 0.009144432842731476 -0.32122084498405457 0.266366571187973) 0.6245803424778449)
  ("bias_hh_l1" (8) float32 (-0.6364373564720154 -0.047720685601234436 0.6218434572219849 -0.28842318058013916) 0.35311155021190643 (0.6385195851325989 0.25608137249946594 -0.6381362080574036 0.4473845660686493) -1.2556212006041463)
  ("weight_ih_l1_reverse" (8 4) float32 (-0.08159621059894562 -0.31565728783607483 0.5654402375221252 -0.5714095830917358) -0.7265756735578179 (-0.41058969497680664 0.49492764472961426 -0.2541801333427429 0.5964365601539612) 0.7264128354345656)
  ("weight_hh_l1_reverse" (8 2) float32 (0.2556951344013214 0.08953811228275299 -0.005263719707727432 -0.13978196680545807) 0.2102853311225772 (-0.05077464506030083 0.699497401714325 0.25543317198753357 0.020020343363285065) 0.952252266751517)
  ("bias_ih_l1_reverse" (8) float32 (-0.6127857565879822 0.35028505325317383 -0.5036585330963135 -0.200722336769104) -0.7178795193322003 (-0.23724587261676788 -0.10471358895301819 0.007734536658972502 0.5832269787788391) 0.5572771500435927)
  ("bias_hh_l1_reverse" (8) float32 (0.08827438205480576 0.6333504319190979 0.4325460195541382 -0.4470427632331848) 0.4327038899064064 (0.31714028120040894 -0.4998509883880615 -0.2996896207332611 0.20797614753246307) 0.2129964763362603))
 (frozen)
 (evaluating))
(torch/nn (GRU 3 2)
 (next-draw -0.2141861468553543 -0.4319688677787781)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0")
 (state
  ("weight_ih_l0" (6 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -1.1980582177639008 (-0.2914857566356659 0.026193760335445404 0.2795442044734955 0.42428016662597656) 0.1761747598228578)
  ("weight_hh_l0" (6 2) float32 (-0.47937673330307007 -0.3079187273979187 0.2568332850933075 0.5871729254722595) -0.23868661373853683 (0.6402683854103088 -0.6559619903564453 -0.4451505243778229 -0.17901486158370972) -0.26450444587373)
  ("bias_ih_l0" (6) float32 (-0.2756301760673523 0.6109408140182495 -0.45833221077919006 -0.32550448179244995) -1.604788064956665 (-0.45833221077919006 -0.32550448179244995 -0.49401339888572693 -0.6622486114501953) 0.7024968670422831)
  ("bias_hh_l0" (6) float32 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 0.5279659070074558 (0.31552404165267944 0.34271523356437683 0.0371878482401371 -0.3625219762325287) -0.6820874054416812))
 (frozen)
 (evaluating))
(torch/nn (GRU 3 2 #:bias? #f)
 (next-draw -0.9528351426124573 0.37172138690948486)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0")
 (state
  ("weight_ih_l0" (6 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -1.1980582177639008 (-0.2914857566356659 0.026193760335445404 0.2795442044734955 0.42428016662597656) 0.1761747598228578)
  ("weight_hh_l0" (6 2) float32 (-0.47937673330307007 -0.3079187273979187 0.2568332850933075 0.5871729254722595) -0.23868661373853683 (0.6402683854103088 -0.6559619903564453 -0.4451505243778229 -0.17901486158370972) -0.26450444587373))
 (frozen)
 (evaluating))
(torch/nn (GRU 3 2 #:num-layers 2 #:bidirectional? #t)
 (next-draw -1.7786636352539063 0.8476512432098389)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0"
  "weight_ih_l0_reverse"
  "weight_hh_l0_reverse"
  "bias_ih_l0_reverse"
  "bias_hh_l0_reverse"
  "weight_ih_l1"
  "weight_hh_l1"
  "bias_ih_l1"
  "bias_hh_l1"
  "weight_ih_l1_reverse"
  "weight_hh_l1_reverse"
  "bias_ih_l1_reverse"
  "bias_hh_l1_reverse")
 (state
  ("weight_ih_l0" (6 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -1.1980582177639008 (-0.2914857566356659 0.026193760335445404 0.2795442044734955 0.42428016662597656) 0.1761747598228578)
  ("weight_hh_l0" (6 2) float32 (-0.47937673330307007 -0.3079187273979187 0.2568332850933075 0.5871729254722595) -0.23868661373853683 (0.6402683854103088 -0.6559619903564453 -0.4451505243778229 -0.17901486158370972) -0.26450444587373)
  ("bias_ih_l0" (6) float32 (-0.2756301760673523 0.6109408140182495 -0.45833221077919006 -0.32550448179244995) -1.604788064956665 (-0.45833221077919006 -0.32550448179244995 -0.49401339888572693 -0.6622486114501953) 0.7024968670422831)
  ("bias_hh_l0" (6) float32 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 0.5279659070074558 (0.31552404165267944 0.34271523356437683 0.0371878482401371 -0.3625219762325287) -0.6820874054416812)
  ("weight_ih_l0_reverse" (6 3) float32 (0.11963163316249847 -0.6602218747138977 -0.5109314918518066 -0.36453473567962646) -0.5771426595747471 (0.13176512718200684 -0.5482237935066223 -0.4900858998298645 -0.3652797341346741) -0.07266723438307143)
  ("weight_hh_l0_reverse" (6 2) float32 (0.3199467658996582 0.2843703329563141 -0.4188564717769623 0.21362197399139404) 1.2024395521730185 (0.4386724829673767 0.6789597272872925 -0.544913113117218 -0.2591332197189331) 0.08043419279165236)
  ("bias_ih_l0_reverse" (6) float32 (0.27789995074272156 0.5858728885650635 0.6153295040130615 0.6239204406738281) 1.6288595348596573 (0.6153295040130615 0.6239204406738281 0.1407245248556137 -0.6148877739906311) -0.5456996556475733)
  ("bias_hh_l0_reverse" (6) float32 (0.06504851579666138 -0.4423697888851166 -0.6589910984039307 0.6282590627670288) -0.5757565200328827 (-0.6589910984039307 0.6282590627670288 0.5376555323600769 -0.7053587436676025) -1.073218310044975)
  ("weight_ih_l1" (6 4) float32 (0.1323506236076355 -0.11911921203136444 -0.1163623034954071 -0.3236829936504364) -1.9113951940089464 (-0.6735885739326477 -0.012709634378552437 -0.5324930548667908 -0.5454315543174744) 1.0030567616171935)
  ("weight_hh_l1" (6 2) float32 (-0.03896130621433258 0.10616858303546906 -0.28958162665367126 0.4195813238620758) 0.4235954023897648 (-0.17598779499530792 0.03190651163458824 0.10316764563322067 0.16770753264427185) 0.11323871429384857)
  ("bias_ih_l1" (6) float32 (0.27748867869377136 0.04235581308603287 -0.3450177311897278 0.3345951437950134) -0.7879763767123222 (-0.3450177311897278 0.3345951437950134 -0.678291380405426 -0.4191069006919861) 0.43718103229811434)
  ("bias_hh_l1" (6) float32 (-0.1770099401473999 -0.34444114565849304 -0.24736954271793365 -0.5795600414276123) -1.3476443588733673 (-0.24736954271793365 -0.5795600414276123 -0.15041232109069824 0.15114863216876984) 0.45478106513140804)
  ("weight_ih_l1_reverse" (6 4) float32 (-0.4606558680534363 -0.036288268864154816 0.5061829686164856 -0.07269075512886047) -0.4737702375277877 (-0.14342723786830902 0.3877815902233124 0.38229095935821533 -0.6819562911987305) -2.8449386384516733)
  ("weight_hh_l1_reverse" (6 2) float32 (0.4410805106163025 -0.5533177256584167 -0.1494896411895752 -0.2867124378681183) -2.224896624684334 (-0.11064770072698593 0.009144432842731476 -0.32122084498405457 0.266366571187973) -0.2532472016655738)
  ("bias_ih_l1_reverse" (6) float32 (-0.6364373564720154 -0.047720685601234436 0.6218434572219849 -0.28842318058013916) 0.5438631922006607 (0.6218434572219849 -0.28842318058013916 0.6385195851325989 0.25608137249946594) -0.9801860077092475)
  ("bias_hh_l1_reverse" (6) float32 (-0.6381362080574036 0.4473845660686493 -0.08159621059894562 -0.31565728783607483) -0.5939744859933853 (-0.08159621059894562 -0.31565728783607483 0.5654402375221252 -0.5714095830917358) -0.5816426394011239))
 (frozen)
 (evaluating))
(torch/nn (RNN 3 2)
 (next-draw -0.7830641269683838 1.0621709823608398)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0")
 (state
  ("weight_ih_l0" (2 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("weight_hh_l0" (2 2) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.6710052872076631 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.1297915133664377)
  ("bias_ih_l0" (2) float32 (-0.2136969119310379 -0.13899271190166473) -0.35268962383270264 (-0.2136969119310379 -0.13899271190166473) -0.2887949946703734)
  ("bias_hh_l0" (2) float32 (-0.6755334138870239 -0.4683041572570801) -1.143837571144104 (-0.6755334138870239 -0.4683041572570801) -0.9285592299006602))
 (frozen)
 (evaluating))
(torch/nn (RNN 3 2 #:nonlinearity (quote relu))
 (next-draw -0.7830641269683838 1.0621709823608398)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0")
 (state
  ("weight_ih_l0" (2 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("weight_hh_l0" (2 2) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.6710052872076631 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.1297915133664377)
  ("bias_ih_l0" (2) float32 (-0.2136969119310379 -0.13899271190166473) -0.35268962383270264 (-0.2136969119310379 -0.13899271190166473) -0.2887949946703734)
  ("bias_hh_l0" (2) float32 (-0.6755334138870239 -0.4683041572570801) -1.143837571144104 (-0.6755334138870239 -0.4683041572570801) -0.9285592299006602))
 (frozen)
 (evaluating))
(torch/nn (RNN 3 2 #:bias? #f)
 (next-draw 0.1603812575340271 -0.6064512133598328)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0")
 (state
  ("weight_ih_l0" (2 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("weight_hh_l0" (2 2) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.6710052872076631 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.1297915133664377))
 (frozen)
 (evaluating))
(torch/nn (RNN 3 2 #:num-layers 2 #:bidirectional? #t)
 (next-draw 0.5186367630958557 -1.3125219345092773)
 (hparams)
 (descendants)
 (parameters
  "weight_ih_l0"
  "weight_hh_l0"
  "bias_ih_l0"
  "bias_hh_l0"
  "weight_ih_l0_reverse"
  "weight_hh_l0_reverse"
  "bias_ih_l0_reverse"
  "bias_hh_l0_reverse"
  "weight_ih_l1"
  "weight_hh_l1"
  "bias_ih_l1"
  "bias_hh_l1"
  "weight_ih_l1_reverse"
  "weight_hh_l1_reverse"
  "bias_ih_l1_reverse"
  "bias_hh_l1_reverse")
 (state
  ("weight_ih_l0" (2 3) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.8110686847940087 (-0.5819807648658752 -0.5203874707221985 -0.27234524488449097 0.1896158903837204) 1.1888277844806918)
  ("weight_hh_l0" (2 2) float32 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.6710052872076631 (-0.014010033570230007 0.5606575012207031 -0.06275151669979095 0.1871093362569809) 0.1297915133664377)
  ("bias_ih_l0" (2) float32 (-0.2136969119310379 -0.13899271190166473) -0.35268962383270264 (-0.2136969119310379 -0.13899271190166473) -0.2887949946703734)
  ("bias_hh_l0" (2) float32 (-0.6755334138870239 -0.4683041572570801) -1.143837571144104 (-0.6755334138870239 -0.4683041572570801) -0.9285592299006602)
  ("weight_ih_l0_reverse" (2 3) float32 (-0.2914857566356659 0.026193760335445404 0.2795442044734955 0.42428016662597656) -0.3487630859017372 (0.2795442044734955 0.42428016662597656 -0.47937673330307007 -0.3079187273979187) -0.5877021807546637)
  ("weight_hh_l0_reverse" (2 2) float32 (0.2568332850933075 0.5871729254722595 -0.14552269876003265 0.5291363000869751) 1.2276198118925095 (0.2568332850933075 0.5871729254722595 -0.14552269876003265 0.5291363000869751) 0.11080201463907402)
  ("bias_ih_l0_reverse" (2) float32 (-0.11397384107112885 0.07482186704874039) -0.03915197402238846 (-0.11397384107112885 0.07482186704874039) -0.07354741377533502)
  ("bias_hh_l0_reverse" (2) float32 (0.6402683854103088 -0.6559619903564453) -0.015693604946136475 (0.6402683854103088 -0.6559619903564453) 0.285850609458867)
  ("weight_ih_l1" (2 4) float32 (-0.4451505243778229 -0.17901486158370972 -0.2756301760673523 0.6109408140182495) -2.2289534509181976 (-0.45833221077919006 -0.32550448179244995 -0.49401339888572693 -0.6622486114501953) -1.7983519575902844)
  ("weight_hh_l1" (2 2) float32 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) 0.8533000349998474 (-0.41276684403419495 0.6078276038169861 0.31552404165267944 0.34271523356437683) -0.5549460296093047)
  ("bias_ih_l1" (2) float32 (0.0371878482401371 -0.3625219762325287) -0.3253341279923916 (0.0371878482401371 -0.3625219762325287) -0.1586836114461731)
  ("bias_hh_l1" (2) float32 (0.11963163316249847 -0.6602218747138977) -0.5405902415513992 (0.11963163316249847 -0.6602218747138977) -0.23708776813000654)
  ("weight_ih_l1_reverse" (2 4) float32 (-0.5109314918518066 -0.36453473567962646 0.44614049792289734 0.4145916998386383) 0.8013494573533535 (-0.3135983347892761 -0.02551409974694252 0.45223769545555115 0.7029582262039185) -0.1420619240897189)
  ("weight_hh_l1_reverse" (2 2) float32 (0.28063806891441345 0.09552507102489471 0.4741054177284241 -0.41634613275527954) 0.4339224249124527 (0.28063806891441345 0.09552507102489471 0.4741054177284241 -0.41634613275527954) 0.5471325626961764)
  ("bias_ih_l1_reverse" (2) float32 (0.13176512718200684 -0.5482237935066223) -0.4164586663246155 (0.13176512718200684 -0.5482237935066223) -0.16444145258140008)
  ("bias_hh_l1_reverse" (2) float32 (-0.4900858998298645 -0.3652797341346741) -0.8553656339645386 (-0.4900858998298645 -0.3652797341346741) -0.6874473824697299))
 (frozen)
 (evaluating))
(torch/nn (MultiheadAttention 4 #:heads 2)
 (next-draw -2.2187793254852295 0.2589845359325409)
 (hparams)
 (descendants
  "query"
  "key"
  "value"
  "out")
 (parameters
  "query.weight"
  "query.bias"
  "key.weight"
  "key.bias"
  "value.weight"
  "value.bias"
  "out.weight"
  "out.bias")
 (state
  ("query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (MultiheadAttention 4 #:heads 2 #:bias? #f)
 (next-draw 0.1919950693845749 0.5427713394165039)
 (hparams)
 (descendants
  "query"
  "key"
  "value"
  "out")
 (parameters
  "query.weight"
  "key.weight"
  "value.weight"
  "out.weight")
 (state
  ("query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934))
 (frozen)
 (evaluating))
(torch/nn (MultiheadAttention 4 #:heads 2 #:key-dim 3 #:value-dim 5)
 (next-draw -2.2187793254852295 0.2589845359325409)
 (hparams)
 (descendants
  "query"
  "key"
  "value"
  "out")
 (parameters
  "query.weight"
  "query.bias"
  "key.weight"
  "key.bias"
  "value.weight"
  "value.bias"
  "out.weight"
  "out.bias")
 (state
  ("query.weight" (4 4) float32 (0.31455525755882263 0.7191370725631714 -0.17822816967964172 0.6480569839477539) -1.293550081551075 (-0.5613400340080261 -0.39865994453430176 -0.6050403714179993 -0.81108558177948) 0.6638376868921091)
  ("query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("key.weight" (4 3) float32 (-0.5404386520385742 0.795833170413971 0.4131179451942444 0.4487195909023285) -0.03582046180963516 (-0.6689663529396057 -0.47728803753852844 0.5841350555419922 0.5428279638290405) -1.3498869311948263)
  ("key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("value.weight" (4 5) float32 (-0.3621121942996979 -0.029461147263646126 0.5221991539001465 0.8117063045501709) 1.001166231930256 (0.44823378324508667 -0.10305605083703995 0.031175101175904274 0.18918611109256744) -0.22570497565385406)
  ("value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoderLayer 4 #:heads 2)
 (next-draw 0.508457362651825 -0.9089599847793579)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "dropout1"
  "dropout2")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (2048 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) -10.595584571361542 (-0.4095572829246521 0.25257349014282227 0.39968013763427734 0.02370297908782959) 20.433879119714092)
  ("linear1.bias" (2048) float32 (-0.07111084461212158 -0.22116726636886597 0.16304469108581543 0.03992116451263428) 5.085537970066071 (-0.29037725925445557 0.39014309644699097 0.18301165103912354 0.13109689950942993) -2.6389108923792994)
  ("linear2.weight" (4 2048) float32 (0.018301699310541153 0.008126631379127502 -0.021793236956000328 0.008782188408076763) 1.9059929079585345 (0.014548064209520817 -0.017034273594617844 0.019634287804365158 0.005418975837528706) 1.9570379395422877)
  ("linear2.bias" (4) float32 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.01725228177383542 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.028694294554828817)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8 #:bias? #f)
 (next-draw -0.4583958089351654 -0.3359880745410919)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "dropout1"
  "dropout2")
 (parameters
  "self-attn.query.weight"
  "self-attn.key.weight"
  "self-attn.value.weight"
  "self-attn.out.weight"
  "linear1.weight"
  "linear2.weight"
  "norm1.weight"
  "norm2.weight")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("linear1.weight" (8 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.0688637495040894 (0.3579357862472534 0.18695557117462158 -0.49486762285232544 -0.32434844970703125) -1.9469991408141618)
  ("linear2.weight" (4 8) float32 (0.1765345185995102 0.07399920374155045 -0.27580133080482483 -0.20358292758464813) -1.2261844603344798 (-0.339145690202713 -0.20955345034599304 -0.08850497007369995 -0.17222057282924652) 0.37092204834147013)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8 #:norm-first? #t)
 (next-draw -1.3360486030578613 0.8870960474014282)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "dropout1"
  "dropout2")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8 #:activation (Sequential (Linear 8 8)))
 (next-draw 0.49878615140914917 -0.5233232378959656)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "dropout1"
  "dropout2"
  "activation"
  "activation.0")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias"
  "activation.0.weight"
  "activation.0.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (8 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -2.5012596249580383 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 2.719654335406628)
  ("linear1.bias" (8) float32 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) 0.2125750184059143 (-0.05769723653793335 -0.22320342063903809 0.39982664585113525 -0.4040476083755493) 0.4776214488730248)
  ("linear2.weight" (4 8) float32 (0.03793802112340927 -0.07402301579713821 0.25247693061828613 0.09869249165058136) -0.061582634691148996 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) -0.8040430321619888)
  ("linear2.bias" (4) float32 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) 0.006253750529140234 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) -0.04288635667937454)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoderLayer 4 #:heads 2)
 (next-draw 0.3161200284957886 0.23380295932292938)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "multihead-attn"
  "multihead-attn.query"
  "multihead-attn.key"
  "multihead-attn.value"
  "multihead-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "norm3"
  "dropout1"
  "dropout2"
  "dropout3")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "multihead-attn.query.weight"
  "multihead-attn.query.bias"
  "multihead-attn.key.weight"
  "multihead-attn.key.bias"
  "multihead-attn.value.weight"
  "multihead-attn.value.bias"
  "multihead-attn.out.weight"
  "multihead-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias"
  "norm3.weight"
  "norm3.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (2048 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -6.312963545322418 (-0.488966703414917 0.2581053376197815 0.17217302322387695 -0.4743461608886719) -4.664830955442337)
  ("linear1.bias" (2048) float32 (0.2171574831008911 -0.10683262348175049 0.2034820318222046 0.4540684223175049) 2.749454081058502 (-0.4400923252105713 -0.12826037406921387 0.014356613159179688 -0.20380526781082153) 7.084033781571309)
  ("linear2.weight" (4 2048) float32 (-0.008971868082880974 -0.0022722315043210983 0.007599787786602974 0.01001742109656334) 1.8637766912097504 (0.012090492062270641 0.0031876186840236187 -0.015324641019105911 0.020421253517270088) 1.195860622174051)
  ("linear2.bias" (4) float32 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.04179427167400718 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.014902929143785054)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8 #:bias? #f)
 (next-draw 0.27386975288391113 0.567926287651062)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "multihead-attn"
  "multihead-attn.query"
  "multihead-attn.key"
  "multihead-attn.value"
  "multihead-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "norm3"
  "dropout1"
  "dropout2"
  "dropout3")
 (parameters
  "self-attn.query.weight"
  "self-attn.key.weight"
  "self-attn.value.weight"
  "self-attn.out.weight"
  "multihead-attn.query.weight"
  "multihead-attn.key.weight"
  "multihead-attn.value.weight"
  "multihead-attn.out.weight"
  "linear1.weight"
  "linear2.weight"
  "norm1.weight"
  "norm2.weight"
  "norm3.weight")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("multihead-attn.query.weight" (4 4) float32 (-0.5707030296325684 0.5440883040428162 0.4656233787536621 -0.6108586192131042) -0.47050606459379196 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) 0.6278088946434741)
  ("multihead-attn.key.weight" (4 4) float32 (0.305766761302948 0.12817038595676422 -0.47770196199417114 -0.35261601209640503) -1.1858745198696852 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.5151977611530596)
  ("multihead-attn.value.weight" (4 4) float32 (-0.3726525902748108 0.5556484460830688 0.4196587800979614 -0.5164032578468323) -0.9379393439739943 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) 0.13110031438048764)
  ("multihead-attn.out.weight" (4 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.4530303478240967 (0.09950727224349976 -0.43479132652282715 0.045996248722076416 -0.31280267238616943) -1.2927614431026975)
  ("linear1.weight" (8 4) float32 (-0.17491668462753296 -0.4098108410835266 -0.10635757446289063 0.10687822103500366) -1.307018220424652 (0.31189101934432983 -0.391254723072052 -0.1057051420211792 -0.20273631811141968) 2.6400356238229166)
  ("linear2.weight" (4 8) float32 (-0.06809978187084198 -0.06941762566566467 -0.31726109981536865 -0.3052713871002197) 0.010007821023464203 (-0.29135677218437195 0.19157083332538605 0.28071364760398865 0.24191001057624817) 0.5928055447722766)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8 #:norm-first? #t)
 (next-draw -2.67256498336792 -0.031332600861787796)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "multihead-attn"
  "multihead-attn.query"
  "multihead-attn.key"
  "multihead-attn.value"
  "multihead-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "norm3"
  "dropout1"
  "dropout2"
  "dropout3")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "multihead-attn.query.weight"
  "multihead-attn.query.bias"
  "multihead-attn.key.weight"
  "multihead-attn.key.bias"
  "multihead-attn.value.weight"
  "multihead-attn.value.bias"
  "multihead-attn.out.weight"
  "multihead-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias"
  "norm3.weight"
  "norm3.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8 #:activation (Sequential (Linear 8 8)))
 (next-draw -0.8521193861961365 -1.1940935850143433)
 (hparams)
 (descendants
  "self-attn"
  "self-attn.query"
  "self-attn.key"
  "self-attn.value"
  "self-attn.out"
  "multihead-attn"
  "multihead-attn.query"
  "multihead-attn.key"
  "multihead-attn.value"
  "multihead-attn.out"
  "linear1"
  "dropout"
  "linear2"
  "norm1"
  "norm2"
  "norm3"
  "dropout1"
  "dropout2"
  "dropout3"
  "activation"
  "activation.0")
 (parameters
  "self-attn.query.weight"
  "self-attn.query.bias"
  "self-attn.key.weight"
  "self-attn.key.bias"
  "self-attn.value.weight"
  "self-attn.value.bias"
  "self-attn.out.weight"
  "self-attn.out.bias"
  "multihead-attn.query.weight"
  "multihead-attn.query.bias"
  "multihead-attn.key.weight"
  "multihead-attn.key.bias"
  "multihead-attn.value.weight"
  "multihead-attn.value.bias"
  "multihead-attn.out.weight"
  "multihead-attn.out.bias"
  "linear1.weight"
  "linear1.bias"
  "linear2.weight"
  "linear2.bias"
  "norm1.weight"
  "norm1.bias"
  "norm2.weight"
  "norm2.bias"
  "norm3.weight"
  "norm3.bias"
  "activation.0.weight"
  "activation.0.bias")
 (state
  ("self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.query.weight" (4 4) float32 (-0.11795228719711304 -0.12023486942052841 -0.5495123863220215 -0.5287455916404724) -1.1460511460900307 (0.5529742240905762 0.22177299857139587 -0.5526422262191772 0.38744643330574036) 0.503751455237216)
  ("multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.key.weight" (4 4) float32 (-0.07066439837217331 -0.2733672559261322 0.48968565464019775 -0.49485525488853455) 1.1633851677179337 (-0.5046447515487671 0.3318104147911072 0.48621031641960144 0.41900044679641724) 0.04375455759767316)
  ("multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.value.weight" (4 4) float32 (-0.4319542348384857 0.027311744168400764 -0.4316822290420532 -0.3371013402938843) -1.7926181545481086 (-0.355581134557724 0.42861995100975037 -0.2201264649629593 0.5165292620658875) -0.28215629920839247)
  ("multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("multihead-attn.out.weight" (4 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -0.680010974407196 (-0.1014183759689331 0.27420300245285034 0.2703205347061157 -0.482215940952301) 2.3767961076181354)
  ("multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("linear1.weight" (8 4) float32 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.05295538902282715 (0.22425204515457153 -0.3534480333328247 -0.21191257238388062 0.14706134796142578) 1.3025024725866612)
  ("linear1.bias" (8) float32 (0.16509604454040527 0.3751140236854553 -0.160957932472229 0.0008004307746887207) 0.1019473671913147 (0.25741177797317505 -0.48354607820510864 0.36149030923843384 -0.41346120834350586) 0.16392434332159062)
  ("linear2.weight" (4 8) float32 (0.004872850142419338 -0.060110002756118774 -0.18620701134204865 0.04672951623797417) -1.0456733191385865 (0.31002265214920044 -0.22960153222084045 -0.040220778435468674 0.101290762424469) -0.5109485883492911)
  ("linear2.bias" (4) float32 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.23060969077050686 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.27733657470626066)
  ("norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder 4 #:heads 2 #:layers 2)
 (next-draw 0.508457362651825 -0.9089599847793579)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (2048 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) -10.595584571361542 (-0.4095572829246521 0.25257349014282227 0.39968013763427734 0.02370297908782959) 20.433879119714092)
  ("layers.0.linear1.bias" (2048) float32 (-0.07111084461212158 -0.22116726636886597 0.16304469108581543 0.03992116451263428) 5.085537970066071 (-0.29037725925445557 0.39014309644699097 0.18301165103912354 0.13109689950942993) -2.6389108923792994)
  ("layers.0.linear2.weight" (4 2048) float32 (0.018301699310541153 0.008126631379127502 -0.021793236956000328 0.008782188408076763) 1.9059929079585345 (0.014548064209520817 -0.017034273594617844 0.019634287804365158 0.005418975837528706) 1.9570379395422877)
  ("layers.0.linear2.bias" (4) float32 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.01725228177383542 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.028694294554828817)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (2048 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) -10.595584571361542 (-0.4095572829246521 0.25257349014282227 0.39968013763427734 0.02370297908782959) 20.433879119714092)
  ("layers.1.linear1.bias" (2048) float32 (-0.07111084461212158 -0.22116726636886597 0.16304469108581543 0.03992116451263428) 5.085537970066071 (-0.29037725925445557 0.39014309644699097 0.18301165103912354 0.13109689950942993) -2.6389108923792994)
  ("layers.1.linear2.weight" (4 2048) float32 (0.018301699310541153 0.008126631379127502 -0.021793236956000328 0.008782188408076763) 1.9059929079585345 (0.014548064209520817 -0.017034273594617844 0.019634287804365158 0.005418975837528706) 1.9570379395422877)
  ("layers.1.linear2.bias" (4) float32 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.01725228177383542 (0.021401429548859596 0.00916400458663702 -0.018887288868427277 0.005574136506766081) 0.028694294554828817)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t)
 (next-draw -1.3360486030578613 0.8870960474014282)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("layers.0.linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("layers.0.linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("layers.0.linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("layers.1.linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("layers.1.linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("layers.1.linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t #:bias? #f)
 (next-draw -0.4583958089351654 -0.3359880745410919)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.out.weight"
  "layers.0.linear1.weight"
  "layers.0.linear2.weight"
  "layers.0.norm1.weight"
  "layers.0.norm2.weight"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.out.weight"
  "layers.1.linear1.weight"
  "layers.1.linear2.weight"
  "layers.1.norm1.weight"
  "layers.1.norm2.weight"
  "norm.weight")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("layers.0.self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.linear1.weight" (8 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.0688637495040894 (0.3579357862472534 0.18695557117462158 -0.49486762285232544 -0.32434844970703125) -1.9469991408141618)
  ("layers.0.linear2.weight" (4 8) float32 (0.1765345185995102 0.07399920374155045 -0.27580133080482483 -0.20358292758464813) -1.2261844603344798 (-0.339145690202713 -0.20955345034599304 -0.08850497007369995 -0.17222057282924652) 0.37092204834147013)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("layers.1.self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.linear1.weight" (8 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.0688637495040894 (0.3579357862472534 0.18695557117462158 -0.49486762285232544 -0.32434844970703125) -1.9469991408141618)
  ("layers.1.linear2.weight" (4 8) float32 (0.1765345185995102 0.07399920374155045 -0.27580133080482483 -0.20358292758464813) -1.2261844603344798 (-0.339145690202713 -0.20955345034599304 -0.08850497007369995 -0.17222057282924652) 0.37092204834147013)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:activation (Sequential (Linear 8 8)))
 (next-draw 0.49878615140914917 -0.5233232378959656)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.activation"
  "layers.0.activation.0"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.activation"
  "layers.1.activation.0")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.activation.0.weight"
  "layers.0.activation.0.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.activation.0.weight"
  "layers.1.activation.0.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -2.5012596249580383 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 2.719654335406628)
  ("layers.0.linear1.bias" (8) float32 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) 0.2125750184059143 (-0.05769723653793335 -0.22320342063903809 0.39982664585113525 -0.4040476083755493) 0.4776214488730248)
  ("layers.0.linear2.weight" (4 8) float32 (0.03793802112340927 -0.07402301579713821 0.25247693061828613 0.09869249165058136) -0.061582634691148996 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) -0.8040430321619888)
  ("layers.0.linear2.bias" (4) float32 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) 0.006253750529140234 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) -0.04288635667937454)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("layers.0.activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -2.5012596249580383 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 2.719654335406628)
  ("layers.1.linear1.bias" (8) float32 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) 0.2125750184059143 (-0.05769723653793335 -0.22320342063903809 0.39982664585113525 -0.4040476083755493) 0.4776214488730248)
  ("layers.1.linear2.weight" (4 8) float32 (0.03793802112340927 -0.07402301579713821 0.25247693061828613 0.09869249165058136) -0.061582634691148996 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) -0.8040430321619888)
  ("layers.1.linear2.bias" (4) float32 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) 0.006253750529140234 (0.04435905069112778 -0.08073203265666962 -0.002484219614416361 0.045110952109098434) -0.04288635667937454)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("layers.1.activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8) #:layers 2 #:norm (LayerNorm 4))
 (next-draw -1.3360486030578613 0.8870960474014282)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("layers.0.linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("layers.0.linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("layers.0.linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("layers.1.linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("layers.1.linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("layers.1.linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerEncoder (lambda () (TransformerEncoderLayer 4 #:heads 2 #:ffn-width 8)) #:layers 2)
 (next-draw 1.1075743436813354 0.6577959060668945)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.dropout1"
  "layers.1.dropout2")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.39889973402023315 (0.2496575117111206 0.10465067625045776 -0.3900420069694519 -0.28790974617004395) 1.478488315031689)
  ("layers.0.linear1.bias" (8) float32 (0.4703746438026428 0.3369089365005493 -0.21801257133483887 -0.1258423924446106) -0.784065306186676 (-0.4762990474700928 -0.008987069129943848 -0.3765294551849365 -0.38567835092544556) 0.5241999544249905)
  ("layers.0.linear2.weight" (4 8) float32 (-0.01948065310716629 0.05308429151773453 -0.14479081332683563 0.2097906619310379) -0.612057444639504 (0.009826031513512135 -0.030500661581754684 0.07155261933803558 0.22480319440364838) 0.6278425526871828)
  ("layers.0.linear2.bias" (4) float32 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.8695270642638206 (0.3349021077156067 0.22452616691589355 0.3356683552265167 -0.02556956559419632) 0.34184046735108864)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (-0.09582372009754181 0.0079193115234375 -0.2781854271888733 0.23068022727966309) -0.17880726605653763 (-0.07066439837217331 -0.2733672559261322 0.48968565464019775 -0.49485525488853455) 0.7912637236392828)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (0.06571058183908463 -0.1282116323709488 0.43730291724205017 0.17094041407108307) 0.3391603622585535 (-0.4319542348384857 0.027311744168400764 -0.4316822290420532 -0.3371013402938843) -1.5019131128912364)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (-0.3568328022956848 0.2092752307653427 -0.36492082476615906 -0.013360257260501385) -0.44582454627379775 (0.22143851220607758 0.07754228264093399 -0.004558515269309282 -0.12105473130941391) -0.548181588336863)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.44916075468063354 -0.23703861236572266 0.3404526114463806 -0.003241240978240967) -2.2975131273269653 (0.31189101934432983 -0.391254723072052 -0.1057051420211792 -0.20273631811141968) -1.8457030413965874)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.06273317337036133 -0.11417233943939209 -0.0035132169723510742 0.0637965202331543) 0.18554317951202393 (0.16509604454040527 0.3751140236854553 -0.160957932472229 0.0008004307746887207) -1.1400237679262515)
  ("layers.1.linear1.bias" (8) float32 (0.25741177797317505 -0.48354607820510864 0.36149030923843384 -0.41346120834350586) -0.5534732937812805 (0.0068912506103515625 -0.08500838279724121 -0.2633364796638489 0.06608551740646362) 0.023397233928512673)
  ("layers.1.linear2.weight" (4 8) float32 (0.2923599183559418 -0.10335056483745575 -0.2099025547504425 -0.13075776398181915) -1.0815683621913195 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.17884652525086453)
  ("layers.1.linear2.bias" (4) float32 (0.057572171092033386 0.2933165729045868 -0.11852545291185379 0.10414106398820877) 0.33650435507297516 (0.057572171092033386 0.2933165729045868 -0.11852545291185379 0.10414106398820877) 0.16227691212499365)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder 4 #:heads 2 #:layers 2)
 (next-draw 0.3161200284957886 0.23380295932292938)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.query.bias"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.key.bias"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.value.bias"
  "layers.0.multihead-attn.out.weight"
  "layers.0.multihead-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.norm3.weight"
  "layers.0.norm3.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.query.bias"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.key.bias"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.value.bias"
  "layers.1.multihead-attn.out.weight"
  "layers.1.multihead-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.norm3.weight"
  "layers.1.norm3.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.0.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.0.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.0.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.0.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (2048 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -6.312963545322418 (-0.488966703414917 0.2581053376197815 0.17217302322387695 -0.4743461608886719) -4.664830955442337)
  ("layers.0.linear1.bias" (2048) float32 (0.2171574831008911 -0.10683262348175049 0.2034820318222046 0.4540684223175049) 2.749454081058502 (-0.4400923252105713 -0.12826037406921387 0.014356613159179688 -0.20380526781082153) 7.084033781571309)
  ("layers.0.linear2.weight" (4 2048) float32 (-0.008971868082880974 -0.0022722315043210983 0.007599787786602974 0.01001742109656334) 1.8637766912097504 (0.012090492062270641 0.0031876186840236187 -0.015324641019105911 0.020421253517270088) 1.195860622174051)
  ("layers.0.linear2.bias" (4) float32 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.04179427167400718 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.014902929143785054)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.1.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.1.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.1.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.1.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (2048 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -6.312963545322418 (-0.488966703414917 0.2581053376197815 0.17217302322387695 -0.4743461608886719) -4.664830955442337)
  ("layers.1.linear1.bias" (2048) float32 (0.2171574831008911 -0.10683262348175049 0.2034820318222046 0.4540684223175049) 2.749454081058502 (-0.4400923252105713 -0.12826037406921387 0.014356613159179688 -0.20380526781082153) 7.084033781571309)
  ("layers.1.linear2.weight" (4 2048) float32 (-0.008971868082880974 -0.0022722315043210983 0.007599787786602974 0.01001742109656334) 1.8637766912097504 (0.012090492062270641 0.0031876186840236187 -0.015324641019105911 0.020421253517270088) 1.195860622174051)
  ("layers.1.linear2.bias" (4) float32 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.04179427167400718 (0.014979145489633083 0.013727981597185135 0.009519455954432487 0.0035676886327564716) 0.014902929143785054)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t)
 (next-draw -2.67256498336792 -0.031332600861787796)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.query.bias"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.key.bias"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.value.bias"
  "layers.0.multihead-attn.out.weight"
  "layers.0.multihead-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.norm3.weight"
  "layers.0.norm3.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.query.bias"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.key.bias"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.value.bias"
  "layers.1.multihead-attn.out.weight"
  "layers.1.multihead-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.norm3.weight"
  "layers.1.norm3.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.0.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.0.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.0.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.0.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("layers.0.linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("layers.0.linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("layers.0.linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.1.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.1.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.1.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.1.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("layers.1.linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("layers.1.linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("layers.1.linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:norm #t #:bias? #f)
 (next-draw 0.27386975288391113 0.567926287651062)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.out.weight"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.out.weight"
  "layers.0.linear1.weight"
  "layers.0.linear2.weight"
  "layers.0.norm1.weight"
  "layers.0.norm2.weight"
  "layers.0.norm3.weight"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.out.weight"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.out.weight"
  "layers.1.linear1.weight"
  "layers.1.linear2.weight"
  "layers.1.norm1.weight"
  "layers.1.norm2.weight"
  "layers.1.norm3.weight"
  "norm.weight")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("layers.0.self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (-0.5707030296325684 0.5440883040428162 0.4656233787536621 -0.6108586192131042) -0.47050606459379196 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) 0.6278088946434741)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (0.305766761302948 0.12817038595676422 -0.47770196199417114 -0.35261601209640503) -1.1858745198696852 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.5151977611530596)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (-0.3726525902748108 0.5556484460830688 0.4196587800979614 -0.5164032578468323) -0.9379393439739943 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) 0.13110031438048764)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.4530303478240967 (0.09950727224349976 -0.43479132652282715 0.045996248722076416 -0.31280267238616943) -1.2927614431026975)
  ("layers.0.linear1.weight" (8 4) float32 (-0.17491668462753296 -0.4098108410835266 -0.10635757446289063 0.10687822103500366) -1.307018220424652 (0.31189101934432983 -0.391254723072052 -0.1057051420211792 -0.20273631811141968) 2.6400356238229166)
  ("layers.0.linear2.weight" (4 8) float32 (-0.06809978187084198 -0.06941762566566467 -0.31726109981536865 -0.3052713871002197) 0.010007821023464203 (-0.29135677218437195 0.19157083332538605 0.28071364760398865 0.24191001057624817) 0.5928055447722766)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.24209238588809967 0.3674374222755432 -0.4151524603366852 -0.2666654586791992) 0.6932086646556854 (-0.38551169633865356 -0.15503142774105072 -0.23870275914669037 0.5290902853012085) -0.3123244447082515)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) -1.7038679085671902 (-0.44247967004776 -0.3156963586807251 0.3863690197467804 0.35904696583747864) 0.3777946819991022)
  ("layers.1.self-attn.value.weight" (4 4) float32 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) 0.32672044448554516 (0.27708202600479126 0.24627195298671722 -0.3627403676509857 0.18500205874443054) -0.024331170991231166)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (-0.5707030296325684 0.5440883040428162 0.4656233787536621 -0.6108586192131042) -0.47050606459379196 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) 0.6278088946434741)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (0.305766761302948 0.12817038595676422 -0.47770196199417114 -0.35261601209640503) -1.1858745198696852 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.5151977611530596)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (-0.3726525902748108 0.5556484460830688 0.4196587800979614 -0.5164032578468323) -0.9379393439739943 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) 0.13110031438048764)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.2744860053062439 -0.06310868263244629 0.019090771675109863 0.11585235595703125) 1.4530303478240967 (0.09950727224349976 -0.43479132652282715 0.045996248722076416 -0.31280267238616943) -1.2927614431026975)
  ("layers.1.linear1.weight" (8 4) float32 (-0.17491668462753296 -0.4098108410835266 -0.10635757446289063 0.10687822103500366) -1.307018220424652 (0.31189101934432983 -0.391254723072052 -0.1057051420211792 -0.20273631811141968) 2.6400356238229166)
  ("layers.1.linear2.weight" (4 8) float32 (-0.06809978187084198 -0.06941762566566467 -0.31726109981536865 -0.3052713871002197) 0.010007821023464203 (-0.29135677218437195 0.19157083332538605 0.28071364760398865 0.24191001057624817) 0.5928055447722766)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder 4 #:heads 2 #:layers 2 #:ffn-width 8 #:activation (Sequential (Linear 8 8)))
 (next-draw -0.8521193861961365 -1.1940935850143433)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.0.activation"
  "layers.0.activation.0"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3"
  "layers.1.activation"
  "layers.1.activation.0")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.query.bias"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.key.bias"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.value.bias"
  "layers.0.multihead-attn.out.weight"
  "layers.0.multihead-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.norm3.weight"
  "layers.0.norm3.bias"
  "layers.0.activation.0.weight"
  "layers.0.activation.0.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.query.bias"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.key.bias"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.value.bias"
  "layers.1.multihead-attn.out.weight"
  "layers.1.multihead-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.norm3.weight"
  "layers.1.norm3.bias"
  "layers.1.activation.0.weight"
  "layers.1.activation.0.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (-0.11795228719711304 -0.12023486942052841 -0.5495123863220215 -0.5287455916404724) -1.1460511460900307 (0.5529742240905762 0.22177299857139587 -0.5526422262191772 0.38744643330574036) 0.503751455237216)
  ("layers.0.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (-0.07066439837217331 -0.2733672559261322 0.48968565464019775 -0.49485525488853455) 1.1633851677179337 (-0.5046447515487671 0.3318104147911072 0.48621031641960144 0.41900044679641724) 0.04375455759767316)
  ("layers.0.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (-0.4319542348384857 0.027311744168400764 -0.4316822290420532 -0.3371013402938843) -1.7926181545481086 (-0.355581134557724 0.42861995100975037 -0.2201264649629593 0.5165292620658875) -0.28215629920839247)
  ("layers.0.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -0.680010974407196 (-0.1014183759689331 0.27420300245285034 0.2703205347061157 -0.482215940952301) 2.3767961076181354)
  ("layers.0.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.05295538902282715 (0.22425204515457153 -0.3534480333328247 -0.21191257238388062 0.14706134796142578) 1.3025024725866612)
  ("layers.0.linear1.bias" (8) float32 (0.16509604454040527 0.3751140236854553 -0.160957932472229 0.0008004307746887207) 0.1019473671913147 (0.25741177797317505 -0.48354607820510864 0.36149030923843384 -0.41346120834350586) 0.16392434332159062)
  ("layers.0.linear2.weight" (4 8) float32 (0.004872850142419338 -0.060110002756118774 -0.18620701134204865 0.04672951623797417) -1.0456733191385865 (0.31002265214920044 -0.22960153222084045 -0.040220778435468674 0.101290762424469) -0.5109485883492911)
  ("layers.0.linear2.bias" (4) float32 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.23060969077050686 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.27733657470626066)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("layers.0.activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.43838003277778625 0.2289728820323944 -0.6060866117477417 -0.3972441256046295) -1.6926385965198278 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -0.1233128075247813)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.033741481602191925 0.09194469451904297 -0.25078505277633667 0.36336809396743774) 0.6348116640001535 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) 0.07315285157984008)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (-0.5874176025390625 -0.362957239151001 -0.15329509973526 -0.2982948124408722) -1.6949262712150812 (0.017019188031554222 -0.052828699350357056 0.12393277883529663 0.38937056064605713) -1.0470063671291274)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 0.44285327196121216 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -1.0705342764878907)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (-0.11795228719711304 -0.12023486942052841 -0.5495123863220215 -0.5287455916404724) -1.1460511460900307 (0.5529742240905762 0.22177299857139587 -0.5526422262191772 0.38744643330574036) 0.503751455237216)
  ("layers.1.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (-0.07066439837217331 -0.2733672559261322 0.48968565464019775 -0.49485525488853455) 1.1633851677179337 (-0.5046447515487671 0.3318104147911072 0.48621031641960144 0.41900044679641724) 0.04375455759767316)
  ("layers.1.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (-0.4319542348384857 0.027311744168400764 -0.4316822290420532 -0.3371013402938843) -1.7926181545481086 (-0.355581134557724 0.42861995100975037 -0.2201264649629593 0.5165292620658875) -0.28215629920839247)
  ("layers.1.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -0.680010974407196 (-0.1014183759689331 0.27420300245285034 0.2703205347061157 -0.482215940952301) 2.3767961076181354)
  ("layers.1.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.05295538902282715 (0.22425204515457153 -0.3534480333328247 -0.21191257238388062 0.14706134796142578) 1.3025024725866612)
  ("layers.1.linear1.bias" (8) float32 (0.16509604454040527 0.3751140236854553 -0.160957932472229 0.0008004307746887207) 0.1019473671913147 (0.25741177797317505 -0.48354607820510864 0.36149030923843384 -0.41346120834350586) 0.16392434332159062)
  ("layers.1.linear2.weight" (4 8) float32 (0.004872850142419338 -0.060110002756118774 -0.18620701134204865 0.04672951623797417) -1.0456733191385865 (0.31002265214920044 -0.22960153222084045 -0.040220778435468674 0.101290762424469) -0.5109485883492911)
  ("layers.1.linear2.bias" (4) float32 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.23060969077050686 (0.011263618245720863 -0.23789961636066437 -0.28578487038612366 0.2818111777305603) -0.27733657470626066)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.activation.0.weight" (8 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -1.345813523977995 (0.1599733829498291 0.14218516647815704 -0.20942823588848114 0.10681098699569702) 0.5415366540883566)
  ("layers.1.activation.0.bias" (8) float32 (0.19409091770648956 -0.04462457820773125 0.013499214313924313 0.08191998302936554) 0.4016784755513072 (0.21933624148368835 0.33947986364364624 -0.272456556558609 -0.12956660985946655) -0.32309305295028146))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8) #:layers 2 #:norm (LayerNorm 4))
 (next-draw -2.67256498336792 -0.031332600861787796)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3"
  "norm")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.query.bias"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.key.bias"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.value.bias"
  "layers.0.multihead-attn.out.weight"
  "layers.0.multihead-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.norm3.weight"
  "layers.0.norm3.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.query.bias"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.key.bias"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.value.bias"
  "layers.1.multihead-attn.out.weight"
  "layers.1.multihead-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.norm3.weight"
  "layers.1.norm3.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.0.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.0.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.0.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.0.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("layers.0.linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("layers.0.linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("layers.0.linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.1.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.1.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.1.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.1.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("layers.1.linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("layers.1.linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("layers.1.linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("norm.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/nn (TransformerDecoder (lambda () (TransformerDecoderLayer 4 #:heads 2 #:ffn-width 8)) #:layers 2)
 (next-draw 0.813751757144928 -0.08125077188014984)
 (hparams)
 (descendants
  "layers"
  "layers.0"
  "layers.0.self-attn"
  "layers.0.self-attn.query"
  "layers.0.self-attn.key"
  "layers.0.self-attn.value"
  "layers.0.self-attn.out"
  "layers.0.multihead-attn"
  "layers.0.multihead-attn.query"
  "layers.0.multihead-attn.key"
  "layers.0.multihead-attn.value"
  "layers.0.multihead-attn.out"
  "layers.0.linear1"
  "layers.0.dropout"
  "layers.0.linear2"
  "layers.0.norm1"
  "layers.0.norm2"
  "layers.0.norm3"
  "layers.0.dropout1"
  "layers.0.dropout2"
  "layers.0.dropout3"
  "layers.1"
  "layers.1.self-attn"
  "layers.1.self-attn.query"
  "layers.1.self-attn.key"
  "layers.1.self-attn.value"
  "layers.1.self-attn.out"
  "layers.1.multihead-attn"
  "layers.1.multihead-attn.query"
  "layers.1.multihead-attn.key"
  "layers.1.multihead-attn.value"
  "layers.1.multihead-attn.out"
  "layers.1.linear1"
  "layers.1.dropout"
  "layers.1.linear2"
  "layers.1.norm1"
  "layers.1.norm2"
  "layers.1.norm3"
  "layers.1.dropout1"
  "layers.1.dropout2"
  "layers.1.dropout3")
 (parameters
  "layers.0.self-attn.query.weight"
  "layers.0.self-attn.query.bias"
  "layers.0.self-attn.key.weight"
  "layers.0.self-attn.key.bias"
  "layers.0.self-attn.value.weight"
  "layers.0.self-attn.value.bias"
  "layers.0.self-attn.out.weight"
  "layers.0.self-attn.out.bias"
  "layers.0.multihead-attn.query.weight"
  "layers.0.multihead-attn.query.bias"
  "layers.0.multihead-attn.key.weight"
  "layers.0.multihead-attn.key.bias"
  "layers.0.multihead-attn.value.weight"
  "layers.0.multihead-attn.value.bias"
  "layers.0.multihead-attn.out.weight"
  "layers.0.multihead-attn.out.bias"
  "layers.0.linear1.weight"
  "layers.0.linear1.bias"
  "layers.0.linear2.weight"
  "layers.0.linear2.bias"
  "layers.0.norm1.weight"
  "layers.0.norm1.bias"
  "layers.0.norm2.weight"
  "layers.0.norm2.bias"
  "layers.0.norm3.weight"
  "layers.0.norm3.bias"
  "layers.1.self-attn.query.weight"
  "layers.1.self-attn.query.bias"
  "layers.1.self-attn.key.weight"
  "layers.1.self-attn.key.bias"
  "layers.1.self-attn.value.weight"
  "layers.1.self-attn.value.bias"
  "layers.1.self-attn.out.weight"
  "layers.1.self-attn.out.bias"
  "layers.1.multihead-attn.query.weight"
  "layers.1.multihead-attn.query.bias"
  "layers.1.multihead-attn.key.weight"
  "layers.1.multihead-attn.key.bias"
  "layers.1.multihead-attn.value.weight"
  "layers.1.multihead-attn.value.bias"
  "layers.1.multihead-attn.out.weight"
  "layers.1.multihead-attn.out.bias"
  "layers.1.linear1.weight"
  "layers.1.linear1.bias"
  "layers.1.linear2.weight"
  "layers.1.linear2.bias"
  "layers.1.norm1.weight"
  "layers.1.norm1.bias"
  "layers.1.norm2.weight"
  "layers.1.norm2.bias"
  "layers.1.norm3.weight"
  "layers.1.norm3.bias")
 (state
  ("layers.0.self-attn.query.weight" (4 4) float32 (0.22242416441440582 0.508506715297699 -0.12602636218070984 0.45824551582336426) -0.9146781116724014 (-0.3969273567199707 -0.28189516067504883 -0.42782819271087646 -0.5735241770744324) 0.46940422406760285)
  ("layers.0.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.key.weight" (4 4) float32 (-0.35746657848358154 0.5263941884040833 0.27325183153152466 0.2968001067638397) 0.6830560583621264 (-0.271584153175354 -0.02209586091339588 0.39164936542510986 0.6087797284126282) -1.5510240193487097)
  ("layers.0.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.value.weight" (4 4) float32 (0.24303971230983734 0.08272714167833328 0.4105873703956604 -0.3605663478374481) 0.04412559047341347 (0.3361753523349762 -0.07729203999042511 0.023381326347589493 0.14188958704471588) -0.2320140236598231)
  ("layers.0.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.self-attn.out.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("layers.0.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.query.weight" (4 4) float32 (0.23549160361289978 -0.3627103567123413 0.2244904339313507 0.3096817135810852) 0.2421766072511673 (0.5760889649391174 0.41262751817703247 -0.26700979471206665 -0.15412482619285583) -0.28436254633238517)
  ("layers.0.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.key.weight" (4 4) float32 (-0.5833448171615601 -0.01100686751306057 -0.4611525237560272 -0.4723576009273529) -1.1610174216330051 (-0.1524098962545395 0.027631850913167 0.08934580534696579 0.145238995552063) -0.8565834036395754)
  ("layers.0.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.value.weight" (4 4) float32 (0.24031226336956024 0.03668121248483658 -0.29879412055015564 0.28976792097091675) -1.9044528231024742 (-0.39893969893455505 -0.0314265638589859 0.4383673369884491 -0.06295204162597656) 0.347492160103659)
  ("layers.0.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.multihead-attn.out.weight" (4 4) float32 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.9663949608802795 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 2.4332797328485682)
  ("layers.0.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.linear1.weight" (8 4) float32 (0.01389610767364502 -0.043134450912475586 0.10119068622589111 0.3179197311401367) -1.8633784651756287 (-0.07823973894119263 0.006466090679168701 -0.22713744640350342 0.18834960460662842) -0.27824096783941565)
  ("layers.0.linear1.bias" (8) float32 (-0.450029194355011 -0.03374361991882324 0.43970972299575806 -0.20394599437713623) 0.2496875524520874 (0.4515015482902527 0.18107688426971436 -0.4512304663658142 0.316348671913147) -0.8878583075272718)
  ("layers.0.linear2.weight" (4 8) float32 (-0.04079810529947281 -0.15782864391803741 0.2827201187610626 -0.2857047915458679) -0.36328783677890897 (-0.20529484748840332 0.24746382236480713 -0.12709006667137146 0.2982182800769806) 0.3632064177172828)
  ("layers.0.linear2.bias" (4) float32 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.10009378008544445 (0.1278475672006607 0.044769056141376495 -0.002631859853863716 -0.06989098340272903) 0.22232318076653546)
  ("layers.0.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.0.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.0.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.query.weight" (4 4) float32 (0.07644785940647125 0.5484976172447205 0.37459585070610046 -0.3871504068374634) 0.4995921164518222 (0.3152637779712677 -0.5922206044197083 0.44273340702056885 -0.5063844919204712) 0.07572238974842449)
  ("layers.1.self-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.key.weight" (4 4) float32 (0.008440024219453335 -0.10411358624696732 -0.32252001762390137 0.08093789964914322) -0.8396105254068971 (-0.35278865694999695 0.35208725929260254 0.32429632544517517 0.4700092375278473) -1.104821179243145)
  ("layers.1.self-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.value.weight" (4 4) float32 (0.22212164103984833 -0.2045077234506607 -0.1711263507604599 0.18091316521167755) -0.971548855304718 (0.5369750261306763 -0.3976815342903137 -0.06966443359851837 0.17544075846672058) -0.5742155592431482)
  ("layers.1.self-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.self-attn.out.weight" (4 4) float32 (0.06273317337036133 -0.11417233943939209 -0.0035132169723510742 0.0637965202331543) -0.6765483021736145 (-0.43330496549606323 0.24768894910812378 -0.3561403751373291 -0.14193212985992432) -0.4762781573762556)
  ("layers.1.self-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.query.weight" (4 4) float32 (-0.2954501211643219 0.11000968515872955 -0.3181011378765106 0.14109358191490173) -0.1356840282678604 (0.21268166601657867 -0.22344069182872772 0.23244500160217285 0.40781712532043457) -0.0019051926221546056)
  ("layers.1.multihead-attn.query.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.key.weight" (4 4) float32 (-0.3197512626647949 0.0060391114093363285 0.25321540236473083 0.04799643158912659) 0.05369715252891183 (0.28598663210868835 -0.2979067265987396 -0.5074659585952759 -0.5265920162200928) -1.4715450508535284)
  ("layers.1.multihead-attn.key.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.value.weight" (4 4) float32 (0.6109087467193604 0.3887275159358978 -0.42329251766204834 0.23958620429039001) 4.202772796154022 (-0.3685128688812256 0.5505333542823792 0.2958730161190033 0.3338259756565094) 1.2744182462311584)
  ("layers.1.multihead-attn.value.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.multihead-attn.out.weight" (4 4) float32 (0.01592916250228882 -0.3364408612251282 -0.40416085720062256 0.3985412120819092) -0.39513492584228516 (0.1580829620361328 -0.01031428575515747 -0.11245107650756836 -0.3082149028778076) 0.25829319160492203)
  ("layers.1.multihead-attn.out.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.linear1.weight" (8 4) float32 (-0.3133881688117981 0.14344990253448486 -0.17528122663497925 0.3906782865524292) -0.07923686504364014 (0.41123872995376587 0.4093800187110901 0.3579188585281372 0.3860636353492737) -2.627624307246078)
  ("layers.1.linear1.bias" (8) float32 (0.44459325075149536 -0.12803149223327637 0.22000104188919067 0.44546520709991455) 2.2174311876296997 (0.1654093861579895 0.4998381733894348 0.25933146476745605 0.3108241558074951) 0.35985738730868744)
  ("layers.1.linear2.weight" (4 8) float32 (-0.12374091148376465 0.16964463889598846 0.04062559828162193 -0.08443467319011688) 0.6997383460402489 (-0.09597035497426987 -0.06821062415838242 0.0338352769613266 0.32697662711143494) 1.099799005913906)
  ("layers.1.linear2.bias" (4) float32 (0.01892937161028385 -0.21829800307750702 0.01812112145125866 0.16952431201934814) -0.011723197996616364 (0.01892937161028385 -0.21829800307750702 0.01812112145125866 0.16952431201934814) -0.2743863870760387)
  ("layers.1.norm1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layers.1.norm3.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layers.1.norm3.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (BasicBlock 4 4)
 (next-draw 1.1075743436813354 0.6577959060668945)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias")
 (state
  ("conv1.weight" (4 4 3 3) float32 (-0.0012478034477680922 0.08940726518630981 -0.13717418909072876 -0.12265650928020477) -0.5259987013414502 (0.15787437558174133 0.10584264993667603 0.1582355946302414 -0.012053608894348145) 0.703741946764876)
  ("bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (4 4 3 3) float32 (-0.14972025156021118 -0.07901287078857422 0.1134842038154602 -0.0010804136982187629) -1.6756941447092686 (0.027139782905578613 0.138270765542984 -0.055873434990644455 0.049092572182416916) -0.5415903152510643)
  ("bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (BasicBlock 4 8)
 (next-draw -0.8646363019943237 0.256809800863266)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2"
  "shortcut"
  "shortcut.0"
  "shortcut.1")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias"
  "shortcut.0.weight"
  "shortcut.1.weight"
  "shortcut.1.bias")
 (state
  ("conv1.weight" (8 4 3 3) float32 (-0.0012478034477680922 0.08940726518630981 -0.13717418909072876 -0.12265650928020477) -2.201692846050719 (0.027139782905578613 0.138270765542984 -0.055873434990644455 0.049092572182416916) 0.7997170175312998)
  ("bn1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("bn1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (8 8 3 3) float32 (-0.026949748396873474 -0.005240974482148886 -0.07177654653787613 0.03985736146569252) 1.510962446405756 (0.07145697623491287 0.11659681051969528 0.023846013471484184 -0.007852028124034405) 1.18109015416388)
  ("bn2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("bn2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.0.weight" (8 4 1 1) float32 (0.4921749234199524 -0.21367615461349487 -0.04006677865982056 -0.218952476978302) 1.2270287871360779 (0.13141924142837524 0.3517717719078064 -0.21419382095336914 0.23050886392593384) 1.8979434152997645)
  ("shortcut.1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("shortcut.1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("shortcut.1.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.1.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (BasicBlock 4 4 #:stride 2)
 (next-draw 0.3278113901615143 -1.444206953048706)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2"
  "shortcut"
  "shortcut.0"
  "shortcut.1")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias"
  "shortcut.0.weight"
  "shortcut.1.weight"
  "shortcut.1.bias")
 (state
  ("conv1.weight" (4 4 3 3) float32 (-0.0012478034477680922 0.08940726518630981 -0.13717418909072876 -0.12265650928020477) -0.5259987013414502 (0.15787437558174133 0.10584264993667603 0.1582355946302414 -0.012053608894348145) 0.703741946764876)
  ("bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (4 4 3 3) float32 (-0.14972025156021118 -0.07901287078857422 0.1134842038154602 -0.0010804136982187629) -1.6756941447092686 (0.027139782905578613 0.138270765542984 -0.055873434990644455 0.049092572182416916) -0.5415903152510643)
  ("bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.0.weight" (4 4 1 1) float32 (-0.11433809995651245 -0.022235572338104248 -0.3045220971107483 0.16910046339035034) -0.8305638432502747 (-0.24123400449752808 0.08982253074645996 -0.25972849130630493 0.11520242691040039) -0.7425052659709306)
  ("shortcut.1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("shortcut.1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("shortcut.1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (Bottleneck 4 4)
 (next-draw 1.1075743436813354 0.6577959060668945)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2"
  "conv3"
  "bn3"
  "shortcut"
  "shortcut.0"
  "shortcut.1")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias"
  "conv3.weight"
  "bn3.weight"
  "bn3.bias"
  "shortcut.0.weight"
  "shortcut.1.weight"
  "shortcut.1.bias")
 (state
  ("conv1.weight" (4 4 1 1) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (4 4 3 3) float32 (0.06588920205831528 0.10000380128622055 -0.11299018561840057 -0.07257714122533798) -0.843558382592164 (0.10396367311477661 -0.13041824102401733 -0.035235047340393066 -0.06757877767086029) -0.18025169067427588)
  ("bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv3.weight" (16 4 1 1) float32 (-0.09630763530731201 -0.09817135334014893 -0.4486749768257141 -0.43171894550323486) -1.300819218158722 (-0.035903096199035645 0.49461936950683594 0.1806185245513916 0.014156520366668701) -0.08774174745986724)
  ("bn3.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.0.weight" (16 4 1 1) float32 (-0.43330496549606323 0.24768894910812378 -0.3561403751373291 -0.14193212985992432) -1.4287499785423279 (0.08141934871673584 0.41481226682662964 -0.16762030124664307 0.14727771282196045) -0.5517520679449841)
  ("shortcut.1.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("shortcut.1.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn3.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn3.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("shortcut.1.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.1.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (Bottleneck 16 4)
 (next-draw 0.3338044583797455 1.6443167924880981)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2"
  "conv3"
  "bn3")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias"
  "conv3.weight"
  "bn3.weight"
  "bn3.bias")
 (state
  ("conv1.weight" (4 16 1 1) float32 (-0.0018717050552368164 0.13411089777946472 -0.20576128363609314 -0.18398475646972656) -0.951633870601654 (0.1131182610988617 0.10054010152816772 -0.14808812737464905 0.07552677392959595) 0.3829242759206516)
  ("bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (4 4 3 3) float32 (0.0914953351020813 -0.02103622816503048 0.0063635907135903835 0.03861745446920395) -1.1405849683796987 (-0.09677692502737045 0.11665557324886322 -0.05991083383560181 0.14058145880699158) 0.8519826673746176)
  ("bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv3.weight" (16 4 1 1) float32 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.5388224124908447 (0.41101735830307007 0.1359460949897766 -0.23657268285751343 -0.23503869771957397) 0.806737638561185)
  ("bn3.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn3.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn3.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (Bottleneck 16 4 #:stride 2)
 (next-draw 3.15012264251709 -0.2164987325668335)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "conv2"
  "bn2"
  "conv3"
  "bn3"
  "shortcut"
  "shortcut.0"
  "shortcut.1")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "conv2.weight"
  "bn2.weight"
  "bn2.bias"
  "conv3.weight"
  "bn3.weight"
  "bn3.bias"
  "shortcut.0.weight"
  "shortcut.1.weight"
  "shortcut.1.bias")
 (state
  ("conv1.weight" (4 16 1 1) float32 (-0.0018717050552368164 0.13411089777946472 -0.20576128363609314 -0.18398475646972656) -0.951633870601654 (0.1131182610988617 0.10054010152816772 -0.14808812737464905 0.07552677392959595) 0.3829242759206516)
  ("bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (4 4 3 3) float32 (0.0914953351020813 -0.02103622816503048 0.0063635907135903835 0.03861745446920395) -1.1405849683796987 (-0.09677692502737045 0.11665557324886322 -0.05991083383560181 0.14058145880699158) 0.8519826673746176)
  ("bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv3.weight" (16 4 1 1) float32 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.5388224124908447 (0.41101735830307007 0.1359460949897766 -0.23657268285751343 -0.23503869771957397) 0.806737638561185)
  ("bn3.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.0.weight" (16 16 1 1) float32 (-0.23636725544929504 0.0540120005607605 -0.1402956247329712 -0.22289395332336426) 2.0221810936927795 (-0.14700719714164734 -0.1268976330757141 0.22975271940231323 -0.06727102398872375) -1.9510771570294874)
  ("shortcut.1.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("shortcut.1.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn3.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn3.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("shortcut.1.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("shortcut.1.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (ResNet)
 (next-draw 0.4995686411857605 1.2321138381958008)
 (hparams)
 (descendants
  "stem"
  "bn"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer1.1"
  "layer1.1.conv1"
  "layer1.1.bn1"
  "layer1.1.conv2"
  "layer1.1.bn2"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer2.1"
  "layer2.1.conv1"
  "layer2.1.bn1"
  "layer2.1.conv2"
  "layer2.1.bn2"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer3.1"
  "layer3.1.conv1"
  "layer3.1.bn1"
  "layer3.1.conv2"
  "layer3.1.bn2"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "layer4.1"
  "layer4.1.conv1"
  "layer4.1.bn1"
  "layer4.1.conv2"
  "layer4.1.bn2"
  "fc")
 (parameters
  "stem.weight"
  "bn.weight"
  "bn.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer1.1.conv1.weight"
  "layer1.1.bn1.weight"
  "layer1.1.bn1.bias"
  "layer1.1.conv2.weight"
  "layer1.1.bn2.weight"
  "layer1.1.bn2.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer2.1.conv1.weight"
  "layer2.1.bn1.weight"
  "layer2.1.bn1.bias"
  "layer2.1.conv2.weight"
  "layer2.1.bn2.weight"
  "layer2.1.bn2.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer3.1.conv1.weight"
  "layer3.1.bn1.weight"
  "layer3.1.bn1.bias"
  "layer3.1.conv2.weight"
  "layer3.1.bn2.weight"
  "layer3.1.bn2.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "layer4.1.conv1.weight"
  "layer4.1.bn1.weight"
  "layer4.1.bn1.bias"
  "layer4.1.conv2.weight"
  "layer4.1.bn2.weight"
  "layer4.1.bn2.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("stem.weight" (64 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -1.9938678685066407 (-0.03609051927924156 0.038067735731601715 0.17149166762828827 -0.11498607695102692) 2.633845021493885)
  ("bn.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 3 3) float32 (0.012874464504420757 -0.033487677574157715 0.006542310118675232 0.03432547673583031) 5.221302464517294 (0.03805440664291382 -0.037819117307662964 0.04019243270158768 -0.028725340962409973) -0.8705876395579001)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.005959381815046072 0.009537751786410809 0.01770392619073391 0.02346082031726837) -3.0452019121217972 (-0.0018626004457473755 -0.020615678280591965 0.03568077087402344 -0.0007903774967417121) 1.3895222057387964)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv1.weight" (64 64 3 3) float32 (0.018051981925964355 0.03646901249885559 0.03473255783319473 0.0019213359337300062) 2.570454004526596 (0.040766503661870956 0.026630546897649765 0.020319819450378418 0.01905473694205284) 5.37365572135183)
  ("layer1.1.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv2.weight" (64 64 3 3) float32 (-0.0264724250882864 -0.008037522435188293 0.012715558521449566 -0.016057878732681274) 2.5836954872452225 (0.02377358078956604 0.002363676903769374 0.030038487166166306 0.029571380466222763) -2.589465979308359)
  ("layer1.1.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 64 3 3) float32 (-0.025887276977300644 -0.008788268081843853 -0.021251007914543152 0.03610590845346451) 6.705223278973335 (-0.00216568517498672 0.009086444973945618 0.02460312843322754 -0.01041447650641203) -2.8136503421960732)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (0.015357166528701782 0.028034387156367302 -0.022435445338487625 0.0002088130422635004) -2.837651349048052 (0.027367055416107178 0.007666810415685177 -0.02274055778980255 -0.016030089929699898) -2.8537141071722143)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (128 64 1 1) float32 (0.006887882947921753 0.10524056851863861 0.05996474623680115 0.12370043992996216) 10.513022169470787 (0.015778526663780212 0.0021856725215911865 0.08870275318622589 0.09420241415500641) 4.935375060182873)
  ("layer2.0.shortcut.1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv1.weight" (128 128 3 3) float32 (0.010377390310168266 0.0018843013094738126 0.012816761620342731 7.58924288675189e-5) 3.397373895179756 (-0.027095921337604523 0.018699215725064278 0.008730491623282433 0.01690981350839138) 2.5306480527581523)
  ("layer2.1.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv2.weight" (128 128 3 3) float32 (0.0008630023803561926 -0.01910639926791191 -0.017492560669779778 0.009333177469670773) 6.383213975665644 (0.018617084249854088 -0.017428958788514137 -0.009789332747459412 0.02232002280652523) 6.856242761007181)
  ("layer2.1.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 128 3 3) float32 (-0.015509042888879776 -0.015768200159072876 0.029267432168126106 0.020463207736611366) -1.671720750898686 (-0.005743017420172691 -0.018931206315755844 0.011225668713450432 -0.019585194066166878) 3.3681587776056032)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (0.014169417321681976 -0.0016553699970245361 0.009275379590690136 -0.018044259399175644) -14.243113499556067 (-0.0012580578913912177 0.016601916402578354 -0.018971458077430725 -0.017421338707208633) -5.813007084304877)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (256 128 1 1) float32 (0.02814335748553276 -0.029669705778360367 -0.03752776235342026 -0.02102593518793583) 6.534530734081386 (0.06199478730559349 -0.05769991874694824 0.052534084767103195 -0.03210962936282158) -8.948063258999284)
  ("layer3.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv1.weight" (256 256 3 3) float32 (0.009204688481986523 -0.00032017132616601884 -0.016600992530584335 0.015519845299422741) 11.748722778970812 (-0.0025671995244920254 0.019372237846255302 -0.017597805708646774 0.01981753669679165) 0.8033001070185385)
  ("layer3.1.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv2.weight" (256 256 3 3) float32 (-0.011178935877978802 0.0009336173534393311 -0.010870921425521374 0.006500132381916046) 0.3961409922081849 (-0.017140677198767662 -0.016716718673706055 0.004410895518958569 -0.015960346907377243) 2.0801067275018426)
  ("layer3.1.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 256 3 3) float32 (-0.012060943059623241 -0.014619718305766582 -0.017100155353546143 -0.00943475030362606) -0.25112523147389076 (0.00237727421335876 -0.020218221470713615 -0.004988720174878836 -0.02051907777786255) -6.139643407120366)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (0.001293873181566596 0.0007026582024991512 0.004671131726354361 -0.006527772638946772) 4.453332347433942 (-0.005834103561937809 0.007418820168823004 -0.011246572248637676 0.001474842894822359) -4.836637604024237)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (512 256 1 1) float32 (-0.028417512774467468 -0.03447840362787247 -0.02802126854658127 -0.005488574504852295) 0.2803604081273079 (-0.008530162274837494 0.04816731810569763 -0.058469802141189575 0.05426420271396637) -17.02792437055423)
  ("layer4.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv1.weight" (512 512 3 3) float32 (-0.002273443154990673 0.009931058622896671 -0.004875830374658108 -0.011370733380317688) -13.370361837986078 (-0.012035445310175419 -0.004034104757010937 -0.013364303857088089 -0.0004244169977027923) 1.008550341422482)
  ("layer4.1.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv2.weight" (512 512 3 3) float32 (0.014014419168233871 -0.0009995248401537538 -0.012832971289753914 0.00753331184387207) -2.8044672977015095 (-0.013017735444009304 0.005936174653470516 -0.007425458170473576 -0.010174103081226349) 33.94748720449723)
  ("layer4.1.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (10 512) float32 (0.0010148012079298496 -0.03527168929576874 0.019559793174266815 0.027835017070174217) -2.222529209946817 (-0.01199647318571806 -0.03219478577375412 0.026426853612065315 0.02306867204606533) 1.3872473294540273)
  ("fc.bias" (10) float32 (-0.015743063762784004 0.002786307130008936 0.03902978450059891 -0.010478897020220757) 0.11752988211810589 (0.018643220886588097 0.035651642829179764 0.042590800672769547 0.019653653725981712) 0.0015330026070599773)
  ("bn.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (ResNet #:base 4 #:classes 3 #:blocks (quote (1 2 1 1)))
 (next-draw -0.7298076748847961 0.30522623658180237)
 (hparams)
 (descendants
  "stem"
  "bn"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer2.1"
  "layer2.1.conv1"
  "layer2.1.bn1"
  "layer2.1.conv2"
  "layer2.1.bn2"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "fc")
 (parameters
  "stem.weight"
  "bn.weight"
  "bn.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer2.1.conv1.weight"
  "layer2.1.bn1.weight"
  "layer2.1.bn1.bias"
  "layer2.1.conv2.weight"
  "layer2.1.bn2.weight"
  "layer2.1.bn2.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("stem.weight" (4 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -0.7475195649312809 (-0.1833275854587555 -0.003459124593064189 -0.1449262499809265 -0.1484476625919342) 0.6629303423480458)
  ("bn.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (4 4 3 3) float32 (-0.009183268062770367 0.0250241756439209 -0.06825505197048187 0.09889626502990723) -1.2030952655768488 (0.0022970836143940687 -0.02833612821996212 -0.08777882903814316 0.02202850580215454) 1.7142897566524513)
  ("layer1.0.bn1.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layer1.0.bn1.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (4 4 3 3) float32 (0.1378197968006134 -0.048719923943281174 -0.09894901514053345 -0.06163980811834335) 1.1019899798557162 (-0.09395164251327515 -0.0935194343328476 -0.12824681401252747 0.11188839375972748) 1.1215409159086203)
  ("layer1.0.bn2.weight" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layer1.0.bn2.bias" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (8 4 3 3) float32 (0.11848853528499603 -0.01896878145635128 -0.0964476689696312 0.1288175880908966) 0.036576597893144935 (0.14610561728477478 -0.1109686940908432 -0.018034975975751877 -0.008951823227107525) -0.8007237922630676)
  ("layer2.0.bn1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.bn1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (8 8 3 3) float32 (0.05258634313941002 0.08057200163602829 -0.018679847940802574 -0.09763737767934799) -1.4648851546699007 (0.09134235233068466 -0.11625238507986069 0.07248032838106155 0.09646602720022202) 0.725389929822002)
  ("layer2.0.bn2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.bn2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (8 4 1 1) float32 (-0.465182363986969 0.052313148975372314 0.4268365502357483 -0.36365407705307007) 2.520843267440796 (-0.13419216871261597 -0.34732067584991455 0.33901989459991455 0.3385777473449707) -0.512839551158309)
  ("layer2.0.shortcut.1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.shortcut.1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv1.weight" (8 8 3 3) float32 (-0.03695421665906906 -0.02356080524623394 -0.08695998787879944 -0.09841673821210861) 1.1128066935561947 (-0.055050723254680634 -0.06244439259171486 0.007456241175532341 0.036698583513498306) -0.14632073052826577)
  ("layer2.1.bn1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.1.bn1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv2.weight" (8 8 3 3) float32 (0.05911732092499733 0.04793039336800575 0.10034899413585663 -0.02952643856406212) -0.5983160920150112 (0.0348319411277771 0.04770363122224808 -0.010504793375730515 -0.07612314075231552) 0.05064706343232295)
  ("layer2.1.bn2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.1.bn2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (16 8 3 3) float32 (-0.08891867846250534 0.11345747858285904 -0.031684961169958115 -0.015929793938994408) -3.8864536222790775 (0.04075510427355766 -0.003219232428818941 0.03463844209909439 -0.04794691503047943) 4.011249730274886)
  ("layer3.0.bn1.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.bn1.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (16 16 3 3) float32 (-0.057320497930049896 0.01061292551457882 -0.053189896047115326 -0.05165915936231613) -0.17114924947964028 (0.07240761816501617 -0.048575691878795624 -0.0650409385561943 0.022227060049772263) -0.8659918314501542)
  ("layer3.0.bn2.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.bn2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (16 8 1 1) float32 (-0.0041193487122654915 -0.004625026602298021 0.22212228178977966 -0.3025197982788086) 1.150545840151608 (0.23986230790615082 0.0511174239218235 0.31356334686279297 0.1499839425086975) 4.429196562440148)
  ("layer3.0.shortcut.1.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.shortcut.1.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (32 16 3 3) float32 (0.029797296971082687 0.028079818934202194 0.07740553468465805 -0.052131325006484985) 2.7635478620813956 (0.020625382661819458 0.07335709780454636 0.019662033766508102 -0.04219917580485344) 3.2686719336073935)
  ("layer4.0.bn1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.bn1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (32 32 3 3) float32 (-0.01261206530034542 -0.05791299417614937 -0.0015774511266499758 -0.053722333163022995) 4.360902787714622 (-0.029544491320848465 0.0483982115983963 -0.005905391648411751 -0.013634821400046349) -1.0953265722981582)
  ("layer4.0.bn2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.bn2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (32 16 1 1) float32 (0.23302710056304932 -0.040736883878707886 0.17961564660072327 0.04500192403793335) 1.2113385796546936 (0.07715705037117004 -0.050208091735839844 -0.06921342015266418 0.1778794229030609) -4.629238402191625)
  ("layer4.0.shortcut.1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.shortcut.1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (3 32) float32 (-0.07230588793754578 0.09913825988769531 0.09073740243911743 -0.07919643819332123) 0.9277500846073963 (0.010303555987775326 -0.03781908378005028 -0.02616029605269432 0.15999506413936615) -0.658179440161275)
  ("fc.bias" (3) float32 (0.10970240831375122 -0.004966816399246454 -0.14010554552078247) -0.035369953606277704 (0.10970240831375122 -0.004966816399246454 -0.14010554552078247) 0.16532330551159996)
  ("bn.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("bn.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (4) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (4) float32 (1.0 1.0 1.0 1.0) 4.0 (1.0 1.0 1.0 1.0) 0.134162972720552)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn1.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn1.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn2.running-mean" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn2.running-var" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("layer2.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (ImageNetResNet (quote (1 1 1 1)))
 (next-draw 1.246541142463684 -1.0046677589416504)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "maxpool"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "fc")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 3 7 7) float32 (-0.0006175025482662022 0.044245123863220215 -0.06788361817598343 -0.0606992281973362) 1.4718326107813482 (0.014232851564884186 0.0014268120285123587 -0.02385457046329975 0.05271417275071144) 4.0544560563798875)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 3 3) float32 (0.0310438871383667 0.03238074481487274 -0.036994464695453644 0.002959837671369314) 2.6936686248877777 (0.007802645675837994 -0.005528882145881653 -0.03989362344145775 0.01903742551803589) 5.70485621363207)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.0038746497593820095 -0.006788904778659344 0.0011775990715250373 0.03823978826403618) -1.9114737067560554 (-0.029410576447844505 -0.023256352171301842 0.019386282190680504 -0.035849615931510925) 4.357525726095806)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 64 3 3) float32 (-0.008757869713008404 0.02703806385397911 0.023943360894918442 -0.022417565807700157) 6.1601931197086515 (-0.004571383353322744 0.00826648436486721 0.041657984256744385 -0.012670546770095825) -0.14479398730101511)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (-0.0014499955577775836 0.025001296773552895 0.024323679506778717 -0.015513327904045582) -1.82756874071233 (-0.01529545709490776 -0.009679972194135189 0.00407314533367753 0.025706535205245018) -6.523993671605378)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (128 64 1 1) float32 (0.07245801389217377 -0.0443730503320694 -0.016403555870056152 -0.03630644083023071) -2.8633695542812347 (-0.11233490705490112 -0.09436629712581635 -0.04976804554462433 0.05245859920978546) -0.9426413848497521)
  ("layer2.0.shortcut.1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 128 3 3) float32 (-0.011038916185498238 0.024217624217271805 0.019918937236070633 0.0015023911837488413) 8.524660809922699 (-0.009783794172108173 -0.010801713913679123 -0.014975916594266891 -0.0012955027632415295) -2.2605606229740522)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (0.015126794576644897 -0.009190117940306664 -0.01651190035045147 0.014865098521113396) -5.115998453737582 (0.010371136479079723 0.006357356905937195 0.00991097092628479 -0.018768619745969772) 2.4794091276278474)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (256 128 1 1) float32 (0.00742094311863184 -0.06193522363901138 -0.012273088097572327 -0.008893954567611217) -14.564353986862216 (0.021556425839662552 0.07484173774719238 0.06888996809720993 -0.08381837606430054) 1.0592989388702092)
  ("layer3.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 256 3 3) float32 (0.01979616843163967 -0.009773175232112408 0.006780137773603201 -0.005737049039453268) 11.163482600983787 (0.014373893849551678 -0.001955784857273102 -0.016474341973662376 -0.017075415700674057) 2.7378462276262274)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (0.009536144323647022 0.014676923863589764 0.007310360204428434 -0.005809950176626444) 4.378182203556593 (0.008377673104405403 -0.009492755867540836 0.002288480754941702 -0.014119435101747513) 6.391641479217183)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (512 256 1 1) float32 (-0.03255729377269745 -0.03466780483722687 0.0562063604593277 -0.03122366964817047) 23.22204451262951 (-0.016069330275058746 -0.05023842304944992 -0.024027861654758453 0.04083551466464996) 5.555676690047456)
  ("layer4.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (1000 512) float32 (0.042844630777835846 0.033001672476530075 -0.0017892443574965 -0.028164071962237358) -2.153171863420937 (0.0437326543033123 0.03571067005395889 -0.022342776879668236 -0.013079442083835602) -6.387614642329281)
  ("fc.bias" (1000) float32 (-0.014585538767278194 0.01833481155335903 -0.01871829479932785 0.03172572702169418) -0.5635412567498861 (0.037764061242341995 0.029414374381303787 -0.03398486226797104 0.019714420661330223) -0.42736365487791195)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (ImageNetResNet (quote (1 1 1 1)) #:block (quote bottleneck) #:classes 3)
 (next-draw -0.0573500320315361 -0.8432105183601379)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "maxpool"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer1.0.conv3"
  "layer1.0.bn3"
  "layer1.0.shortcut"
  "layer1.0.shortcut.0"
  "layer1.0.shortcut.1"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.conv3"
  "layer2.0.bn3"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.conv3"
  "layer3.0.bn3"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.conv3"
  "layer4.0.bn3"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "fc")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer1.0.conv3.weight"
  "layer1.0.bn3.weight"
  "layer1.0.bn3.bias"
  "layer1.0.shortcut.0.weight"
  "layer1.0.shortcut.1.weight"
  "layer1.0.shortcut.1.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.conv3.weight"
  "layer2.0.bn3.weight"
  "layer2.0.bn3.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.conv3.weight"
  "layer3.0.bn3.weight"
  "layer3.0.bn3.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.conv3.weight"
  "layer4.0.bn3.weight"
  "layer4.0.bn3.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 3 7 7) float32 (-0.0006175025482662022 0.044245123863220215 -0.06788361817598343 -0.0606992281973362) 1.4718326107813482 (0.014232851564884186 0.0014268120285123587 -0.02385457046329975 0.05271417275071144) 4.0544560563798875)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 1 1) float32 (0.0931316614151001 0.09714223444461823 -0.11098338663578033 0.008879512548446655) 3.5543484687805176 (0.015272438526153564 -0.084792360663414 0.11809879541397095 -0.022559553384780884) 0.772435432033542)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.024278219789266586 -0.011674677953124046 -0.012378072366118431 0.04142928868532181) -0.3505250124940176 (-0.008536851033568382 -0.011725212447345257 -0.03164773806929588 -0.0022396992426365614) 6.608850791108072)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv3.weight" (256 64 1 1) float32 (-0.055844515562057495 -0.0575595498085022 -0.10065868496894836 -0.02286490797996521) 0.8649754524230957 (-0.0710286945104599 0.09835667908191681 -0.03921709954738617 0.08192363381385803) 9.090719750501236)
  ("layer1.0.bn3.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.bn3.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.shortcut.0.weight" (256 64 1 1) float32 (0.00262238085269928 0.061986714601516724 -0.12247060239315033 -0.05858518183231354) -1.021165132522583 (-0.08823172748088837 -0.06976905465126038 0.05815884470939636 -0.10754884779453278) -4.809554277760455)
  ("layer1.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 256 1 1) float32 (-0.013136804103851318 0.04055709391832352 0.03591503947973251 -0.03362634778022766) 3.392841398715973 (-0.04218176007270813 -0.031815700232982635 -0.04995010048151016 -0.01579197496175766) 1.3475911439995123)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (-0.013422173447906971 -0.00416372949257493 0.0034557150211185217 -0.015378914773464203) -0.2938826319270049 (0.02314881980419159 -0.016715774312615395 0.028588568791747093 0.012577978894114494) -2.9591045766969106)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv3.weight" (512 128 1 1) float32 (0.05303078517317772 -0.03483022749423981 0.08040431886911392 -0.0699058249592781) -0.7185733564527084 (-0.010877964086830616 0.08093772828578949 0.03519982472062111 0.06702561676502228) -0.27355227577323127)
  ("layer2.0.bn3.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.bn3.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (512 256 1 1) float32 (-0.0006668120622634888 -0.03521517664194107 0.01960783451795578 0.06061173975467682) 22.514205031096935 (0.04026062786579132 -0.02435162663459778 -0.05312421917915344 -0.02553504705429077) 8.148319128717574)
  ("layer2.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 512 1 1) float32 (-0.008946342393755913 -0.006319208536297083 0.04140014946460724 -0.04051157087087631) 0.27065905809869406 (0.010319170542061329 0.011956354603171349 -0.012993525713682175 -0.011669551022350788) 3.094131986936557)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (0.014181673526763916 -0.005654504057019949 -0.01651131920516491 -0.015815015882253647) -7.553450748909434 (0.0029556876979768276 -0.001708944677375257 -0.01611320674419403 -0.003767994698137045) -2.9347336641974335)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv3.weight" (1024 256 1 1) float32 (-0.006579674780368805 -0.05442515015602112 -0.049585990607738495 -0.032501935958862305) -2.563007317483425 (-0.020447812974452972 0.039316534996032715 -0.02263542264699936 -0.004262857139110565) -25.11851136245528)
  ("layer3.0.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (1024 512 1 1) float32 (0.042559023946523666 -0.030222151428461075 -0.026974257081747055 -0.012462764978408813) 10.423634447331512 (-0.010923156514763832 0.027927059680223465 -0.017666183412075043 0.027262462303042412) 4.144921454322307)
  ("layer3.0.shortcut.1.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.shortcut.1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 1024 1 1) float32 (0.005227379500865936 -0.010177649557590485 0.02168295532464981 0.01510273665189743) 10.183771587908268 (0.0020379386842250824 0.029306355863809586 0.002449188381433487 0.025953661650419235) 6.748309119962048)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (-0.007653556764125824 -0.00621501449495554 0.01082431711256504 0.01401743944734335) 5.232018736263743 (0.0005409267032518983 0.002004089765250683 0.00973246805369854 -0.006539566442370415) 4.8827109005960265)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv3.weight" (2048 512 1 1) float32 (-0.03911631926894188 0.01980498805642128 -0.02505355142056942 -0.002540432848036289) -1.9233799932243194 (-0.0033204550854861736 0.02746860682964325 0.04263269156217575 -0.035590969026088715) -6.228953295436264)
  ("layer4.0.bn3.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.bn3.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (2048 1024 1 1) float32 (-0.02785947173833847 0.0019638799130916595 0.0033821910619735718 -0.00475914403796196) -24.270463652908802 (-0.027631722390651703 0.02213888242840767 0.015469655394554138 0.029516596347093582) -13.322978721434716)
  ("layer4.0.shortcut.1.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.shortcut.1.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (3 2048) float32 (0.009818985126912594 -0.01829957216978073 -0.020031461492180824 -0.00892932340502739) 0.4436794782700957 (0.011931279674172401 -0.009773371741175652 -0.006494376342743635 0.007258801255375147) 0.3624632986100487)
  ("fc.bias" (3) float32 (0.01126777846366167 -0.014789964072406292 0.010352333076298237) 0.006830147467553616 (0.01126777846366167 -0.014789964072406292 0.010352333076298237) -0.0010313638889502498)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn3.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn3.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn3.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn3.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn3.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn3.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (resnet18)
 (next-draw 0.6134052276611328 2.4181277751922607)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "maxpool"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer1.1"
  "layer1.1.conv1"
  "layer1.1.bn1"
  "layer1.1.conv2"
  "layer1.1.bn2"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer2.1"
  "layer2.1.conv1"
  "layer2.1.bn1"
  "layer2.1.conv2"
  "layer2.1.bn2"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer3.1"
  "layer3.1.conv1"
  "layer3.1.bn1"
  "layer3.1.conv2"
  "layer3.1.bn2"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "layer4.1"
  "layer4.1.conv1"
  "layer4.1.bn1"
  "layer4.1.conv2"
  "layer4.1.bn2"
  "fc")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer1.1.conv1.weight"
  "layer1.1.bn1.weight"
  "layer1.1.bn1.bias"
  "layer1.1.conv2.weight"
  "layer1.1.bn2.weight"
  "layer1.1.bn2.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer2.1.conv1.weight"
  "layer2.1.bn1.weight"
  "layer2.1.bn1.bias"
  "layer2.1.conv2.weight"
  "layer2.1.bn2.weight"
  "layer2.1.bn2.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer3.1.conv1.weight"
  "layer3.1.bn1.weight"
  "layer3.1.bn1.bias"
  "layer3.1.conv2.weight"
  "layer3.1.bn2.weight"
  "layer3.1.bn2.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "layer4.1.conv1.weight"
  "layer4.1.bn1.weight"
  "layer4.1.bn1.bias"
  "layer4.1.conv2.weight"
  "layer4.1.bn2.weight"
  "layer4.1.bn2.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 3 7 7) float32 (-0.0006175025482662022 0.044245123863220215 -0.06788361817598343 -0.0606992281973362) 1.4718326107813482 (0.014232851564884186 0.0014268120285123587 -0.02385457046329975 0.05271417275071144) 4.0544560563798875)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 3 3) float32 (0.0310438871383667 0.03238074481487274 -0.036994464695453644 0.002959837671369314) 2.6936686248877777 (0.007802645675837994 -0.005528882145881653 -0.03989362344145775 0.01903742551803589) 5.70485621363207)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.0038746497593820095 -0.006788904778659344 0.0011775990715250373 0.03823978826403618) -1.9114737067560554 (-0.029410576447844505 -0.023256352171301842 0.019386282190680504 -0.035849615931510925) 4.357525726095806)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv1.weight" (64 64 3 3) float32 (-0.008757869713008404 0.02703806385397911 0.023943360894918442 -0.022417565807700157) 3.948390077522731 (0.0055208755657076836 0.0278441421687603 -0.033442433923482895 0.013130083680152893) 1.0455524719519342)
  ("layer1.1.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv2.weight" (64 64 3 3) float32 (0.004701877944171429 -0.022822409868240356 -0.029010966420173645 0.02536376379430294) 2.2118030421859203 (-0.004571383353322744 0.00826648436486721 0.041657984256744385 -0.012670546770095825) -0.08268750772141276)
  ("layer1.1.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 64 3 3) float32 (-0.0020506035070866346 0.03535717353224754 0.0343988798558712 -0.02193915843963623) 6.135613630522812 (0.027625983580946922 -0.01626013219356537 -0.0389188677072525 0.03336372971534729) -5.292412819570509)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (-0.002305671339854598 -0.027757935225963593 -0.008527146652340889 -0.018927641212940216) -1.403716416201938 (-0.00850613322108984 0.018813354894518852 0.012424406595528126 -0.014654136262834072) -0.29090888142043925)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (128 64 1 1) float32 (-0.0638861358165741 -0.0029115676879882813 -0.016699478030204773 -0.04382005333900452) 5.083072230219841 (-0.08909362554550171 -0.023681432008743286 -0.04596078395843506 -0.08932334184646606) 5.234988690705743)
  ("layer2.0.shortcut.1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv1.weight" (128 128 3 3) float32 (0.018412521108984947 0.01617121882736683 -0.018737122416496277 -0.003948917146772146) 3.8752020454049063 (0.02078593708574772 -0.026454344391822815 0.007750847842544317 0.02836887538433075) 0.4812751353268987)
  ("layer2.1.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv2.weight" (128 128 3 3) float32 (-0.027073843404650688 0.012188787572085857 0.029322121292352676 -0.029452074319124222) 5.954910721621577 (0.01904168352484703 0.024085385724902153 -0.02913779579102993 0.01946248672902584) -2.084089790708597)
  ("layer2.1.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 128 3 3) float32 (-0.00524686137214303 -0.011766726151108742 0.010564301162958145 0.009716857224702835) -1.5225212301170643 (-0.022157564759254456 -0.014532472006976604 -0.009662291035056114 -0.010568996891379356) 3.6784692237703807)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (-0.013759985566139221 0.009565114974975586 0.01645956188440323 -0.005235595162957907) -14.367813804949229 (0.018184643238782883 0.014335423707962036 0.02023278921842575 -0.016652420163154602) -2.676396329690597)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (256 128 1 1) float32 (-0.04808467626571655 -0.03005855157971382 0.08706077188253403 -0.05190158635377884) 8.156207130137489 (0.009796676225960255 0.011474395170807838 -0.0120520805940032 -0.06359616667032242) -5.063810184807075)
  ("layer3.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv1.weight" (256 256 3 3) float32 (-0.011352844536304474 0.01693713292479515 0.010064336471259594 0.015741251409053802) 9.842568293904531 (0.020243344828486443 -0.004196830093860626 -0.020744239911437035 0.0019579455256462097) 2.2888764063700373)
  ("layer3.1.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv2.weight" (256 256 3 3) float32 (-0.00555002223700285 0.011014710180461407 -0.013112282380461693 -0.005951536353677511) 1.7463073707509658 (-0.019206665456295013 -0.013628795742988586 0.019837019965052605 -0.010119510814547539) -2.2404408551474893)
  ("layer3.1.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 256 3 3) float32 (-0.009622293524444103 -0.009405831806361675 0.019585726782679558 -0.0003342553973197937) 1.0295544847467841 (0.01750449649989605 -0.009519818238914013 8.684894055477343e-6 -0.003564904211089015) 3.8943895299412246)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (0.007890877313911915 -0.009417765773832798 0.0015528005314990878 -0.003221789374947548) 2.7277035909331593 (-0.005336785223335028 -0.00795368105173111 -0.013246369548141956 -0.013509705662727356) -3.7464260040925543)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (512 256 1 1) float32 (-0.010282136499881744 0.031686022877693176 -0.004930861294269562 -0.04538147151470184) 4.10995315015316 (0.058418698608875275 -0.02909258008003235 0.047103263437747955 0.027612686157226563) 5.470397335135118)
  ("layer4.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv1.weight" (512 512 3 3) float32 (-0.008871014229953289 -0.007560758385807276 -0.008185767568647861 -0.0064725494012236595) -12.883491313958768 (-0.011109085753560066 -0.0034066103398799896 -0.0047409022226929665 -0.005409210920333862) 11.656152003461644)
  ("layer4.1.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv2.weight" (512 512 3 3) float32 (0.007770690135657787 0.010479592718183994 0.01111180055886507 0.014229236170649529) -3.114507337754194 (-0.010108578950166702 -0.0091342618688941 0.014518172480165958 0.011218904517591) -13.209288835747167)
  ("layer4.1.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (1000 512) float32 (-0.020315496250987053 0.018677866086363792 0.03755621984601021 0.022368507459759712) 22.258755403208127 (0.00853927806019783 0.028004657477140427 -0.035581476986408234 0.03513889014720917) -1.3235782442130888)
  ("fc.bias" (1000) float32 (-0.017327722162008286 -0.04316460341215134 0.008684394881129265 0.013802039436995983) -0.2986611974411062 (-0.007839813828468323 -0.015778593719005585 0.02014569751918316 0.041870757937431335) 0.31604749252717057)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (resnet34 #:classes 3)
 (next-draw -0.40572279691696167 0.8792328834533691)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "maxpool"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer1.1"
  "layer1.1.conv1"
  "layer1.1.bn1"
  "layer1.1.conv2"
  "layer1.1.bn2"
  "layer1.2"
  "layer1.2.conv1"
  "layer1.2.bn1"
  "layer1.2.conv2"
  "layer1.2.bn2"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer2.1"
  "layer2.1.conv1"
  "layer2.1.bn1"
  "layer2.1.conv2"
  "layer2.1.bn2"
  "layer2.2"
  "layer2.2.conv1"
  "layer2.2.bn1"
  "layer2.2.conv2"
  "layer2.2.bn2"
  "layer2.3"
  "layer2.3.conv1"
  "layer2.3.bn1"
  "layer2.3.conv2"
  "layer2.3.bn2"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer3.1"
  "layer3.1.conv1"
  "layer3.1.bn1"
  "layer3.1.conv2"
  "layer3.1.bn2"
  "layer3.2"
  "layer3.2.conv1"
  "layer3.2.bn1"
  "layer3.2.conv2"
  "layer3.2.bn2"
  "layer3.3"
  "layer3.3.conv1"
  "layer3.3.bn1"
  "layer3.3.conv2"
  "layer3.3.bn2"
  "layer3.4"
  "layer3.4.conv1"
  "layer3.4.bn1"
  "layer3.4.conv2"
  "layer3.4.bn2"
  "layer3.5"
  "layer3.5.conv1"
  "layer3.5.bn1"
  "layer3.5.conv2"
  "layer3.5.bn2"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "layer4.1"
  "layer4.1.conv1"
  "layer4.1.bn1"
  "layer4.1.conv2"
  "layer4.1.bn2"
  "layer4.2"
  "layer4.2.conv1"
  "layer4.2.bn1"
  "layer4.2.conv2"
  "layer4.2.bn2"
  "fc")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer1.1.conv1.weight"
  "layer1.1.bn1.weight"
  "layer1.1.bn1.bias"
  "layer1.1.conv2.weight"
  "layer1.1.bn2.weight"
  "layer1.1.bn2.bias"
  "layer1.2.conv1.weight"
  "layer1.2.bn1.weight"
  "layer1.2.bn1.bias"
  "layer1.2.conv2.weight"
  "layer1.2.bn2.weight"
  "layer1.2.bn2.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer2.1.conv1.weight"
  "layer2.1.bn1.weight"
  "layer2.1.bn1.bias"
  "layer2.1.conv2.weight"
  "layer2.1.bn2.weight"
  "layer2.1.bn2.bias"
  "layer2.2.conv1.weight"
  "layer2.2.bn1.weight"
  "layer2.2.bn1.bias"
  "layer2.2.conv2.weight"
  "layer2.2.bn2.weight"
  "layer2.2.bn2.bias"
  "layer2.3.conv1.weight"
  "layer2.3.bn1.weight"
  "layer2.3.bn1.bias"
  "layer2.3.conv2.weight"
  "layer2.3.bn2.weight"
  "layer2.3.bn2.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer3.1.conv1.weight"
  "layer3.1.bn1.weight"
  "layer3.1.bn1.bias"
  "layer3.1.conv2.weight"
  "layer3.1.bn2.weight"
  "layer3.1.bn2.bias"
  "layer3.2.conv1.weight"
  "layer3.2.bn1.weight"
  "layer3.2.bn1.bias"
  "layer3.2.conv2.weight"
  "layer3.2.bn2.weight"
  "layer3.2.bn2.bias"
  "layer3.3.conv1.weight"
  "layer3.3.bn1.weight"
  "layer3.3.bn1.bias"
  "layer3.3.conv2.weight"
  "layer3.3.bn2.weight"
  "layer3.3.bn2.bias"
  "layer3.4.conv1.weight"
  "layer3.4.bn1.weight"
  "layer3.4.bn1.bias"
  "layer3.4.conv2.weight"
  "layer3.4.bn2.weight"
  "layer3.4.bn2.bias"
  "layer3.5.conv1.weight"
  "layer3.5.bn1.weight"
  "layer3.5.bn1.bias"
  "layer3.5.conv2.weight"
  "layer3.5.bn2.weight"
  "layer3.5.bn2.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "layer4.1.conv1.weight"
  "layer4.1.bn1.weight"
  "layer4.1.bn1.bias"
  "layer4.1.conv2.weight"
  "layer4.1.bn2.weight"
  "layer4.1.bn2.bias"
  "layer4.2.conv1.weight"
  "layer4.2.bn1.weight"
  "layer4.2.bn1.bias"
  "layer4.2.conv2.weight"
  "layer4.2.bn2.weight"
  "layer4.2.bn2.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 3 7 7) float32 (-0.0006175025482662022 0.044245123863220215 -0.06788361817598343 -0.0606992281973362) 1.4718326107813482 (0.014232851564884186 0.0014268120285123587 -0.02385457046329975 0.05271417275071144) 4.0544560563798875)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 3 3) float32 (0.0310438871383667 0.03238074481487274 -0.036994464695453644 0.002959837671369314) 2.6936686248877777 (0.007802645675837994 -0.005528882145881653 -0.03989362344145775 0.01903742551803589) 5.70485621363207)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.0038746497593820095 -0.006788904778659344 0.0011775990715250373 0.03823978826403618) -1.9114737067560554 (-0.029410576447844505 -0.023256352171301842 0.019386282190680504 -0.035849615931510925) 4.357525726095806)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv1.weight" (64 64 3 3) float32 (-0.008757869713008404 0.02703806385397911 0.023943360894918442 -0.022417565807700157) 3.948390077522731 (0.0055208755657076836 0.0278441421687603 -0.033442433923482895 0.013130083680152893) 1.0455524719519342)
  ("layer1.1.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv2.weight" (64 64 3 3) float32 (0.004701877944171429 -0.022822409868240356 -0.029010966420173645 0.02536376379430294) 2.2118030421859203 (-0.004571383353322744 0.00826648436486721 0.041657984256744385 -0.012670546770095825) -0.08268750772141276)
  ("layer1.1.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.conv1.weight" (64 64 3 3) float32 (-0.0020506035070866346 0.03535717353224754 0.0343988798558712 -0.02193915843963623) 7.658604466345878 (-0.017219459637999535 0.03413858637213707 -0.024238919839262962 -0.0021291575394570827) -4.037319588308081)
  ("layer1.2.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.conv2.weight" (64 64 3 3) float32 (-0.034371163696050644 0.04109836369752884 0.0317581444978714 -0.015612363815307617) -1.522990835823066 (0.027625983580946922 -0.01626013219356537 -0.0389188677072525 0.03336372971534729) 1.573619025790407)
  ("layer1.2.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 64 3 3) float32 (-0.003260711906477809 -0.03925564885139465 -0.012059207074344158 -0.026767726987600327) -8.720186618322757 (-0.021631043404340744 -0.013689547777175903 0.005760297179222107 0.036354534327983856) 2.548358025385732)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (0.017078517004847527 -0.010458827950060368 -0.0038663551677018404 -0.008557510562241077) 8.20050391793285 (-0.0060113524086773396 -0.013306104578077793 -0.02066807635128498 -0.015312062576413155) -3.984304793501479)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (128 64 1 1) float32 (-0.016299933195114136 0.10858294367790222 0.0722576230764389 0.014310210943222046) 4.032384991645813 (0.08052125573158264 -0.04870325326919556 -0.10624843835830688 -0.05107009410858154) 2.07466036535199)
  ("layer2.0.shortcut.1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv1.weight" (128 128 3 3) float32 (-0.005964228883385658 -0.00421280600130558 0.02760009840130806 -0.02700771391391754) -1.301188023814884 (-0.009783794172108173 -0.010801713913679123 -0.014975916594266891 -0.0012955027632415295) 1.9857628905072102)
  ("layer2.1.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv2.weight" (128 128 3 3) float32 (0.021392518654465675 -0.012996789067983627 -0.023351352661848068 0.02102242223918438) 3.8833831674296846 (-0.02431643195450306 0.005340149626135826 3.88242733606603e-5 -0.013696692883968353) -6.594024779165969)
  ("layer2.1.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.conv1.weight" (128 128 3 3) float32 (-0.012676247395575047 0.02551671303808689 -0.014160051941871643 -0.027333948761224747) -3.012159910457015 (-0.022907381877303123 0.016970889642834663 0.020366597920656204 0.018776582553982735) -3.716052000310001)
  ("layer2.2.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.conv2.weight" (128 128 3 3) float32 (0.014553974382579327 -0.018456129357218742 -0.00239880895242095 0.01495117973536253) 0.6097890557991974 (-0.004748176317662001 0.021444471552968025 -0.011033335700631142 0.014926615171134472) 3.68072420276288)
  ("layer2.2.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.conv1.weight" (128 128 3 3) float32 (0.010166248306632042 -0.02592015452682972 -0.0222967267036438 0.024492766708135605) -8.716126204867578 (0.01466700155287981 0.008990660309791565 0.014016229659318924 -0.02654283493757248) 6.5693239563258645)
  ("layer2.3.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.conv2.weight" (128 128 3 3) float32 (0.0024736477062106133 -0.020645074546337128 -0.004091029521077871 -0.002964651444926858) -7.767496320955971 (-0.003608258441090584 -0.02855084463953972 -0.008464519865810871 0.0025696372613310814) 2.2837757349714627)
  ("layer2.3.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 128 3 3) float32 (-0.007746112998574972 -0.020632121711969376 -0.0202089361846447 -0.009282741695642471) 6.584430726379452 (-0.02482772246003151 0.007523426786065102 0.00976814329624176 0.025783151388168335) -0.9797782960023342)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (0.014656417071819305 0.020379461348056793 0.005764236208051443 0.010378031060099602) 9.482536199510871 (-0.00021297733474057168 0.004233594052493572 -0.005996863357722759 0.019946379587054253) 5.219033675429941)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (256 128 1 1) float32 (0.04792238771915436 0.07263439893722534 -0.011091817170381546 -0.02632863074541092) 4.974128582582921 (0.0784122496843338 -0.0073608835227787495 -0.06882672756910324 -0.059594325721263885) 6.040585325735197)
  ("layer3.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv1.weight" (256 256 3 3) float32 (0.014543876051902771 -0.009192585945129395 0.002900970634073019 -0.006282138638198376) 6.280093327943131 (0.019065355882048607 0.002303972840309143 -0.011751940473914146 0.0050081610679626465) 0.5728323095261199)
  ("layer3.1.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv2.weight" (256 256 3 3) float32 (-0.017500903457403183 -0.0024863905273377895 -0.016007088124752045 -0.0026195324026048183) -7.391159406362901 (0.01899799332022667 0.016128312796354294 -0.005736832972615957 -0.013494675979018211) 6.730096875076356)
  ("layer3.1.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.conv1.weight" (256 256 3 3) float32 (-0.020155910402536392 0.003470634575933218 -0.0024508736096322536 0.014383947476744652) 2.4840896574277807 (0.0002898549137171358 0.005973001476377249 0.0011843915563076735 -0.003873417852446437) -0.019513598590113368)
  ("layer3.2.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.conv2.weight" (256 256 3 3) float32 (-0.02008233033120632 -0.01885848306119442 -0.018250610679388046 -0.006167931016534567) -4.331321493247362 (0.02045678161084652 0.010183041915297508 -0.01774006150662899 -0.009700452908873558) -3.2953131445623685)
  ("layer3.2.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.conv1.weight" (256 256 3 3) float32 (0.003492213785648346 0.01696540229022503 -0.016164107248187065 -0.0073639824986457825) 18.555503938867748 (0.00959402322769165 -0.015170167200267315 -0.011544814333319664 0.017326129600405693) -4.218964469095447)
  ("layer3.3.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.conv2.weight" (256 256 3 3) float32 (0.009448851458728313 0.009444160386919975 0.009494958445429802 0.016710592433810234) -7.808082939129971 (-0.012268081307411194 0.0003440479631535709 -0.010221613571047783 -0.019253063946962357) 0.7802313691580861)
  ("layer3.3.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.conv1.weight" (256 256 3 3) float32 (0.008745278231799603 -0.02002495899796486 0.0009426748147234321 -0.016518961638212204) -4.863320750247524 (-0.008539818227291107 0.002599006053060293 -0.005308888852596283 0.01769707351922989) -2.5966775571624505)
  ("layer3.4.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.conv2.weight" (256 256 3 3) float32 (0.007501890417188406 -0.020006438717246056 -0.012922304682433605 -0.0033884942531585693) -8.495718313385543 (-0.007170488592237234 0.012643052265048027 0.01928667724132538 -0.013236476108431816) -9.124935553132417)
  ("layer3.4.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.conv1.weight" (256 256 3 3) float32 (-0.007569273468106985 -0.0186974685639143 -0.0035211965441703796 0.018583007156848907) -6.480706610298569 (-0.017514724284410477 -0.009566515684127808 0.0012489756336435676 0.00416544359177351) -5.005626747112409)
  ("layer3.5.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.conv2.weight" (256 256 3 3) float32 (-0.010144665837287903 0.003697916865348816 0.01587400585412979 -0.019182756543159485) 0.7053222569711606 (-0.003498012898489833 0.005283378064632416 -0.01060558669269085 0.013159161433577538) 7.87320182643527)
  ("layer3.5.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 256 3 3) float32 (0.011392487213015556 0.009253226220607758 -0.01811913214623928 0.0044637275859713554) -4.4990113848446285 (0.0028791900258511305 -0.008614431135356426 -0.007787821348756552 -0.00476237153634429) 4.477873429871544)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (0.006315942388027906 -0.003644669894129038 -0.012312887236475945 -0.012312861159443855) 6.286906257814163 (-0.007535166572779417 -0.007534743286669254 0.01344580203294754 -0.002519593108445406) 17.04964466605869)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (512 256 1 1) float32 (-0.0022382736206054688 0.021248221397399902 0.0542864054441452 0.029077209532260895) -34.10930297523737 (0.017328433692455292 0.05097363144159317 -0.03755032271146774 -0.026645682752132416) -6.176816535726912)
  ("layer4.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv1.weight" (512 512 3 3) float32 (-0.00016259902622550726 -0.0014184750616550446 0.014035127125680447 0.012227333150804043) 19.843914393694924 (0.008843762800097466 -0.004594768863171339 0.0007716297986917198 0.01281744334846735) -1.4170800809867412)
  ("layer4.1.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv2.weight" (512 512 3 3) float32 (0.00638183206319809 0.010062986984848976 0.0029712440446019173 -0.010866827331483364) 14.833849157111912 (0.012404579669237137 -0.010873479768633842 -0.011761332862079144 0.002911065239459276) 4.8908307762012075)
  ("layer4.1.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.conv1.weight" (512 512 3 3) float32 (0.01131966058164835 -0.005346689373254776 0.0005444600246846676 -0.0034589215647429228) -13.208385232041042 (-0.004165574908256531 -0.0076165818609297276 0.007337327115237713 0.006491245236247778) -0.8353381429321023)
  ("layer4.2.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.conv2.weight" (512 512 3 3) float32 (-0.007329229731112719 0.012990517541766167 0.010584715753793716 -0.007707016542553902) -8.93087919151673 (0.0007000538753345609 0.007995661348104477 0.001655740663409233 -0.008571133948862553) 2.026559789362507)
  ("layer4.2.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (3 512) float32 (-0.039214421063661575 -0.028789615258574486 0.009771794080734253 0.034417085349559784) 0.12402389590147322 (0.002878018654882908 -0.03167165815830231 -0.01751386933028698 0.007999435067176819) -1.3754883039356949)
  ("fc.bias" (3) float32 (0.02060718461871147 0.02191513404250145 -0.03209266439080238) 0.010429654270410538 (0.02060718461871147 0.02191513404250145 -0.03209266439080238) 0.045803242837885914)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.2.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.2.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.2.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.2.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.3.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.3.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.2.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.2.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.3.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.3.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.4.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.4.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.5.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.5.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.2.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.2.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/resnet (resnet50)
 (next-draw -0.45633798837661743 -0.5094267725944519)
 (hparams)
 (descendants
  "conv1"
  "bn1"
  "maxpool"
  "layer1"
  "layer1.0"
  "layer1.0.conv1"
  "layer1.0.bn1"
  "layer1.0.conv2"
  "layer1.0.bn2"
  "layer1.0.conv3"
  "layer1.0.bn3"
  "layer1.0.shortcut"
  "layer1.0.shortcut.0"
  "layer1.0.shortcut.1"
  "layer1.1"
  "layer1.1.conv1"
  "layer1.1.bn1"
  "layer1.1.conv2"
  "layer1.1.bn2"
  "layer1.1.conv3"
  "layer1.1.bn3"
  "layer1.2"
  "layer1.2.conv1"
  "layer1.2.bn1"
  "layer1.2.conv2"
  "layer1.2.bn2"
  "layer1.2.conv3"
  "layer1.2.bn3"
  "layer2"
  "layer2.0"
  "layer2.0.conv1"
  "layer2.0.bn1"
  "layer2.0.conv2"
  "layer2.0.bn2"
  "layer2.0.conv3"
  "layer2.0.bn3"
  "layer2.0.shortcut"
  "layer2.0.shortcut.0"
  "layer2.0.shortcut.1"
  "layer2.1"
  "layer2.1.conv1"
  "layer2.1.bn1"
  "layer2.1.conv2"
  "layer2.1.bn2"
  "layer2.1.conv3"
  "layer2.1.bn3"
  "layer2.2"
  "layer2.2.conv1"
  "layer2.2.bn1"
  "layer2.2.conv2"
  "layer2.2.bn2"
  "layer2.2.conv3"
  "layer2.2.bn3"
  "layer2.3"
  "layer2.3.conv1"
  "layer2.3.bn1"
  "layer2.3.conv2"
  "layer2.3.bn2"
  "layer2.3.conv3"
  "layer2.3.bn3"
  "layer3"
  "layer3.0"
  "layer3.0.conv1"
  "layer3.0.bn1"
  "layer3.0.conv2"
  "layer3.0.bn2"
  "layer3.0.conv3"
  "layer3.0.bn3"
  "layer3.0.shortcut"
  "layer3.0.shortcut.0"
  "layer3.0.shortcut.1"
  "layer3.1"
  "layer3.1.conv1"
  "layer3.1.bn1"
  "layer3.1.conv2"
  "layer3.1.bn2"
  "layer3.1.conv3"
  "layer3.1.bn3"
  "layer3.2"
  "layer3.2.conv1"
  "layer3.2.bn1"
  "layer3.2.conv2"
  "layer3.2.bn2"
  "layer3.2.conv3"
  "layer3.2.bn3"
  "layer3.3"
  "layer3.3.conv1"
  "layer3.3.bn1"
  "layer3.3.conv2"
  "layer3.3.bn2"
  "layer3.3.conv3"
  "layer3.3.bn3"
  "layer3.4"
  "layer3.4.conv1"
  "layer3.4.bn1"
  "layer3.4.conv2"
  "layer3.4.bn2"
  "layer3.4.conv3"
  "layer3.4.bn3"
  "layer3.5"
  "layer3.5.conv1"
  "layer3.5.bn1"
  "layer3.5.conv2"
  "layer3.5.bn2"
  "layer3.5.conv3"
  "layer3.5.bn3"
  "layer4"
  "layer4.0"
  "layer4.0.conv1"
  "layer4.0.bn1"
  "layer4.0.conv2"
  "layer4.0.bn2"
  "layer4.0.conv3"
  "layer4.0.bn3"
  "layer4.0.shortcut"
  "layer4.0.shortcut.0"
  "layer4.0.shortcut.1"
  "layer4.1"
  "layer4.1.conv1"
  "layer4.1.bn1"
  "layer4.1.conv2"
  "layer4.1.bn2"
  "layer4.1.conv3"
  "layer4.1.bn3"
  "layer4.2"
  "layer4.2.conv1"
  "layer4.2.bn1"
  "layer4.2.conv2"
  "layer4.2.bn2"
  "layer4.2.conv3"
  "layer4.2.bn3"
  "fc")
 (parameters
  "conv1.weight"
  "bn1.weight"
  "bn1.bias"
  "layer1.0.conv1.weight"
  "layer1.0.bn1.weight"
  "layer1.0.bn1.bias"
  "layer1.0.conv2.weight"
  "layer1.0.bn2.weight"
  "layer1.0.bn2.bias"
  "layer1.0.conv3.weight"
  "layer1.0.bn3.weight"
  "layer1.0.bn3.bias"
  "layer1.0.shortcut.0.weight"
  "layer1.0.shortcut.1.weight"
  "layer1.0.shortcut.1.bias"
  "layer1.1.conv1.weight"
  "layer1.1.bn1.weight"
  "layer1.1.bn1.bias"
  "layer1.1.conv2.weight"
  "layer1.1.bn2.weight"
  "layer1.1.bn2.bias"
  "layer1.1.conv3.weight"
  "layer1.1.bn3.weight"
  "layer1.1.bn3.bias"
  "layer1.2.conv1.weight"
  "layer1.2.bn1.weight"
  "layer1.2.bn1.bias"
  "layer1.2.conv2.weight"
  "layer1.2.bn2.weight"
  "layer1.2.bn2.bias"
  "layer1.2.conv3.weight"
  "layer1.2.bn3.weight"
  "layer1.2.bn3.bias"
  "layer2.0.conv1.weight"
  "layer2.0.bn1.weight"
  "layer2.0.bn1.bias"
  "layer2.0.conv2.weight"
  "layer2.0.bn2.weight"
  "layer2.0.bn2.bias"
  "layer2.0.conv3.weight"
  "layer2.0.bn3.weight"
  "layer2.0.bn3.bias"
  "layer2.0.shortcut.0.weight"
  "layer2.0.shortcut.1.weight"
  "layer2.0.shortcut.1.bias"
  "layer2.1.conv1.weight"
  "layer2.1.bn1.weight"
  "layer2.1.bn1.bias"
  "layer2.1.conv2.weight"
  "layer2.1.bn2.weight"
  "layer2.1.bn2.bias"
  "layer2.1.conv3.weight"
  "layer2.1.bn3.weight"
  "layer2.1.bn3.bias"
  "layer2.2.conv1.weight"
  "layer2.2.bn1.weight"
  "layer2.2.bn1.bias"
  "layer2.2.conv2.weight"
  "layer2.2.bn2.weight"
  "layer2.2.bn2.bias"
  "layer2.2.conv3.weight"
  "layer2.2.bn3.weight"
  "layer2.2.bn3.bias"
  "layer2.3.conv1.weight"
  "layer2.3.bn1.weight"
  "layer2.3.bn1.bias"
  "layer2.3.conv2.weight"
  "layer2.3.bn2.weight"
  "layer2.3.bn2.bias"
  "layer2.3.conv3.weight"
  "layer2.3.bn3.weight"
  "layer2.3.bn3.bias"
  "layer3.0.conv1.weight"
  "layer3.0.bn1.weight"
  "layer3.0.bn1.bias"
  "layer3.0.conv2.weight"
  "layer3.0.bn2.weight"
  "layer3.0.bn2.bias"
  "layer3.0.conv3.weight"
  "layer3.0.bn3.weight"
  "layer3.0.bn3.bias"
  "layer3.0.shortcut.0.weight"
  "layer3.0.shortcut.1.weight"
  "layer3.0.shortcut.1.bias"
  "layer3.1.conv1.weight"
  "layer3.1.bn1.weight"
  "layer3.1.bn1.bias"
  "layer3.1.conv2.weight"
  "layer3.1.bn2.weight"
  "layer3.1.bn2.bias"
  "layer3.1.conv3.weight"
  "layer3.1.bn3.weight"
  "layer3.1.bn3.bias"
  "layer3.2.conv1.weight"
  "layer3.2.bn1.weight"
  "layer3.2.bn1.bias"
  "layer3.2.conv2.weight"
  "layer3.2.bn2.weight"
  "layer3.2.bn2.bias"
  "layer3.2.conv3.weight"
  "layer3.2.bn3.weight"
  "layer3.2.bn3.bias"
  "layer3.3.conv1.weight"
  "layer3.3.bn1.weight"
  "layer3.3.bn1.bias"
  "layer3.3.conv2.weight"
  "layer3.3.bn2.weight"
  "layer3.3.bn2.bias"
  "layer3.3.conv3.weight"
  "layer3.3.bn3.weight"
  "layer3.3.bn3.bias"
  "layer3.4.conv1.weight"
  "layer3.4.bn1.weight"
  "layer3.4.bn1.bias"
  "layer3.4.conv2.weight"
  "layer3.4.bn2.weight"
  "layer3.4.bn2.bias"
  "layer3.4.conv3.weight"
  "layer3.4.bn3.weight"
  "layer3.4.bn3.bias"
  "layer3.5.conv1.weight"
  "layer3.5.bn1.weight"
  "layer3.5.bn1.bias"
  "layer3.5.conv2.weight"
  "layer3.5.bn2.weight"
  "layer3.5.bn2.bias"
  "layer3.5.conv3.weight"
  "layer3.5.bn3.weight"
  "layer3.5.bn3.bias"
  "layer4.0.conv1.weight"
  "layer4.0.bn1.weight"
  "layer4.0.bn1.bias"
  "layer4.0.conv2.weight"
  "layer4.0.bn2.weight"
  "layer4.0.bn2.bias"
  "layer4.0.conv3.weight"
  "layer4.0.bn3.weight"
  "layer4.0.bn3.bias"
  "layer4.0.shortcut.0.weight"
  "layer4.0.shortcut.1.weight"
  "layer4.0.shortcut.1.bias"
  "layer4.1.conv1.weight"
  "layer4.1.bn1.weight"
  "layer4.1.bn1.bias"
  "layer4.1.conv2.weight"
  "layer4.1.bn2.weight"
  "layer4.1.bn2.bias"
  "layer4.1.conv3.weight"
  "layer4.1.bn3.weight"
  "layer4.1.bn3.bias"
  "layer4.2.conv1.weight"
  "layer4.2.bn1.weight"
  "layer4.2.bn1.bias"
  "layer4.2.conv2.weight"
  "layer4.2.bn2.weight"
  "layer4.2.bn2.bias"
  "layer4.2.conv3.weight"
  "layer4.2.bn3.weight"
  "layer4.2.bn3.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 3 7 7) float32 (-0.0006175025482662022 0.044245123863220215 -0.06788361817598343 -0.0606992281973362) 1.4718326107813482 (0.014232851564884186 0.0014268120285123587 -0.02385457046329975 0.05271417275071144) 4.0544560563798875)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv1.weight" (64 64 1 1) float32 (0.0931316614151001 0.09714223444461823 -0.11098338663578033 0.008879512548446655) 3.5543484687805176 (0.015272438526153564 -0.084792360663414 0.11809879541397095 -0.022559553384780884) 0.772435432033542)
  ("layer1.0.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv2.weight" (64 64 3 3) float32 (-0.024278219789266586 -0.011674677953124046 -0.012378072366118431 0.04142928868532181) -0.3505250124940176 (-0.008536851033568382 -0.011725212447345257 -0.03164773806929588 -0.0022396992426365614) 6.608850791108072)
  ("layer1.0.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.conv3.weight" (256 64 1 1) float32 (-0.055844515562057495 -0.0575595498085022 -0.10065868496894836 -0.02286490797996521) 0.8649754524230957 (-0.0710286945104599 0.09835667908191681 -0.03921709954738617 0.08192363381385803) 9.090719750501236)
  ("layer1.0.bn3.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.bn3.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.shortcut.0.weight" (256 64 1 1) float32 (0.00262238085269928 0.061986714601516724 -0.12247060239315033 -0.05858518183231354) -1.021165132522583 (-0.08823172748088837 -0.06976905465126038 0.05815884470939636 -0.10754884779453278) -4.809554277760455)
  ("layer1.0.shortcut.1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.shortcut.1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv1.weight" (64 256 1 1) float32 (-0.013136804103851318 0.04055709391832352 0.03591503947973251 -0.03362634778022766) 1.3546530902385712 (0.03686133772134781 -0.057034045457839966 0.023521453142166138 -0.05752141773700714) -2.0361053958965076)
  ("layer1.1.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv2.weight" (64 64 3 3) float32 (0.024396171793341637 -0.0022405635099858046 0.038792118430137634 -0.014879336580634117) 5.588201702787728 (-0.025851216167211533 -0.02727041207253933 -0.009106442332267761 -0.037768006324768066) -1.4757248810990424)
  ("layer1.1.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.conv3.weight" (256 64 1 1) float32 (0.02456974983215332 0.06656734645366669 -0.08534787595272064 -0.07615296542644501) -1.521859809756279 (0.071051687002182 0.02349446713924408 0.10529275238513947 -0.12344442307949066) 6.959331212322831)
  ("layer1.1.bn3.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.1.bn3.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.conv1.weight" (64 256 1 1) float32 (0.012965388596057892 -0.021063312888145447 -0.0078081488609313965 -0.012051820755004883) 6.534825466573238 (0.030369408428668976 -0.022448115050792694 -0.022327952086925507 -0.013710655272006989) 0.9486698261383659)
  ("layer1.2.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.conv2.weight" (64 64 3 3) float32 (-0.0025249074678868055 -0.005064874887466431 0.03217130899429321 -0.0329904779791832) 1.8647056628212795 (-0.006186123006045818 0.020779525861144066 0.004076465964317322 0.04034429416060448) -1.4785369427282902)
  ("layer1.2.bn2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.conv3.weight" (256 64 1 1) float32 (-0.010783791542053223 0.022446781396865845 0.01897333562374115 0.08737397193908691) 2.401736333966255 (-0.09417971968650818 0.04091815650463104 -0.08905266225337982 -0.05063857138156891) -1.7935837907971295)
  ("layer1.2.bn3.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.2.bn3.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv1.weight" (128 256 1 1) float32 (0.0433998703956604 0.008199676871299744 -0.03122684359550476 -0.027703523635864258) -12.04017473012209 (-0.05839182436466217 0.013839833438396454 0.02559538185596466 -0.033322058618068695) 3.4331647992851497)
  ("layer2.0.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv2.weight" (128 128 3 3) float32 (0.02240011654794216 0.014689507894217968 -0.023238705471158028 0.021900653839111328) 8.142851946850477 (-0.005661108531057835 0.004978684242814779 -0.005596799310296774 -0.022279024124145508) 2.3100469018107033)
  ("layer2.0.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.conv3.weight" (512 128 1 1) float32 (0.02746148407459259 -0.05531322956085205 0.06989620625972748 0.019598737359046936) 6.0875733310694855 (-0.038228001445531845 0.0619853250682354 -0.0425400473177433 0.06912542134523392) 12.218198370108217)
  ("layer2.0.bn3.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.bn3.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.0.weight" (512 256 1 1) float32 (0.05599041283130646 0.03382223844528198 -0.0039438530802726746 0.027347669005393982) -3.0904951244592667 (0.05574400722980499 0.008268401026725769 0.01761055737733841 -0.043059028685092926) 7.733598177933855)
  ("layer2.0.shortcut.1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.shortcut.1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv1.weight" (128 512 1 1) float32 (-0.02697206474840641 -0.0016119852662086487 0.02319956384599209 0.03627017140388489) 6.111413217562017 (-0.01381163764744997 0.010095587000250816 -0.024124080315232277 -0.02635175734758377) -0.16763059995527063)
  ("layer2.1.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv2.weight" (128 128 3 3) float32 (-0.02254747785627842 0.012404450215399265 -0.007049137726426125 -0.008033178746700287) -3.6112456764218734 (-0.026493066921830177 -0.02309677191078663 -0.006385925225913525 0.02267918363213539) -2.427658116564547)
  ("layer2.1.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.conv3.weight" (512 128 1 1) float32 (-0.04641159251332283 -0.050214774906635284 0.07056321948766708 0.023888874799013138) 7.272391989341713 (0.06857224553823471 -0.07953494787216187 0.019532471895217896 -0.04588218778371811) 7.013162663249577)
  ("layer2.1.bn3.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.1.bn3.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.conv1.weight" (128 512 1 1) float32 (0.020920446142554283 -0.013777362182736397 0.008266904391348362 -0.004085704684257507) -4.725654291735054 (-0.020489215850830078 0.03092658333480358 -0.04089727625250816 -0.03363516926765442) -7.375667857092745)
  ("layer2.2.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.conv2.weight" (128 128 3 3) float32 (-0.003093234496191144 0.01324858795851469 0.00893490668386221 0.005429349839687347) -1.6725000434700945 (-0.0063649327494204044 -0.010569903068244457 -0.02056434005498886 -0.017409075051546097) 2.332692239602857)
  ("layer2.2.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.conv3.weight" (512 128 1 1) float32 (-0.04642433300614357 0.03716309741139412 0.009412866085767746 0.0809691846370697) -17.31182156612931 (0.063100665807724 -0.06002848967909813 0.05411062017083168 0.041974425315856934) 7.768246898294865)
  ("layer2.2.bn3.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.2.bn3.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.conv1.weight" (128 512 1 1) float32 (0.028064405545592308 0.03754422068595886 -0.0009552267147228122 0.03164079785346985) -11.574218067101924 (-0.035341326147317886 0.04152896627783775 0.03920689597725868 0.03891805186867714) -1.0452568396534683)
  ("layer2.3.bn1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.conv2.weight" (128 128 3 3) float32 (0.01102337148040533 0.02189006842672825 -0.007497604936361313 0.01795513741672039) -4.975068326235046 (0.002430443651974201 -0.02048979513347149 0.0029306740034371614 0.026606164872646332) -9.186048616296178)
  ("layer2.3.bn2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.conv3.weight" (512 128 1 1) float32 (-0.0067403134889900684 0.015484425239264965 0.02710614539682865 0.00756461126729846) 25.5544993014133 (-0.08358145505189896 0.0566188208758831 0.07860379666090012 0.0594690665602684) 1.8293529125774084)
  ("layer2.3.bn3.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.3.bn3.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv1.weight" (256 512 1 1) float32 (0.014342198148369789 -0.037695951759815216 -0.007180563639849424 -0.03726237639784813) -5.818819435347876 (0.03857545182108879 0.030410025268793106 0.042920228093862534 -0.03532511740922928) 8.762251287906803)
  ("layer3.0.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv2.weight" (256 256 3 3) float32 (-0.011333666741847992 -0.007084868848323822 0.020520422607660294 -0.012233322486281395) 13.356978402613475 (-0.012528322637081146 -0.019040197134017944 -0.0015042101731523871 -0.014516925439238548) 4.3277650680402155)
  ("layer3.0.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.conv3.weight" (1024 256 1 1) float32 (0.03055597096681595 0.015811659395694733 0.002324424684047699 -0.03631788492202759) -0.620800107717514 (-0.04012250900268555 -0.0338163748383522 -0.009824924170970917 -0.05905010551214218) 8.731766219649758)
  ("layer3.0.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.0.weight" (1024 512 1 1) float32 (0.02679220400750637 -0.01947108469903469 0.04116031527519226 -0.0016858370508998632) 19.755529716980718 (0.004414571449160576 -0.0225036833435297 0.03768793120980263 -0.02076037786900997) 14.445863582057727)
  ("layer3.0.shortcut.1.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.shortcut.1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv1.weight" (256 1024 1 1) float32 (-0.015524450689554214 -0.005060628056526184 0.015697062015533447 -0.011873237788677216) -17.279336884617805 (0.02551025152206421 -0.01762939989566803 -0.014605145901441574 -0.025246694684028625) -3.616628601744058)
  ("layer3.1.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv2.weight" (256 256 3 3) float32 (-0.011597591452300549 0.002147150691598654 -0.010303467512130737 0.0009158626198768616) 6.4630343485878665 (-0.015230330638587475 -0.009124252013862133 0.016607940196990967 -0.016999779269099236) -0.2810900067023492)
  ("layer3.1.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.conv3.weight" (1024 256 1 1) float32 (-0.055518120527267456 0.02294132113456726 0.05054963380098343 0.0064074695110321045) 2.2891830652952194 (-0.029338113963603973 -0.06213189661502838 -0.017833128571510315 -0.034274496138095856) -5.732192324817588)
  ("layer3.1.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.1.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.conv1.weight" (256 1024 1 1) float32 (-0.020964786410331726 0.026399873197078705 0.009294383227825165 0.028621312230825424) -9.76086612790823 (-0.015997935086488724 -0.016398373991250992 -0.0027037374675273895 -0.028712783008813858) -1.7955382863878389)
  ("layer3.2.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.conv2.weight" (256 256 3 3) float32 (0.01300020795315504 0.016543623059988022 0.007076054811477661 -0.0045123351737856865) 14.951009194072626 (0.016891932114958763 0.004726022481918335 0.008721468970179558 -0.0009229779243469238) -2.1551283278563793)
  ("layer3.2.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.conv3.weight" (1024 256 1 1) float32 (0.022832579910755157 0.05839738994836807 -0.055278584361076355 -0.010020382702350616) 8.631366685032845 (0.01892346888780594 -0.03828783333301544 -0.012726068496704102 0.019659243524074554) 1.4390810150307294)
  ("layer3.2.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.2.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.conv1.weight" (256 1024 1 1) float32 (-0.02345791831612587 0.004182513803243637 0.006206318736076355 -0.0006621293723583221) -4.420694679021835 (0.00979612022638321 -0.001606825739145279 0.03096812218427658 0.010695472359657288) 8.820225866325886)
  ("layer3.3.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.conv2.weight" (256 256 3 3) float32 (0.013984899036586285 0.017225680872797966 -0.015683282166719437 -0.0076830736361444) -6.954927857558086 (-0.0203859880566597 -0.017710797488689423 -0.017765618860721588 0.0008275608415715396) 8.221419279044419)
  ("layer3.3.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.conv3.weight" (1024 256 1 1) float32 (0.0005689635872840881 -0.03419819474220276 -0.002542361617088318 -0.00973644107580185) 4.856200888752937 (0.053225964307785034 -0.022467009723186493 -0.019563138484954834 -0.03365422040224075) -0.7438112723207286)
  ("layer3.3.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.3.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.conv1.weight" (256 1024 1 1) float32 (0.007558759301900864 0.0014224611222743988 0.022394176572561264 0.014123134315013885) -5.2139086946845055 (0.022768594324588776 -0.009590845555067062 0.004182044416666031 -0.0027500689029693604) -5.370244735971969)
  ("layer3.4.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.conv2.weight" (256 256 3 3) float32 (0.00833881925791502 -0.02057783678174019 -0.004371849354356527 -0.0071554407477378845) -8.354457291186556 (-0.015176398679614067 0.0038276712875813246 0.008288299664855003 -0.020684383809566498) 2.739553485650909)
  ("layer3.4.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.conv3.weight" (1024 256 1 1) float32 (0.05116013437509537 -0.05907430499792099 -0.03390523046255112 -0.0017296597361564636) -12.21896967291832 (0.014397434890270233 0.014149129390716553 -0.030947476625442505 -0.013531506061553955) -3.761253607529323)
  ("layer3.4.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.4.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.conv1.weight" (256 1024 1 1) float32 (0.022038783878087997 -0.031074542552232742 -0.029328372329473495 -0.029090557247400284) -6.765195857733488 (-0.016619522124528885 0.024226531386375427 0.016806710511446 -0.00012435391545295715) -4.433806244603974)
  ("layer3.5.bn1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.conv2.weight" (256 256 3 3) float32 (0.01762767881155014 -0.005021828226745129 0.016255861148238182 -0.015000170096755028) -2.2275137315185534 (0.012502467259764671 -0.013550582341849804 -0.020593538880348206 0.006023441907018423) 7.630011646361886)
  ("layer3.5.bn2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.conv3.weight" (1024 256 1 1) float32 (0.05783966928720474 -0.0453837513923645 -0.05702216178178787 -0.025175929069519043) 22.377386309206486 (-0.046861372888088226 -0.05421456694602966 0.0382378026843071 -0.04489663243293762) -0.14469437359482384)
  ("layer3.5.bn3.weight" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.5.bn3.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv1.weight" (512 1024 1 1) float32 (-0.002788633108139038 0.0032885372638702393 -0.003508981317281723 -0.02380117028951645) -14.729199513792992 (0.003860659897327423 -0.01112748309969902 -0.014470502734184265 -0.020441323518753052) -1.3134809732094754)
  ("layer4.0.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv2.weight" (512 512 3 3) float32 (0.00848563201725483 0.004756670445203781 0.009218023158609867 0.014394978992640972) 5.336631653495328 (-0.00636590039357543 0.00370313273742795 -0.0052668247371912 -0.0008955976809374988) -19.932996148873908)
  ("layer4.0.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.conv3.weight" (2048 512 1 1) float32 (0.04180223494768143 0.037605855613946915 0.036474939435720444 0.026691028848290443) 19.747105323803403 (-0.03196348994970322 -0.0002291787532158196 -0.030457371845841408 -0.016192281618714333) 15.178713362801139)
  ("layer4.0.bn3.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.bn3.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.0.weight" (2048 1024 1 1) float32 (0.010071784257888794 -0.02009602263569832 -0.010858610272407532 -0.006431598216295242) 7.9509256556630135 (-0.01986023038625717 0.007879164069890976 -0.009036846458911896 0.0016079805791378021) 16.563873914101485)
  ("layer4.0.shortcut.1.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.shortcut.1.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv1.weight" (512 2048 1 1) float32 (-0.005126450210809708 -0.020522508770227432 0.0018146851798519492 0.0004547223506961018) 30.58850940680239 (0.006254386622458696 0.0005196126876398921 0.009530232287943363 0.017644613981246948) 1.4959381069129947)
  ("layer4.1.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv2.weight" (512 512 3 3) float32 (-0.010411076247692108 -0.011640485376119614 -0.0016500790370628238 0.012841964140534401) -18.16738753449748 (0.008060828782618046 -0.00027602145564742386 0.0069623468443751335 -0.0004936396726407111) 1.342688826107298)
  ("layer4.1.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.conv3.weight" (2048 512 1 1) float32 (-0.008273426443338394 0.009979145601391792 -0.016251176595687866 -0.04418758675456047) 13.106433372922892 (-0.008882027119398117 0.03191550076007843 -0.008559013716876507 0.03195784613490105) 3.068704312690784)
  ("layer4.1.bn3.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.1.bn3.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.conv1.weight" (512 2048 1 1) float32 (0.011740284040570259 -0.017315009608864784 -0.021333735436201096 0.005436495412141085) 5.278992246496804 (0.000380470126401633 0.021266374737024307 0.009226092137396336 0.016445450484752655) 5.780142578265714)
  ("layer4.2.bn1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.conv2.weight" (512 512 3 3) float32 (-0.0018077099230140448 0.011071753688156605 0.0028490901459008455 -0.0007523827371187508) -16.302236072209016 (-0.00944675225764513 -0.004569023847579956 0.009532688185572624 0.010044476017355919) 4.912835479716792)
  ("layer4.2.bn2.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn2.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.conv3.weight" (2048 512 1 1) float32 (-0.026424793526530266 -0.041810646653175354 0.030064811930060387 0.0048895347863435745) -10.58806890041172 (0.009669377468526363 0.026767568662762642 -0.04066409543156624 0.038187943398952484) 11.089536446158053)
  ("layer4.2.bn3.weight" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.2.bn3.bias" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (1000 2048) float32 (-0.00774907972663641 -0.00862435158342123 -0.015627935528755188 0.018466891720891) 33.19740601362801 (-0.015450933948159218 0.01700853742659092 0.00455333199352026 0.010016174986958504) 15.67548437591102)
  ("fc.bias" (1000) float32 (-0.013494975864887238 0.019006118178367615 -0.015016731806099415 0.008416235446929932) -0.35723612075798883 (0.015944326296448708 -0.020919501781463623 0.003843278856948018 -0.011517095379531384) 0.31338468700260813)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.bn3.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.bn3.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.0.shortcut.1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.0.shortcut.1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.1.bn3.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.1.bn3.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.1.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.2.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.2.bn2.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.bn2.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("layer1.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer1.2.bn3.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer1.2.bn3.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer1.2.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.bn3.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.bn3.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.0.shortcut.1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.0.shortcut.1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.1.bn3.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.1.bn3.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.1.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.2.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.2.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.2.bn3.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.2.bn3.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.2.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.3.bn1.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.bn1.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.3.bn2.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.bn2.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("layer2.3.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer2.3.bn3.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer2.3.bn3.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer2.3.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.0.shortcut.1.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.0.shortcut.1.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.1.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.1.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.1.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.2.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.2.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.2.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.2.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.2.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.3.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.3.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.3.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.3.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.3.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.3.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.4.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.4.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.4.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.4.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.4.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.4.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.5.bn1.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.bn1.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.5.bn2.running-mean" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.bn2.running-var" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("layer3.5.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer3.5.bn3.running-mean" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer3.5.bn3.running-var" (1024) float32 (1.0 1.0 1.0 1.0) 1024.0 (1.0 1.0 1.0 1.0) -0.1387735119359793)
  ("layer3.5.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.0.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.bn3.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.bn3.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.0.shortcut.1.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.0.shortcut.1.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.0.shortcut.1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.1.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.1.bn3.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.1.bn3.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.1.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.2.bn1.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.bn1.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.2.bn2.running-mean" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.bn2.running-var" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("layer4.2.bn2.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("layer4.2.bn3.running-mean" (2048) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("layer4.2.bn3.running-var" (2048) float32 (1.0 1.0 1.0 1.0) 2048.0 (1.0 1.0 1.0 1.0) -0.2613906764659768)
  ("layer4.2.bn3.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/vgg (VGG16Features)
 (next-draw 0.33359572291374207 -1.1973744630813599)
 (hparams)
 (descendants
  "features"
  "features.0"
  "features.1"
  "features.2"
  "features.3"
  "features.4"
  "features.5"
  "features.6"
  "features.7"
  "features.8"
  "features.9"
  "features.10"
  "features.11"
  "features.12"
  "features.13"
  "features.14"
  "features.15"
  "features.16"
  "features.17"
  "features.18"
  "features.19"
  "features.20"
  "features.21"
  "features.22"
  "features.23"
  "features.24"
  "features.25"
  "features.26"
  "features.27"
  "features.28"
  "features.29"
  "features.30")
 (parameters
  "features.0.weight"
  "features.0.bias"
  "features.2.weight"
  "features.2.bias"
  "features.5.weight"
  "features.5.bias"
  "features.7.weight"
  "features.7.bias"
  "features.10.weight"
  "features.10.bias"
  "features.12.weight"
  "features.12.bias"
  "features.14.weight"
  "features.14.bias"
  "features.17.weight"
  "features.17.bias"
  "features.19.weight"
  "features.19.bias"
  "features.21.weight"
  "features.21.bias"
  "features.24.weight"
  "features.24.bias"
  "features.26.weight"
  "features.26.bias"
  "features.28.weight"
  "features.28.bias")
 (state
  ("features.0.weight" (64 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -1.9938678685066407 (-0.03609051927924156 0.038067735731601715 0.17149166762828827 -0.11498607695102692) 2.633845021493885)
  ("features.0.bias" (64) float32 (0.059464603662490845 -0.15467296540737152 0.03021763637661934 0.15854258835315704) 0.22076681395992637 (-0.18501058220863342 0.1075703352689743 0.013074507936835289 0.15341633558273315) 0.41214937610597996)
  ("features.2.weight" (64 64 3 3) float32 (0.03315545246005058 0.021864717826247215 0.016674762591719627 -0.010813221335411072) 5.1516076588598025 (0.03322456777095795 -0.031792640686035156 -0.006472249981015921 -0.03294512256979942) 4.980967572272156)
  ("features.2.bias" (64) float32 (-0.001543243764899671 0.02725972793996334 -0.04004177078604698 -0.013079151511192322) 0.0412821777863428 (-0.014065861701965332 -0.014174814336001873 0.0027111023664474487 0.022047236561775208) 0.029189099780342703)
  ("features.5.weight" (128 64 3 3) float32 (-0.002972255228087306 -0.02805263362824917 -0.03464486449956894 0.033104315400123596) -0.7119680220232567 (-0.027602016925811768 0.01775588095188141 -0.033439427614212036 0.023939620703458786) 3.2992068162869526)
  ("features.5.bias" (128) float32 (-0.018375784158706665 -0.041318707168102264 -0.025635238736867905 0.013872827403247356) -0.0940409714312409 (-0.04025309532880783 0.030976122245192528 -0.01850983500480652 0.03471842035651207) -0.06582637856037249)
  ("features.7.weight" (128 128 3 3) float32 (0.0066726328805089 -0.01460119616240263 0.003495965152978897 0.006427309941500425) 0.4160949226150308 (-0.003203536383807659 0.007831488735973835 -0.015909163281321526 -0.022895442321896553) 8.385799874072793)
  ("features.7.bias" (128) float32 (-0.014831743203103542 0.023939121514558792 -0.0003824615851044655 0.0004800245224032551) -0.14433989729513996 (-0.02477107010781765 -0.02871635928750038 -1.960882218554616e-5 -0.0175376795232296) -0.20088366440990407)
  ("features.10.weight" (256 128 3 3) float32 (-0.024911826476454735 -0.0046412707306444645 -0.0228276364505291 -0.011661934666335583) 10.021867931390359 (0.016235394403338432 -0.00938919372856617 -0.011057615280151367 0.020887522026896477) 1.7747757961929262)
  ("features.10.bias" (256) float32 (-0.008938598446547985 -0.004803079646080732 0.02264556847512722 -0.01972726173698902) -0.027212711262109224 (-0.021568987518548965 -0.021174201741814613 0.014108001254498959 -0.01703282631933689) -0.0024808371998398526)
  ("features.12.weight" (256 256 3 3) float32 (-0.0006313647027127445 -0.004533290863037109 0.019859379157423973 -0.00937794428318739) -4.516189411485648 (-0.002259972272440791 0.0053037479519844055 -0.01981278881430626 -0.0025311908684670925) 1.1982534528923463)
  ("features.12.bias" (256) float32 (0.00042308372212573886 -0.008496875874698162 0.005097044166177511 0.00016817203140817583) 0.04930938800316653 (-0.018047623336315155 -0.00689832866191864 0.006306770257651806 0.014781534671783447) 0.021642611879959694)
  ("features.14.weight" (256 256 3 3) float32 (-0.006947286427021027 -0.015637479722499847 0.011211889795958996 -0.01622055098414421) -6.435395693186582 (-0.0019738897681236267 0.01889762654900551 0.012348970398306847 -0.01098892092704773) -10.10122197398682)
  ("features.14.bias" (256) float32 (0.0162079818546772 -0.007417959626764059 -0.00044443458318710327 0.0019227266311645508) 0.1332029904860974 (-0.009818000718951225 -0.006837166845798492 -0.00817900151014328 -0.020310554653406143) 0.14887319737826707)
  ("features.17.weight" (512 256 3 3) float32 (0.00456536840647459 -0.0038619365077465773 -0.01133749634027481 -0.004851554986089468) 21.817345806516276 (-0.020188724622130394 0.005178526043891907 0.016399046406149864 -9.845694148680195e-5) -2.5652851275158994)
  ("features.17.bias" (512) float32 (0.0020307551603764296 0.012485861778259277 -0.013696469366550446 -0.006978360470384359) 0.353006061832275 (-0.0030459314584732056 0.009843702428042889 -0.009693513624370098 0.012116065248847008) 0.016165873077345086)
  ("features.19.weight" (512 512 3 3) float32 (-0.00797800999134779 -0.01150208618491888 -0.004633847624063492 -0.012530164793133736) 3.8785567041977558 (0.0040947929956018925 -0.0043177916668355465 0.007411191239953041 0.00028419794398359954) 0.9131850409779538)
  ("features.19.bias" (512) float32 (0.002379056066274643 0.005399127025157213 0.008656472899019718 0.005947678815573454) 0.2366698480091145 (0.013250192627310753 0.0037371786311268806 0.014178389683365822 0.005578915122896433) -0.08676492481963055)
  ("features.21.weight" (512 512 3 3) float32 (0.0028376139234751463 0.013399668969213963 -0.0030755556654185057 -0.010547212325036526) -18.638116909269055 (-0.004333121236413717 -0.005352253094315529 -0.0071706646122038364 -0.0002223878400400281) 7.6638969468196585)
  ("features.21.bias" (512) float32 (0.005626186262816191 0.0055749425664544106 -0.0029035666957497597 -0.0006521996692754328) -0.1864395425945986 (-0.006992311682552099 -0.010285901837050915 0.009460872039198875 0.0017485041171312332) 0.11946804305164749)
  ("features.24.weight" (512 512 3 3) float32 (0.004687200300395489 0.009831174276769161 -0.012388987466692924 0.004659479949623346) -6.409983112592352 (-0.008063648827373981 0.002536847023293376 0.0049032061360776424 0.00641840323805809) -9.65967100008178)
  ("features.24.bias" (512) float32 (-0.004616132006049156 -0.006650772877037525 0.014023939147591591 -0.014533326029777527) 0.14636436558066634 (-0.00044302307651378214 -0.005338068585842848 0.00423415657132864 -0.00035574575304053724) 0.08580578804489875)
  ("features.26.weight" (512 512 3 3) float32 (0.0023620673455297947 -0.0054870788007974625 0.011724952608346939 -0.008755280636250973) 8.179497155892552 (-0.00202201958745718 -0.0072278594598174095 0.0033491028007119894 0.002228186232969165) 12.728018041504601)
  ("features.26.bias" (512) float32 (0.010800865478813648 0.012690393254160881 0.008930242620408535 -0.005536594428122044) -0.4143650081321084 (-3.5004715755349025e-5 0.0023952792398631573 0.006160597782582045 -0.0049085975624620914) 0.1707705468631952)
  ("features.28.weight" (512 512 3 3) float32 (-0.004909031558781862 -0.007269671186804771 0.012646790593862534 -0.004160499665886164) 14.21247647559958 (0.007776904851198196 -0.01119526568800211 -0.008733916096389294 -0.0073587046936154366) 0.11910878069928321)
  ("features.28.bias" (512) float32 (-0.0007953356252983212 -0.0025002616457641125 -0.0014630049699917436 -0.0015743867261335254) 0.11447657395001443 (-0.006919715087860823 -0.004244712647050619 -0.0104457912966609 0.003991986159235239) 0.17053372657115057))
 (frozen)
 (evaluating))
(torch/vision/vgg (vgg16-features)
 (next-draw 0.33359572291374207 -1.1973744630813599)
 (hparams)
 (descendants
  "features"
  "features.0"
  "features.1"
  "features.2"
  "features.3"
  "features.4"
  "features.5"
  "features.6"
  "features.7"
  "features.8"
  "features.9"
  "features.10"
  "features.11"
  "features.12"
  "features.13"
  "features.14"
  "features.15"
  "features.16"
  "features.17"
  "features.18"
  "features.19"
  "features.20"
  "features.21"
  "features.22"
  "features.23"
  "features.24"
  "features.25"
  "features.26"
  "features.27"
  "features.28"
  "features.29"
  "features.30")
 (parameters
  "features.0.weight"
  "features.0.bias"
  "features.2.weight"
  "features.2.bias"
  "features.5.weight"
  "features.5.bias"
  "features.7.weight"
  "features.7.bias"
  "features.10.weight"
  "features.10.bias"
  "features.12.weight"
  "features.12.bias"
  "features.14.weight"
  "features.14.bias"
  "features.17.weight"
  "features.17.bias"
  "features.19.weight"
  "features.19.bias"
  "features.21.weight"
  "features.21.bias"
  "features.24.weight"
  "features.24.bias"
  "features.26.weight"
  "features.26.bias"
  "features.28.weight"
  "features.28.bias")
 (state
  ("features.0.weight" (64 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -1.9938678685066407 (-0.03609051927924156 0.038067735731601715 0.17149166762828827 -0.11498607695102692) 2.633845021493885)
  ("features.0.bias" (64) float32 (0.059464603662490845 -0.15467296540737152 0.03021763637661934 0.15854258835315704) 0.22076681395992637 (-0.18501058220863342 0.1075703352689743 0.013074507936835289 0.15341633558273315) 0.41214937610597996)
  ("features.2.weight" (64 64 3 3) float32 (0.03315545246005058 0.021864717826247215 0.016674762591719627 -0.010813221335411072) 5.1516076588598025 (0.03322456777095795 -0.031792640686035156 -0.006472249981015921 -0.03294512256979942) 4.980967572272156)
  ("features.2.bias" (64) float32 (-0.001543243764899671 0.02725972793996334 -0.04004177078604698 -0.013079151511192322) 0.0412821777863428 (-0.014065861701965332 -0.014174814336001873 0.0027111023664474487 0.022047236561775208) 0.029189099780342703)
  ("features.5.weight" (128 64 3 3) float32 (-0.002972255228087306 -0.02805263362824917 -0.03464486449956894 0.033104315400123596) -0.7119680220232567 (-0.027602016925811768 0.01775588095188141 -0.033439427614212036 0.023939620703458786) 3.2992068162869526)
  ("features.5.bias" (128) float32 (-0.018375784158706665 -0.041318707168102264 -0.025635238736867905 0.013872827403247356) -0.0940409714312409 (-0.04025309532880783 0.030976122245192528 -0.01850983500480652 0.03471842035651207) -0.06582637856037249)
  ("features.7.weight" (128 128 3 3) float32 (0.0066726328805089 -0.01460119616240263 0.003495965152978897 0.006427309941500425) 0.4160949226150308 (-0.003203536383807659 0.007831488735973835 -0.015909163281321526 -0.022895442321896553) 8.385799874072793)
  ("features.7.bias" (128) float32 (-0.014831743203103542 0.023939121514558792 -0.0003824615851044655 0.0004800245224032551) -0.14433989729513996 (-0.02477107010781765 -0.02871635928750038 -1.960882218554616e-5 -0.0175376795232296) -0.20088366440990407)
  ("features.10.weight" (256 128 3 3) float32 (-0.024911826476454735 -0.0046412707306444645 -0.0228276364505291 -0.011661934666335583) 10.021867931390359 (0.016235394403338432 -0.00938919372856617 -0.011057615280151367 0.020887522026896477) 1.7747757961929262)
  ("features.10.bias" (256) float32 (-0.008938598446547985 -0.004803079646080732 0.02264556847512722 -0.01972726173698902) -0.027212711262109224 (-0.021568987518548965 -0.021174201741814613 0.014108001254498959 -0.01703282631933689) -0.0024808371998398526)
  ("features.12.weight" (256 256 3 3) float32 (-0.0006313647027127445 -0.004533290863037109 0.019859379157423973 -0.00937794428318739) -4.516189411485648 (-0.002259972272440791 0.0053037479519844055 -0.01981278881430626 -0.0025311908684670925) 1.1982534528923463)
  ("features.12.bias" (256) float32 (0.00042308372212573886 -0.008496875874698162 0.005097044166177511 0.00016817203140817583) 0.04930938800316653 (-0.018047623336315155 -0.00689832866191864 0.006306770257651806 0.014781534671783447) 0.021642611879959694)
  ("features.14.weight" (256 256 3 3) float32 (-0.006947286427021027 -0.015637479722499847 0.011211889795958996 -0.01622055098414421) -6.435395693186582 (-0.0019738897681236267 0.01889762654900551 0.012348970398306847 -0.01098892092704773) -10.10122197398682)
  ("features.14.bias" (256) float32 (0.0162079818546772 -0.007417959626764059 -0.00044443458318710327 0.0019227266311645508) 0.1332029904860974 (-0.009818000718951225 -0.006837166845798492 -0.00817900151014328 -0.020310554653406143) 0.14887319737826707)
  ("features.17.weight" (512 256 3 3) float32 (0.00456536840647459 -0.0038619365077465773 -0.01133749634027481 -0.004851554986089468) 21.817345806516276 (-0.020188724622130394 0.005178526043891907 0.016399046406149864 -9.845694148680195e-5) -2.5652851275158994)
  ("features.17.bias" (512) float32 (0.0020307551603764296 0.012485861778259277 -0.013696469366550446 -0.006978360470384359) 0.353006061832275 (-0.0030459314584732056 0.009843702428042889 -0.009693513624370098 0.012116065248847008) 0.016165873077345086)
  ("features.19.weight" (512 512 3 3) float32 (-0.00797800999134779 -0.01150208618491888 -0.004633847624063492 -0.012530164793133736) 3.8785567041977558 (0.0040947929956018925 -0.0043177916668355465 0.007411191239953041 0.00028419794398359954) 0.9131850409779538)
  ("features.19.bias" (512) float32 (0.002379056066274643 0.005399127025157213 0.008656472899019718 0.005947678815573454) 0.2366698480091145 (0.013250192627310753 0.0037371786311268806 0.014178389683365822 0.005578915122896433) -0.08676492481963055)
  ("features.21.weight" (512 512 3 3) float32 (0.0028376139234751463 0.013399668969213963 -0.0030755556654185057 -0.010547212325036526) -18.638116909269055 (-0.004333121236413717 -0.005352253094315529 -0.0071706646122038364 -0.0002223878400400281) 7.6638969468196585)
  ("features.21.bias" (512) float32 (0.005626186262816191 0.0055749425664544106 -0.0029035666957497597 -0.0006521996692754328) -0.1864395425945986 (-0.006992311682552099 -0.010285901837050915 0.009460872039198875 0.0017485041171312332) 0.11946804305164749)
  ("features.24.weight" (512 512 3 3) float32 (0.004687200300395489 0.009831174276769161 -0.012388987466692924 0.004659479949623346) -6.409983112592352 (-0.008063648827373981 0.002536847023293376 0.0049032061360776424 0.00641840323805809) -9.65967100008178)
  ("features.24.bias" (512) float32 (-0.004616132006049156 -0.006650772877037525 0.014023939147591591 -0.014533326029777527) 0.14636436558066634 (-0.00044302307651378214 -0.005338068585842848 0.00423415657132864 -0.00035574575304053724) 0.08580578804489875)
  ("features.26.weight" (512 512 3 3) float32 (0.0023620673455297947 -0.0054870788007974625 0.011724952608346939 -0.008755280636250973) 8.179497155892552 (-0.00202201958745718 -0.0072278594598174095 0.0033491028007119894 0.002228186232969165) 12.728018041504601)
  ("features.26.bias" (512) float32 (0.010800865478813648 0.012690393254160881 0.008930242620408535 -0.005536594428122044) -0.4143650081321084 (-3.5004715755349025e-5 0.0023952792398631573 0.006160597782582045 -0.0049085975624620914) 0.1707705468631952)
  ("features.28.weight" (512 512 3 3) float32 (-0.004909031558781862 -0.007269671186804771 0.012646790593862534 -0.004160499665886164) 14.21247647559958 (0.007776904851198196 -0.01119526568800211 -0.008733916096389294 -0.0073587046936154366) 0.11910878069928321)
  ("features.28.bias" (512) float32 (-0.0007953356252983212 -0.0025002616457641125 -0.0014630049699917436 -0.0015743867261335254) 0.11447657395001443 (-0.006919715087860823 -0.004244712647050619 -0.0104457912966609 0.003991986159235239) 0.17053372657115057))
 (frozen)
 (evaluating))
(torch/vision/vit (PatchEmbed 3 8 4)
 (next-draw -0.0686807632446289 -2.2581727504730225)
 (hparams)
 (descendants
  "proj")
 (parameters
  "proj.weight"
  "proj.bias")
 (state
  ("proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041))
 (frozen)
 (evaluating))
(torch/vision/vit (VisionTransformer)
 (next-draw -0.3441781997680664 0.8931366801261902)
 (hparams)
 (descendants
  "patch-embed"
  "patch-embed.proj"
  "blocks"
  "blocks.0"
  "blocks.0.self-attn"
  "blocks.0.self-attn.query"
  "blocks.0.self-attn.key"
  "blocks.0.self-attn.value"
  "blocks.0.self-attn.out"
  "blocks.0.linear1"
  "blocks.0.dropout"
  "blocks.0.linear2"
  "blocks.0.norm1"
  "blocks.0.norm2"
  "blocks.0.dropout1"
  "blocks.0.dropout2"
  "blocks.1"
  "blocks.1.self-attn"
  "blocks.1.self-attn.query"
  "blocks.1.self-attn.key"
  "blocks.1.self-attn.value"
  "blocks.1.self-attn.out"
  "blocks.1.linear1"
  "blocks.1.dropout"
  "blocks.1.linear2"
  "blocks.1.norm1"
  "blocks.1.norm2"
  "blocks.1.dropout1"
  "blocks.1.dropout2"
  "blocks.2"
  "blocks.2.self-attn"
  "blocks.2.self-attn.query"
  "blocks.2.self-attn.key"
  "blocks.2.self-attn.value"
  "blocks.2.self-attn.out"
  "blocks.2.linear1"
  "blocks.2.dropout"
  "blocks.2.linear2"
  "blocks.2.norm1"
  "blocks.2.norm2"
  "blocks.2.dropout1"
  "blocks.2.dropout2"
  "blocks.3"
  "blocks.3.self-attn"
  "blocks.3.self-attn.query"
  "blocks.3.self-attn.key"
  "blocks.3.self-attn.value"
  "blocks.3.self-attn.out"
  "blocks.3.linear1"
  "blocks.3.dropout"
  "blocks.3.linear2"
  "blocks.3.norm1"
  "blocks.3.norm2"
  "blocks.3.dropout1"
  "blocks.3.dropout2"
  "blocks.4"
  "blocks.4.self-attn"
  "blocks.4.self-attn.query"
  "blocks.4.self-attn.key"
  "blocks.4.self-attn.value"
  "blocks.4.self-attn.out"
  "blocks.4.linear1"
  "blocks.4.dropout"
  "blocks.4.linear2"
  "blocks.4.norm1"
  "blocks.4.norm2"
  "blocks.4.dropout1"
  "blocks.4.dropout2"
  "blocks.5"
  "blocks.5.self-attn"
  "blocks.5.self-attn.query"
  "blocks.5.self-attn.key"
  "blocks.5.self-attn.value"
  "blocks.5.self-attn.out"
  "blocks.5.linear1"
  "blocks.5.dropout"
  "blocks.5.linear2"
  "blocks.5.norm1"
  "blocks.5.norm2"
  "blocks.5.dropout1"
  "blocks.5.dropout2"
  "blocks.6"
  "blocks.6.self-attn"
  "blocks.6.self-attn.query"
  "blocks.6.self-attn.key"
  "blocks.6.self-attn.value"
  "blocks.6.self-attn.out"
  "blocks.6.linear1"
  "blocks.6.dropout"
  "blocks.6.linear2"
  "blocks.6.norm1"
  "blocks.6.norm2"
  "blocks.6.dropout1"
  "blocks.6.dropout2"
  "blocks.7"
  "blocks.7.self-attn"
  "blocks.7.self-attn.query"
  "blocks.7.self-attn.key"
  "blocks.7.self-attn.value"
  "blocks.7.self-attn.out"
  "blocks.7.linear1"
  "blocks.7.dropout"
  "blocks.7.linear2"
  "blocks.7.norm1"
  "blocks.7.norm2"
  "blocks.7.dropout1"
  "blocks.7.dropout2"
  "blocks.8"
  "blocks.8.self-attn"
  "blocks.8.self-attn.query"
  "blocks.8.self-attn.key"
  "blocks.8.self-attn.value"
  "blocks.8.self-attn.out"
  "blocks.8.linear1"
  "blocks.8.dropout"
  "blocks.8.linear2"
  "blocks.8.norm1"
  "blocks.8.norm2"
  "blocks.8.dropout1"
  "blocks.8.dropout2"
  "blocks.9"
  "blocks.9.self-attn"
  "blocks.9.self-attn.query"
  "blocks.9.self-attn.key"
  "blocks.9.self-attn.value"
  "blocks.9.self-attn.out"
  "blocks.9.linear1"
  "blocks.9.dropout"
  "blocks.9.linear2"
  "blocks.9.norm1"
  "blocks.9.norm2"
  "blocks.9.dropout1"
  "blocks.9.dropout2"
  "blocks.10"
  "blocks.10.self-attn"
  "blocks.10.self-attn.query"
  "blocks.10.self-attn.key"
  "blocks.10.self-attn.value"
  "blocks.10.self-attn.out"
  "blocks.10.linear1"
  "blocks.10.dropout"
  "blocks.10.linear2"
  "blocks.10.norm1"
  "blocks.10.norm2"
  "blocks.10.dropout1"
  "blocks.10.dropout2"
  "blocks.11"
  "blocks.11.self-attn"
  "blocks.11.self-attn.query"
  "blocks.11.self-attn.key"
  "blocks.11.self-attn.value"
  "blocks.11.self-attn.out"
  "blocks.11.linear1"
  "blocks.11.dropout"
  "blocks.11.linear2"
  "blocks.11.norm1"
  "blocks.11.norm2"
  "blocks.11.dropout1"
  "blocks.11.dropout2"
  "norm")
 (parameters
  "cls-token"
  "pos-embed"
  "patch-embed.proj.weight"
  "patch-embed.proj.bias"
  "blocks.0.self-attn.query.weight"
  "blocks.0.self-attn.query.bias"
  "blocks.0.self-attn.key.weight"
  "blocks.0.self-attn.key.bias"
  "blocks.0.self-attn.value.weight"
  "blocks.0.self-attn.value.bias"
  "blocks.0.self-attn.out.weight"
  "blocks.0.self-attn.out.bias"
  "blocks.0.linear1.weight"
  "blocks.0.linear1.bias"
  "blocks.0.linear2.weight"
  "blocks.0.linear2.bias"
  "blocks.0.norm1.weight"
  "blocks.0.norm1.bias"
  "blocks.0.norm2.weight"
  "blocks.0.norm2.bias"
  "blocks.1.self-attn.query.weight"
  "blocks.1.self-attn.query.bias"
  "blocks.1.self-attn.key.weight"
  "blocks.1.self-attn.key.bias"
  "blocks.1.self-attn.value.weight"
  "blocks.1.self-attn.value.bias"
  "blocks.1.self-attn.out.weight"
  "blocks.1.self-attn.out.bias"
  "blocks.1.linear1.weight"
  "blocks.1.linear1.bias"
  "blocks.1.linear2.weight"
  "blocks.1.linear2.bias"
  "blocks.1.norm1.weight"
  "blocks.1.norm1.bias"
  "blocks.1.norm2.weight"
  "blocks.1.norm2.bias"
  "blocks.2.self-attn.query.weight"
  "blocks.2.self-attn.query.bias"
  "blocks.2.self-attn.key.weight"
  "blocks.2.self-attn.key.bias"
  "blocks.2.self-attn.value.weight"
  "blocks.2.self-attn.value.bias"
  "blocks.2.self-attn.out.weight"
  "blocks.2.self-attn.out.bias"
  "blocks.2.linear1.weight"
  "blocks.2.linear1.bias"
  "blocks.2.linear2.weight"
  "blocks.2.linear2.bias"
  "blocks.2.norm1.weight"
  "blocks.2.norm1.bias"
  "blocks.2.norm2.weight"
  "blocks.2.norm2.bias"
  "blocks.3.self-attn.query.weight"
  "blocks.3.self-attn.query.bias"
  "blocks.3.self-attn.key.weight"
  "blocks.3.self-attn.key.bias"
  "blocks.3.self-attn.value.weight"
  "blocks.3.self-attn.value.bias"
  "blocks.3.self-attn.out.weight"
  "blocks.3.self-attn.out.bias"
  "blocks.3.linear1.weight"
  "blocks.3.linear1.bias"
  "blocks.3.linear2.weight"
  "blocks.3.linear2.bias"
  "blocks.3.norm1.weight"
  "blocks.3.norm1.bias"
  "blocks.3.norm2.weight"
  "blocks.3.norm2.bias"
  "blocks.4.self-attn.query.weight"
  "blocks.4.self-attn.query.bias"
  "blocks.4.self-attn.key.weight"
  "blocks.4.self-attn.key.bias"
  "blocks.4.self-attn.value.weight"
  "blocks.4.self-attn.value.bias"
  "blocks.4.self-attn.out.weight"
  "blocks.4.self-attn.out.bias"
  "blocks.4.linear1.weight"
  "blocks.4.linear1.bias"
  "blocks.4.linear2.weight"
  "blocks.4.linear2.bias"
  "blocks.4.norm1.weight"
  "blocks.4.norm1.bias"
  "blocks.4.norm2.weight"
  "blocks.4.norm2.bias"
  "blocks.5.self-attn.query.weight"
  "blocks.5.self-attn.query.bias"
  "blocks.5.self-attn.key.weight"
  "blocks.5.self-attn.key.bias"
  "blocks.5.self-attn.value.weight"
  "blocks.5.self-attn.value.bias"
  "blocks.5.self-attn.out.weight"
  "blocks.5.self-attn.out.bias"
  "blocks.5.linear1.weight"
  "blocks.5.linear1.bias"
  "blocks.5.linear2.weight"
  "blocks.5.linear2.bias"
  "blocks.5.norm1.weight"
  "blocks.5.norm1.bias"
  "blocks.5.norm2.weight"
  "blocks.5.norm2.bias"
  "blocks.6.self-attn.query.weight"
  "blocks.6.self-attn.query.bias"
  "blocks.6.self-attn.key.weight"
  "blocks.6.self-attn.key.bias"
  "blocks.6.self-attn.value.weight"
  "blocks.6.self-attn.value.bias"
  "blocks.6.self-attn.out.weight"
  "blocks.6.self-attn.out.bias"
  "blocks.6.linear1.weight"
  "blocks.6.linear1.bias"
  "blocks.6.linear2.weight"
  "blocks.6.linear2.bias"
  "blocks.6.norm1.weight"
  "blocks.6.norm1.bias"
  "blocks.6.norm2.weight"
  "blocks.6.norm2.bias"
  "blocks.7.self-attn.query.weight"
  "blocks.7.self-attn.query.bias"
  "blocks.7.self-attn.key.weight"
  "blocks.7.self-attn.key.bias"
  "blocks.7.self-attn.value.weight"
  "blocks.7.self-attn.value.bias"
  "blocks.7.self-attn.out.weight"
  "blocks.7.self-attn.out.bias"
  "blocks.7.linear1.weight"
  "blocks.7.linear1.bias"
  "blocks.7.linear2.weight"
  "blocks.7.linear2.bias"
  "blocks.7.norm1.weight"
  "blocks.7.norm1.bias"
  "blocks.7.norm2.weight"
  "blocks.7.norm2.bias"
  "blocks.8.self-attn.query.weight"
  "blocks.8.self-attn.query.bias"
  "blocks.8.self-attn.key.weight"
  "blocks.8.self-attn.key.bias"
  "blocks.8.self-attn.value.weight"
  "blocks.8.self-attn.value.bias"
  "blocks.8.self-attn.out.weight"
  "blocks.8.self-attn.out.bias"
  "blocks.8.linear1.weight"
  "blocks.8.linear1.bias"
  "blocks.8.linear2.weight"
  "blocks.8.linear2.bias"
  "blocks.8.norm1.weight"
  "blocks.8.norm1.bias"
  "blocks.8.norm2.weight"
  "blocks.8.norm2.bias"
  "blocks.9.self-attn.query.weight"
  "blocks.9.self-attn.query.bias"
  "blocks.9.self-attn.key.weight"
  "blocks.9.self-attn.key.bias"
  "blocks.9.self-attn.value.weight"
  "blocks.9.self-attn.value.bias"
  "blocks.9.self-attn.out.weight"
  "blocks.9.self-attn.out.bias"
  "blocks.9.linear1.weight"
  "blocks.9.linear1.bias"
  "blocks.9.linear2.weight"
  "blocks.9.linear2.bias"
  "blocks.9.norm1.weight"
  "blocks.9.norm1.bias"
  "blocks.9.norm2.weight"
  "blocks.9.norm2.bias"
  "blocks.10.self-attn.query.weight"
  "blocks.10.self-attn.query.bias"
  "blocks.10.self-attn.key.weight"
  "blocks.10.self-attn.key.bias"
  "blocks.10.self-attn.value.weight"
  "blocks.10.self-attn.value.bias"
  "blocks.10.self-attn.out.weight"
  "blocks.10.self-attn.out.bias"
  "blocks.10.linear1.weight"
  "blocks.10.linear1.bias"
  "blocks.10.linear2.weight"
  "blocks.10.linear2.bias"
  "blocks.10.norm1.weight"
  "blocks.10.norm1.bias"
  "blocks.10.norm2.weight"
  "blocks.10.norm2.bias"
  "blocks.11.self-attn.query.weight"
  "blocks.11.self-attn.query.bias"
  "blocks.11.self-attn.key.weight"
  "blocks.11.self-attn.key.bias"
  "blocks.11.self-attn.value.weight"
  "blocks.11.self-attn.value.bias"
  "blocks.11.self-attn.out.weight"
  "blocks.11.self-attn.out.bias"
  "blocks.11.linear1.weight"
  "blocks.11.linear1.bias"
  "blocks.11.linear2.weight"
  "blocks.11.linear2.bias"
  "blocks.11.norm1.weight"
  "blocks.11.norm1.bias"
  "blocks.11.norm2.weight"
  "blocks.11.norm2.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("cls-token" (1 1 768) float32 (-0.02939443103969097 0.013504217378795147 -0.004954988602548838 -0.009520885534584522) -0.7418860293355465 (0.0034758576657623053 0.01868259720504284 -0.016181807965040207 -0.013610254041850567) -0.2662423641281803)
  ("pos-embed" (1 197 768) float32 (0.0021905226167291403 0.04188818484544754 0.010496187955141068 0.004171797540038824) -7.473306340922182 (-0.00504057202488184 0.01660875976085663 0.0407029427587986 -0.00937187671661377) 0.22619665482059226)
  ("patch-embed.proj.weight" (768 3 16 16) float32 (-0.00027015735395252705 0.019357239827513695 -0.029699083417654037 -0.02655591256916523) 16.00414258816946 (0.026874801144003868 -0.008370602503418922 0.015127916820347309 0.006498393137007952) 11.438906692716044)
  ("patch-embed.proj.bias" (768) float32 (0.03001413494348526 -0.0175625067204237 0.01643189787864685 0.023129450157284737) -0.20853369211909012 (-0.021209249272942543 0.00847895909100771 0.010299415327608585 0.0011347993277013302) 0.38893632813724666)
  ("blocks.0.self-attn.query.weight" (768 768) float32 (-0.00354932714253664 0.009317568503320217 0.0029563040006905794 -0.025792039930820465) -13.523359203796437 (-0.00401889206841588 -0.013477986678481102 -0.029787501320242882 0.005968364886939526) 0.06585708930983092)
  ("blocks.0.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.key.weight" (768 768) float32 (0.016150742769241333 0.002667777705937624 0.003974464256316423 0.002649611094966531) 9.69330024268639 (-0.006999243516474962 0.03244764357805252 -0.016196317970752716 -0.0018164240755140781) 1.1378296294645711)
  ("blocks.0.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.value.weight" (768 768) float32 (0.005313066765666008 0.029938336461782455 0.0341351144015789 0.019761862233281136) -37.58496924914823 (0.02263021655380726 -0.012725691311061382 -0.0056145647540688515 -0.02909449115395546) 3.898680408505688)
  ("blocks.0.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.out.weight" (768 768) float32 (-0.006341666914522648 0.026129433885216713 -0.03340333327651024 -0.005498154554516077) -4.033746316342219 (-0.028236720710992813 -0.012274960055947304 -0.016796696931123734 -0.010712928138673306) -12.208400398210733)
  ("blocks.0.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear1.weight" (3072 768) float32 (-0.01407617423683405 0.0024410018231719732 0.027071170508861542 -0.027687594294548035) 14.231712892114132 (0.028325743973255157 0.02779318206012249 0.026537863537669182 -0.003138128435239196) 13.323012790591815)
  ("blocks.0.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear2.weight" (768 3072) float32 (0.01038937084376812 -0.003302962752059102 -0.011252186261117458 -0.017063762992620468) 21.983867635134704 (-0.00963363517075777 -0.006170579697936773 0.0007390154642052948 0.007226245012134314) 19.903924670966447)
  ("blocks.0.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.0.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.0.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.query.weight" (768 768) float32 (0.0032400721684098244 -0.01234401110559702 -0.0007642789860256016 0.004190921317785978) 8.034243679972857 (0.01909697987139225 0.0138624906539917 0.026705393567681313 0.017338881269097328) 8.20340804128587)
  ("blocks.1.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.key.weight" (768 768) float32 (-0.03992221876978874 0.013381818309426308 0.007015307433903217 0.018191812559962273) 19.86610802651188 (-0.026398615911602974 -0.0049264575354754925 0.004579511471092701 0.0076782009564340115) -26.505558609741414)
  ("blocks.1.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.value.weight" (768 768) float32 (0.02629058249294758 0.006170894950628281 -0.019999468699097633 0.025598952546715736) 16.80932691970576 (0.004855346400290728 0.013380255550146103 0.01877875253558159 -0.008343059569597244) 4.1890388350149514)
  ("blocks.1.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.out.weight" (768 768) float32 (0.004134070128202438 -0.007401570677757263 0.018732886761426926 -0.002745650243014097) -25.885395747226163 (-0.020529750734567642 -0.019742608070373535 -0.015619812533259392 -0.0173773355782032) -12.977560305712462)
  ("blocks.1.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear1.weight" (3072 768) float32 (-0.00727948360145092 0.0017008744180202484 -0.01385072898119688 -0.02547118067741394) -60.903955970054646 (-0.012281334027647972 -0.02114959992468357 -0.02517293579876423 -0.008457140065729618) 12.355584055487823)
  ("blocks.1.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear2.weight" (768 3072) float32 (-0.008040889166295528 -0.004248784389346838 -0.007671226281672716 -0.010544595308601856) -39.5083930267934 (-0.005102206487208605 0.0012739994563162327 -0.01921834610402584 -0.029975077137351036) -11.533573847239662)
  ("blocks.1.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.1.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.1.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.query.weight" (768 768) float32 (-0.025277096778154373 0.043892115354537964 -0.014693619683384895 0.004718008916825056) 14.685069169863638 (0.013326962478458881 0.013438817113637924 -0.007024818565696478 -0.02113586664199829) -7.756786374256627)
  ("blocks.2.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.key.weight" (768 768) float32 (0.02311534993350506 -0.008972704410552979 -0.03087761066854 -0.029456105083227158) -21.135034061158322 (0.001085773459635675 0.02224515937268734 -0.010254737921059132 0.04389779642224312) -12.345015909700205)
  ("blocks.2.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.value.weight" (768 768) float32 (-0.008483430370688438 0.03804834932088852 -0.01021835021674633 0.020803242921829224) -0.39137751132639576 (-0.006062604021281004 0.011998158879578114 0.007703383453190327 0.010448499582707882) -6.334471459356077)
  ("blocks.2.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.out.weight" (768 768) float32 (-0.010346885770559311 0.014780945144593716 -0.026581749320030212 0.01354982703924179) 8.767789254808164 (-0.02845836989581585 -0.009992839768528938 -0.008554714731872082 0.026783155277371407) 21.149269260826152)
  ("blocks.2.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.linear1.weight" (3072 768) float32 (-0.007606422062963247 -0.02879195660352707 0.011630024760961533 0.000780653499532491) -10.412007482043677 (0.0032023105304688215 0.0157672967761755 0.0017356916796416044 0.01070790272206068) 15.74342610892161)
  ("blocks.2.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.linear2.weight" (768 3072) float32 (-0.003201710293069482 -0.034396033734083176 0.033744264394044876 -0.001164181623607874) -4.89871231826071 (-0.011546392925083637 0.019861068576574326 -0.010318143293261528 -0.021708067506551743) -29.696190522868914)
  ("blocks.2.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.2.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.2.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.query.weight" (768 768) float32 (-0.019933808594942093 -0.017512507736682892 0.01476423628628254 0.019243601709604263) -37.51098987760602 (0.019717160612344742 0.003673016093671322 0.0029389329720288515 0.0068745058961212635) 15.557340673883983)
  ("blocks.3.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.key.weight" (768 768) float32 (0.009605856612324715 -0.014374976977705956 0.014529400505125523 0.03987748920917511) -17.112949831404194 (-0.01928255334496498 0.03772282600402832 0.026047425344586372 -0.004448332358151674) -17.643800379359437)
  ("blocks.3.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.value.weight" (768 768) float32 (0.006027330178767443 0.002827325602993369 -0.018338721245527267 0.015984714031219482) -0.5464481059024884 (0.00310111278668046 0.025821605697274208 -0.0011231577955186367 0.0421457439661026) -2.5339645773421346)
  ("blocks.3.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.out.weight" (768 768) float32 (0.05272294580936432 -0.01347827073186636 0.005925638135522604 -0.01934231072664261) -30.152714204012668 (-0.009823146276175976 0.02363934926688671 -0.02506040595471859 -0.015358730219304562) 2.6628641026719717)
  ("blocks.3.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.linear1.weight" (3072 768) float32 (-0.011150149628520012 0.0029129611793905497 0.05198509618639946 0.018963927403092384) -8.054216241150534 (0.006638241931796074 0.0004459501360543072 -0.003789195092394948 0.03312503546476364) 42.184211930673406)
  ("blocks.3.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.linear2.weight" (768 3072) float32 (0.0033281068317592144 0.03606477007269859 -0.005414886400103569 -0.011518735438585281) -0.4914294309016185 (0.0008121400023810565 0.0033913764636963606 0.007267512381076813 0.006652978714555502) 33.3149290019301)
  ("blocks.3.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.3.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.3.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.query.weight" (768 768) float32 (-0.017536723986268044 0.008137654513120651 -0.020316636189818382 0.02080008201301098) -13.933308982795031 (0.02329079620540142 0.030634021386504173 -0.00940173864364624 -0.030219200998544693) -0.3035813063803108)
  ("blocks.4.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.key.weight" (768 768) float32 (0.0009623522055335343 -0.029042765498161316 0.008419136516749859 -0.034127019345760345) 5.542468685956326 (0.004246075171977282 0.011611861176788807 -0.014254399575293064 0.006624700967222452) 14.16802015735247)
  ("blocks.4.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.value.weight" (768 768) float32 (-0.015292242169380188 -0.0029573370702564716 0.010998109355568886 0.020816948264837265) 0.7954614594547706 (0.02019564062356949 -0.002986025530844927 -0.023180801421403885 -0.007784335408359766) -3.2297267116334716)
  ("blocks.4.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.out.weight" (768 768) float32 (0.04234171658754349 -0.006306709721684456 0.011372766457498074 0.015113200061023235) 1.2237008230764044 (-0.021100372076034546 -0.008773564361035824 0.02818634733557701 0.007927247323095798) -13.722899469065487)
  ("blocks.4.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.linear1.weight" (3072 768) float32 (-0.05433202162384987 0.014944897964596748 -0.02439192309975624 0.004783031530678272) 61.70075903563806 (-0.0038191475905478 0.027877680957317352 -0.02164415270090103 0.009469293989241123) 12.856372315255708)
  ("blocks.4.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.linear2.weight" (768 3072) float32 (0.011678168550133705 -0.05738289654254913 -0.01081605814397335 0.020961130037903786) 36.098168311443004 (0.018157226964831352 -0.002229320118203759 0.017688069492578506 0.007239546626806259) -13.038501469828772)
  ("blocks.4.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.4.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.4.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.query.weight" (768 768) float32 (0.01895354501903057 -0.00028198101790621877 -0.012533494271337986 -0.008030121214687824) 10.923889139173927 (-0.017224673181772232 -0.004474014043807983 0.020345577970147133 -0.024455159902572632) -10.056566619443053)
  ("blocks.5.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.key.weight" (768 768) float32 (0.006468025967478752 0.018945971503853798 -0.0001713291130727157 0.021226223558187485) -14.309006717976436 (0.0071746245957911015 0.031135493889451027 0.0006928875227458775 0.018915079534053802) 1.6960557187643264)
  ("blocks.5.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.value.weight" (768 768) float32 (-0.028396040201187134 0.0068721529096364975 0.009197353385388851 2.4334027330041863e-5) -6.272618687193585 (-0.029188327491283417 0.005114556290209293 0.002869900083169341 0.0017271655378863215) 13.537169000702203)
  ("blocks.5.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.out.weight" (768 768) float32 (-0.007152584847062826 0.03076893277466297 -0.008452889509499073 0.006343157030642033) -14.997665857544199 (-0.0033672982826828957 -0.013502572663128376 -0.01130362506955862 0.013738561421632767) -8.310547748100918)
  ("blocks.5.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.linear1.weight" (3072 768) float32 (-0.009976006112992764 0.014410233125090599 -0.023047909140586853 0.007857775315642357) 28.31899155483393 (-0.01735815405845642 -0.005145397037267685 0.029309820383787155 -0.03479308634996414) -13.659769666256839)
  ("blocks.5.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.linear2.weight" (768 3072) float32 (-0.02213086374104023 -0.01226813904941082 -0.005879314616322517 0.007833306677639484) -17.00248453273847 (0.010651037096977234 -0.042867887765169144 -0.006606638431549072 0.003944159485399723) -26.321469004460937)
  ("blocks.5.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.5.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.5.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.self-attn.query.weight" (768 768) float32 (-0.04823456332087517 0.01755712367594242 -0.00884757936000824 -0.06016624718904495) 16.995091819277288 (-0.025733353570103645 0.030624812468886375 0.001077685970813036 -0.01446473691612482) 6.457402938697825)
  ("blocks.6.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.self-attn.key.weight" (768 768) float32 (-0.05964083597064018 -0.009129091165959835 0.0069415513426065445 0.013345344923436642) 28.59156725479245 (-0.010233667679131031 -0.029517225921154022 -0.016308458521962166 -0.020534345880150795) 1.221682052691352)
  ("blocks.6.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.self-attn.value.weight" (768 768) float32 (-0.004665203392505646 -0.0030015285592526197 -0.030922962352633476 0.012520675547420979) 0.8509113030002027 (0.014752347022294998 -0.00975014828145504 0.021348394453525543 0.016965055838227272) 6.396142270677483)
  ("blocks.6.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.self-attn.out.weight" (768 768) float32 (-0.03259743005037308 -0.04223425313830376 -0.0016249469481408596 -0.02140081860125065) 6.028472701707009 (0.03726043924689293 -0.009948831982910633 -0.05361125245690346 -0.036695778369903564) 17.778363567229654)
  ("blocks.6.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.linear1.weight" (3072 768) float32 (0.02575637958943844 -0.004427527077496052 -0.00717806676402688 0.022230112925171852) 9.809621232218978 (-0.005521507002413273 0.003973840735852718 0.016212765127420425 0.02617538906633854) -30.181944539695262)
  ("blocks.6.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.linear2.weight" (768 3072) float32 (0.008786408230662346 0.023713400587439537 0.0015340592944994569 -0.00170098093803972) -64.37320444117786 (-0.017131246626377106 -0.009274636395275593 -0.01846991293132305 -0.01021913718432188) 19.585244377230957)
  ("blocks.6.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.6.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.6.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.6.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.self-attn.query.weight" (768 768) float32 (0.010428949259221554 0.017323000356554985 -0.00330157857388258 0.008361653424799442) 0.7036723763684591 (-0.0013150664744898677 -0.009198361076414585 -0.011055017821490765 0.01824808493256569) 3.4600655800750557)
  ("blocks.7.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.self-attn.key.weight" (768 768) float32 (-0.014588497579097748 0.00963906291872263 -0.011725934222340584 -0.01674448326230049) 5.833003837740719 (-0.0067229121923446655 0.019642509520053864 -0.0008232548134401441 0.013090163469314575) 8.98984798728661)
  ("blocks.7.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.self-attn.value.weight" (768 768) float32 (-0.0027314338367432356 -0.009393852204084396 -0.0040189470164477825 0.03504311665892601) 3.880243269135324 (-0.025979677215218544 -0.028843900188803673 0.016618989408016205 -0.04871129244565964) 0.7146342833847052)
  ("blocks.7.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.self-attn.out.weight" (768 768) float32 (0.03846004977822304 -0.00625532865524292 0.020359518006443977 0.0027880766429007053) -13.101379811426934 (-0.01130601018667221 -0.0366610549390316 -0.00404730997979641 0.0018486377084627748) -8.055951715446955)
  ("blocks.7.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.linear1.weight" (3072 768) float32 (0.0239596925675869 0.005747876595705748 0.009635809808969498 -0.0028268794994801283) 14.535927229253002 (0.0009012413793243468 0.0038285120390355587 0.00881953164935112 0.004257335793226957) 32.74336589536031)
  ("blocks.7.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.linear2.weight" (768 3072) float32 (-0.037282541394233704 0.03001517243683338 -0.00789174996316433 -0.004147691186517477) -14.313917735297428 (-0.0055922833271324635 0.015791786834597588 -0.04248903691768646 -0.021172255277633667) 5.376321619112015)
  ("blocks.7.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.7.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.7.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.7.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.self-attn.query.weight" (768 768) float32 (-0.03413749486207962 0.006496761925518513 -0.010339048691093922 0.01767619140446186) 4.259678825789827 (0.03956793248653412 0.04627779871225357 0.03748786821961403 0.01635465957224369) 2.689658457120154)
  ("blocks.8.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.self-attn.key.weight" (768 768) float32 (-0.002908050548285246 0.006709878798574209 -0.01692158728837967 -0.0006948637892492115) 16.549066749668885 (0.008866346441209316 -0.018051277846097946 -0.011986061930656433 0.013515617698431015) -8.793894823070664)
  ("blocks.8.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.self-attn.value.weight" (768 768) float32 (0.03440605849027634 -0.021058177575469017 -0.019839588552713394 -0.020198971033096313) 5.784393560626597 (0.0276613999158144 -0.006975770927965641 0.028004204854369164 0.00878310389816761) -4.825236156776062)
  ("blocks.8.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.self-attn.out.weight" (768 768) float32 (-0.0017554914811626077 0.005953819025307894 -0.011967301368713379 -0.031953535974025726) 0.9705772234377257 (-0.025372067466378212 0.007352766115218401 -0.009258927777409554 0.008344680070877075) 2.469191004794167)
  ("blocks.8.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.linear1.weight" (3072 768) float32 (-0.018395554274320602 0.00489280978217721 -0.008108808659017086 0.014934093691408634) 10.376854875094644 (0.00022538306075148284 0.010025221854448318 0.0010653695790097117 -0.030127190053462982) 11.937212568311363)
  ("blocks.8.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.linear2.weight" (768 3072) float32 (-0.014355332590639591 -0.008199376054108143 -0.01055075041949749 -0.01324196346104145) -3.698869060816678 (-0.0007610375760123134 7.735595136182383e-5 -0.019235750660300255 -0.005822456907480955) 21.846662904942107)
  ("blocks.8.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.8.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.8.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.8.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.self-attn.query.weight" (768 768) float32 (-0.014395673759281635 0.0021574555430561304 -0.01168449129909277 -0.01797320321202278) 15.771218407407602 (-0.020456820726394653 -0.007051208987832069 0.0013637181837111712 -0.019518012180924416) 13.616813449547067)
  ("blocks.9.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.self-attn.key.weight" (768 768) float32 (-0.006134490016847849 0.028224196285009384 -0.03409797325730324 0.02100885845720768) -29.859826286851625 (-0.0021281628869473934 0.006690675392746925 0.0049437894485890865 -0.007248017005622387) -16.325670524047492)
  ("blocks.9.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.self-attn.value.weight" (768 768) float32 (0.006953373551368713 -0.03023364767432213 0.014138828963041306 -0.038374654948711395) 2.6416904696901016 (-0.025240778923034668 0.00841363426297903 -0.005690441001206636 -0.016831399872899055) 12.77316378764924)
  ("blocks.9.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.self-attn.out.weight" (768 768) float32 (-0.01946246065199375 0.011051975190639496 0.009852363727986813 -0.026381395757198334) -4.59404090101242 (-0.005211233161389828 0.06097550690174103 -0.019272908568382263 -0.03214038163423538) -2.6168749411162544)
  ("blocks.9.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.linear1.weight" (3072 768) float32 (-0.019410423934459686 0.01629594713449478 0.005164496600627899 -0.01789374276995659) 12.776646190513773 (-0.018496209755539894 0.008543450385332108 -0.00577289704233408 -0.009769993834197521) 6.69129518058569)
  ("blocks.9.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.linear2.weight" (768 3072) float32 (-0.036490172147750854 0.013574033975601196 -0.05181914567947388 0.001903508440591395) 42.86595076351483 (-0.016008252277970314 -0.035813771188259125 -0.01604052446782589 0.01229447964578867) 17.93240813502747)
  ("blocks.9.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.9.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.9.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.9.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.self-attn.query.weight" (768 768) float32 (-0.040869392454624176 0.002043778309598565 0.04076242819428444 0.005482255481183529) -2.290713092163779 (0.001185475499369204 0.0038955414202064276 0.012117038480937481 0.014208760112524033) 1.069345319501032)
  ("blocks.10.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.self-attn.key.weight" (768 768) float32 (0.0037872556131333113 -0.009066268801689148 -0.034450989216566086 -0.023187564685940742) -17.452600015055715 (0.023907136172056198 -0.00039814107003621757 0.010621169582009315 -0.0008108866168186069) -6.495782919471879)
  ("blocks.10.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.self-attn.value.weight" (768 768) float32 (-0.0016749552451074123 -0.017283599823713303 0.017396628856658936 0.005025631282478571) 6.388331533896327 (-0.0020905982237309217 0.01170944795012474 0.0057194530963897705 -0.014326061122119427) 5.216650581186001)
  ("blocks.10.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.self-attn.out.weight" (768 768) float32 (0.029323872178792953 0.005184925626963377 0.014633916318416595 0.014523958787322044) 30.82477346570084 (0.008402402512729168 0.023952746763825417 -0.028231918811798096 -0.019801106303930283) -11.295995948011727)
  ("blocks.10.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.linear1.weight" (3072 768) float32 (0.012868465855717659 -0.012888090685009956 0.013251125812530518 0.03474738448858261) 50.768320472235175 (-0.03332493454217911 0.004586904309689999 0.026277147233486176 0.009116421453654766) -51.21350717455076)
  ("blocks.10.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.linear2.weight" (768 3072) float32 (-0.010217731818556786 0.009319824166595936 0.026165300980210304 -0.0042245048098266125) 28.97756996495109 (-0.01694187894463539 -0.0075216940604150295 -0.017339346930384636 -0.015125510282814503) 26.614260732465432)
  ("blocks.10.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.10.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.10.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.10.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.self-attn.query.weight" (768 768) float32 (-0.01608050987124443 0.038361869752407074 -0.017260748893022537 -0.0048110815696418285) -20.066241308148737 (0.032724980264902115 -0.020140446722507477 0.00854463130235672 -0.0038823061622679234) 0.2161664551016762)
  ("blocks.11.self-attn.query.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.self-attn.key.weight" (768 768) float32 (0.03390097990632057 0.01718851737678051 0.026074597612023354 -0.04211629927158356) 0.1673030078528197 (-0.027744978666305542 0.006939699873328209 -0.007848896086215973 -0.014257850125432014) -1.4173386028453479)
  ("blocks.11.self-attn.key.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.self-attn.value.weight" (768 768) float32 (0.025411423295736313 -0.027652068063616753 -0.011900663375854492 0.02166254073381424) 16.70807596513093 (0.00032430008286610246 -0.025710241869091988 0.001362077658995986 0.025436965748667717) -3.7957052707428565)
  ("blocks.11.self-attn.value.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.self-attn.out.weight" (768 768) float32 (-0.008389294147491455 -0.019602123647928238 0.015487773343920708 0.040287986397743225) 16.908185410102277 (-0.030121535062789917 -0.021626364439725876 -0.01963484287261963 0.0017480222741141915) -7.801793525916929)
  ("blocks.11.self-attn.out.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.linear1.weight" (3072 768) float32 (-0.021082540974020958 -0.027514809742569923 -0.011217436753213406 -0.020686229690909386) -55.67559049410002 (-0.0111070666462183 0.004114021081477404 -0.006217731162905693 0.02725176326930523) -27.419344970773285)
  ("blocks.11.linear1.bias" (3072) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.linear2.weight" (768 3072) float32 (0.031224582344293594 -0.03095593862235546 -0.03689252585172653 -0.04032530635595322) 4.220968086779466 (-0.02386460267007351 -0.01341242901980877 -0.024814404547214508 0.011885490268468857) -18.167064014827947)
  ("blocks.11.linear2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.norm1.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.11.norm1.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.11.norm2.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("blocks.11.norm2.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (768) float32 (1.0 1.0 1.0 1.0) 768.0 (1.0 1.0 1.0 1.0) 1.3491670322328218)
  ("norm.bias" (768) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/vit (VisionTransformer #:image-size 8 #:patch 4 #:width 8 #:depth 2 #:heads 2)
 (next-draw 0.7431971430778503 -0.28449538350105286)
 (hparams)
 (descendants
  "patch-embed"
  "patch-embed.proj"
  "blocks"
  "blocks.0"
  "blocks.0.self-attn"
  "blocks.0.self-attn.query"
  "blocks.0.self-attn.key"
  "blocks.0.self-attn.value"
  "blocks.0.self-attn.out"
  "blocks.0.linear1"
  "blocks.0.dropout"
  "blocks.0.linear2"
  "blocks.0.norm1"
  "blocks.0.norm2"
  "blocks.0.dropout1"
  "blocks.0.dropout2"
  "blocks.1"
  "blocks.1.self-attn"
  "blocks.1.self-attn.query"
  "blocks.1.self-attn.key"
  "blocks.1.self-attn.value"
  "blocks.1.self-attn.out"
  "blocks.1.linear1"
  "blocks.1.dropout"
  "blocks.1.linear2"
  "blocks.1.norm1"
  "blocks.1.norm2"
  "blocks.1.dropout1"
  "blocks.1.dropout2"
  "norm")
 (parameters
  "cls-token"
  "pos-embed"
  "patch-embed.proj.weight"
  "patch-embed.proj.bias"
  "blocks.0.self-attn.query.weight"
  "blocks.0.self-attn.query.bias"
  "blocks.0.self-attn.key.weight"
  "blocks.0.self-attn.key.bias"
  "blocks.0.self-attn.value.weight"
  "blocks.0.self-attn.value.bias"
  "blocks.0.self-attn.out.weight"
  "blocks.0.self-attn.out.bias"
  "blocks.0.linear1.weight"
  "blocks.0.linear1.bias"
  "blocks.0.linear2.weight"
  "blocks.0.linear2.bias"
  "blocks.0.norm1.weight"
  "blocks.0.norm1.bias"
  "blocks.0.norm2.weight"
  "blocks.0.norm2.bias"
  "blocks.1.self-attn.query.weight"
  "blocks.1.self-attn.query.bias"
  "blocks.1.self-attn.key.weight"
  "blocks.1.self-attn.key.bias"
  "blocks.1.self-attn.value.weight"
  "blocks.1.self-attn.value.bias"
  "blocks.1.self-attn.out.weight"
  "blocks.1.self-attn.out.bias"
  "blocks.1.linear1.weight"
  "blocks.1.linear1.bias"
  "blocks.1.linear2.weight"
  "blocks.1.linear2.bias"
  "blocks.1.norm1.weight"
  "blocks.1.norm1.bias"
  "blocks.1.norm2.weight"
  "blocks.1.norm2.bias"
  "norm.weight"
  "norm.bias")
 (state
  ("cls-token" (1 1 8) float32 (0.013847876340150833 -0.011289815418422222 0.049627918750047684 -0.03339359164237976) -0.01692439359612763 (-0.005562358535826206 0.003467538161203265 -0.027828024700284004 -0.005793936550617218) -0.006313427848538455)
  ("pos-embed" (1 5 8) float32 (0.0013724035816267133 -0.014293264597654343 0.017321385443210602 -0.013315597549080849) 0.09800169698428363 (-0.007399832829833031 0.015142438001930714 0.0063926647417247295 0.030661366879940033) -0.07987637323483834)
  ("patch-embed.proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("patch-embed.proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041)
  ("blocks.0.self-attn.query.weight" (8 8) float32 (0.016365347430109978 0.02502303570508957 -0.009141002781689167 -0.021716127172112465) -0.022264236031332985 (-0.004394095856696367 0.0003234744362998754 0.03960532695055008 0.030569566413760185) -0.02482530146421252)
  ("blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.key.weight" (8 8) float32 (-0.03801869973540306 0.007889625616371632 0.011610414832830429 0.0004117627104278654) -0.026812732241523918 (-0.020071491599082947 0.009512078016996384 0.0167530607432127 0.016747282817959785) 0.019804387176114303)
  ("blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.value.weight" (8 8) float32 (-0.015884576365351677 -0.007243395783007145 0.043217651546001434 0.006295340601354837) -0.1784767908975482 (-0.01466941088438034 0.009059825912117958 0.00649212347343564 -0.026149189099669456) -0.020952182860648413)
  ("blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.out.weight" (8 8) float32 (-0.012812066823244095 -0.00900200940668583 0.01545708067715168 0.02563626691699028) -0.30482245032908395 (-0.019676726311445236 0.01841895282268524 -0.002205302007496357 -0.03745858371257782) 0.14163847101691357)
  ("blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear1.weight" (32 8) float32 (-0.02449028752744198 -0.00550356088206172 0.019831020385026932 0.015778420493006706) 0.1880152691155672 (0.019662370905280113 -0.007570250891149044 -0.022255975753068924 0.02267169952392578) 0.0505476043192281)
  ("blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear2.weight" (8 32) float32 (-0.017177553847432137 0.008496000431478024 0.007283151615411043 0.02176552265882492) -0.11771537329332205 (-0.0021841933485120535 -0.024639133363962173 0.02166178449988365 -0.01740901730954647) 0.0220698939634415)
  ("blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.query.weight" (8 8) float32 (0.028354449197649956 -0.013588479720056057 -0.029574241489171982 0.00413413904607296) -0.10073795941752905 (0.0023850395809859037 0.04361675679683685 0.010413963347673416 -0.001537057221867144) -0.08117099031381347)
  ("blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.key.weight" (8 8) float32 (0.0346551388502121 -0.0020099699031561613 0.007887532003223896 -0.007519612088799477) -0.04092002454854082 (-0.03731698542833328 -0.009759364649653435 -0.020012175664305687 0.002865883754566312) -0.02287960784532335)
  ("blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.value.weight" (8 8) float32 (-0.018776381388306618 -0.012062122114002705 -0.003996274899691343 0.00603434257209301) -0.03025970461021643 (0.0011540179839357734 -0.018675943836569786 -0.01866176910698414 -0.023061342537403107) -0.10085553644250023)
  ("blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.out.weight" (8 8) float32 (0.02211800217628479 0.00328931980766356 0.014414715580642223 0.0033608763478696346) -0.28685772011522204 (0.008330130018293858 0.01943315379321575 -0.0036705227103084326 0.012314184568822384) 0.03845272071587386)
  ("blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear1.weight" (32 8) float32 (0.057749032974243164 -0.011843868531286716 0.015282005071640015 -0.008820638991892338) -0.16847301745292498 (0.015122484415769577 0.023561954498291016 -0.0075247930362820625 -0.0023757058661431074) 0.18732783530134528)
  ("blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear2.weight" (8 32) float32 (-0.008421805687248707 -0.03417426347732544 0.006792261265218258 -0.021096818149089813) 0.2656293963736971 (0.001578979892656207 -0.0033182832412421703 -0.01125694252550602 0.001966130919754505) 0.03797881574594373)
  ("blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/vit (VisionTransformer #:image-size 8 #:patch 4 #:width 8 #:depth 2 #:heads 2 #:classes 3)
 (next-draw -0.2484503537416458 0.5661718845367432)
 (hparams)
 (descendants
  "patch-embed"
  "patch-embed.proj"
  "blocks"
  "blocks.0"
  "blocks.0.self-attn"
  "blocks.0.self-attn.query"
  "blocks.0.self-attn.key"
  "blocks.0.self-attn.value"
  "blocks.0.self-attn.out"
  "blocks.0.linear1"
  "blocks.0.dropout"
  "blocks.0.linear2"
  "blocks.0.norm1"
  "blocks.0.norm2"
  "blocks.0.dropout1"
  "blocks.0.dropout2"
  "blocks.1"
  "blocks.1.self-attn"
  "blocks.1.self-attn.query"
  "blocks.1.self-attn.key"
  "blocks.1.self-attn.value"
  "blocks.1.self-attn.out"
  "blocks.1.linear1"
  "blocks.1.dropout"
  "blocks.1.linear2"
  "blocks.1.norm1"
  "blocks.1.norm2"
  "blocks.1.dropout1"
  "blocks.1.dropout2"
  "norm"
  "head")
 (parameters
  "cls-token"
  "pos-embed"
  "patch-embed.proj.weight"
  "patch-embed.proj.bias"
  "blocks.0.self-attn.query.weight"
  "blocks.0.self-attn.query.bias"
  "blocks.0.self-attn.key.weight"
  "blocks.0.self-attn.key.bias"
  "blocks.0.self-attn.value.weight"
  "blocks.0.self-attn.value.bias"
  "blocks.0.self-attn.out.weight"
  "blocks.0.self-attn.out.bias"
  "blocks.0.linear1.weight"
  "blocks.0.linear1.bias"
  "blocks.0.linear2.weight"
  "blocks.0.linear2.bias"
  "blocks.0.norm1.weight"
  "blocks.0.norm1.bias"
  "blocks.0.norm2.weight"
  "blocks.0.norm2.bias"
  "blocks.1.self-attn.query.weight"
  "blocks.1.self-attn.query.bias"
  "blocks.1.self-attn.key.weight"
  "blocks.1.self-attn.key.bias"
  "blocks.1.self-attn.value.weight"
  "blocks.1.self-attn.value.bias"
  "blocks.1.self-attn.out.weight"
  "blocks.1.self-attn.out.bias"
  "blocks.1.linear1.weight"
  "blocks.1.linear1.bias"
  "blocks.1.linear2.weight"
  "blocks.1.linear2.bias"
  "blocks.1.norm1.weight"
  "blocks.1.norm1.bias"
  "blocks.1.norm2.weight"
  "blocks.1.norm2.bias"
  "norm.weight"
  "norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("cls-token" (1 1 8) float32 (-0.005316907539963722 -0.027754299342632294 0.02284500189125538 -0.012430642731487751) 0.0009468726420891471 (-0.0239997748285532 0.0052084606140851974 0.04230125620961189 9.377836977364495e-5) 0.04033860035596383)
  ("pos-embed" (1 5 8) float32 (-0.00038409073022194207 -0.010202201083302498 0.000648367335088551 -0.02112017385661602) 0.18135673584765755 (0.0020978981629014015 0.00504028657451272 -0.04538154602050781 0.022357961162924767) 0.07129253349450679)
  ("patch-embed.proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("patch-embed.proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041)
  ("blocks.0.self-attn.query.weight" (8 8) float32 (-0.02087738923728466 0.01679988019168377 -0.02229592762887478 0.02045145444571972) -0.17963599308859557 (0.018480664119124413 0.035911109298467636 -0.014098292216658592 -0.006654136814177036) -0.0972054816214537)
  ("blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.key.weight" (8 8) float32 (-0.019644996151328087 -0.028375277295708656 0.010317793115973473 -0.015023207291960716) 0.2316775122017134 (0.0034620945807546377 0.0009852900402620435 0.008206361904740334 0.0006128439563326538) 0.10669778140167441)
  ("blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.value.weight" (8 8) float32 (0.051235444843769073 -0.04219669848680496 0.021576298400759697 0.019269976764917374) -0.40656000492163 (-0.021759502589702606 0.0010586234275251627 -0.004871071316301823 -0.030064288526773453) 0.07702841060459628)
  ("blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.out.weight" (8 8) float32 (-0.011340496130287647 0.026139263063669205 -0.018568452447652817 -0.016506411135196686) -0.2818879763362929 (-0.024229073897004128 -0.018079888075590134 0.007847193628549576 -0.003924136515706778) -0.07059532490501866)
  ("blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear1.weight" (32 8) float32 (0.034720148891210556 -0.0008331016870215535 -0.012519347481429577 -0.017731858417391777) 0.07520121999550611 (0.02676285058259964 0.008812230080366135 -0.0008268113015219569 0.013939637690782547) -0.061363274087406716)
  ("blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear2.weight" (8 32) float32 (-0.040740691125392914 -0.01077418215572834 0.035469166934490204 -0.021448129788041115) -0.5452223803858942 (-0.008062559179961681 -0.007961303927004337 0.00963897816836834 -0.021736958995461464) 0.16611157872902557)
  ("blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.query.weight" (8 8) float32 (-0.020786689594388008 0.018682099878787994 -0.024595875293016434 0.002346728928387165) -0.14033122640103102 (0.007881257683038712 -0.019054671749472618 0.009366996586322784 -0.012915043160319328) 0.00675004822410423)
  ("blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.key.weight" (8 8) float32 (0.03801519796252251 -0.001562647637911141 0.008833306841552258 0.01923045516014099) 0.058177018669084646 (-0.014489751309156418 -0.00020918027439620346 0.014802290126681328 -0.03432046249508858) -0.012704607733535118)
  ("blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.value.weight" (8 8) float32 (-0.01614854857325554 -0.021844279021024704 -0.018929120153188705 9.303175829700194e-6) -0.13422961100332031 (0.033693261444568634 -0.030493373051285744 -0.0411151684820652 -0.005996859632432461) 0.07163320254683049)
  ("blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.out.weight" (8 8) float32 (0.028493355959653854 0.0085721705108881 -0.034087441861629486 0.02515341155230999) 0.017806894829845987 (-0.0546577051281929 0.02646467462182045 0.004471214022487402 0.019529767334461212) 0.06863581337800805)
  ("blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear1.weight" (32 8) float32 (-0.028919968754053116 0.003355132881551981 -0.0026512062177062035 0.020442336797714233) 0.04770320008537965 (-0.012786916457116604 -0.002826620591804385 0.001479381462559104 0.020502842962741852) 0.03333358619130286)
  ("blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear2.weight" (8 32) float32 (3.6823137634200975e-5 -0.024130910634994507 0.034074779599905014 0.006432423368096352) 0.3940079635976872 (0.015736354514956474 -0.009437031112611294 -0.0027655118610709906 -0.02542172372341156) 0.10775221872800836)
  ("blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (3 8) float32 (0.013483956456184387 0.010244153439998627 -0.024890247732400894 0.0007108598947525024) 0.022825476815341972 (-0.007357457652688026 0.008816689252853394 0.025387534871697426 0.0018545187776908278) 0.09041683727873868)
  ("head.bias" (3) float32 (0.0 0.0 0.0) 0.0 (0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/vision/diffusion (TimeEmbedding 8)
 (next-draw -1.0283702611923218 -0.3536815345287323)
 (hparams)
 (descendants
  "fc1"
  "fc2")
 (parameters
  "fc1.weight"
  "fc1.bias"
  "fc2.weight"
  "fc2.bias")
 (state
  ("fc1.weight" (32 8) float32 (-0.0026469905860722065 0.18966144323349 -0.2909903824329376 -0.26019373536109924) -4.077082377509214 (0.2923599183559418 -0.10335056483745575 -0.2099025547504425 -0.13075776398181915) 1.9520882695208708)
  ("fc1.bias" (32) float32 (-0.3504238426685333 0.15959186851978302 -0.1697988659143448 -0.23594041168689728) -0.5934130419045687 (0.057572171092033386 0.2933165729045868 -0.11852545291185379 0.10414106398820877) 0.622206234497916)
  ("fc2.weight" (32 32) float32 (-0.04042462259531021 -0.007861461490392685 -0.1076648160815239 0.05978604033589363) 0.0873443415039219 (-0.1581466943025589 0.00876894686371088 0.17145222425460815 -0.03357740491628647) 2.247678904241245)
  ("fc2.bias" (32) float32 (-0.00744203757494688 -0.128462553024292 0.054272159934043884 0.11207348108291626) -0.4447960890829563 (-0.11127973347902298 0.04428282752633095 0.010815935209393501 0.15439391136169434) 0.256385317261947))
 (frozen)
 (evaluating))
(torch/vision/diffusion (ResBlock 32 32 8)
 (next-draw -0.7709640264511108 -0.3914472162723541)
 (hparams)
 (descendants
  "norm1"
  "conv1"
  "emb"
  "norm2"
  "drop"
  "conv2")
 (parameters
  "norm1.weight"
  "norm1.bias"
  "conv1.weight"
  "conv1.bias"
  "emb.weight"
  "emb.bias"
  "norm2.weight"
  "norm2.bias"
  "conv2.weight"
  "conv2.bias")
 (state
  ("norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv1.weight" (32 32 3 3) float32 (-0.0004411651170812547 0.031610243022441864 -0.048498399555683136 -0.04336562380194664) 0.9008763386100327 (0.010073799639940262 0.05758965015411377 0.020773639902472496 -0.005390546750277281) 2.8717098528286655)
  ("conv1.bias" (32) float32 (-0.023495681583881378 0.005719215143471956 -0.027582695707678795 0.009294195100665092) -0.11052979936357588 (0.005150380078703165 -0.01619684509932995 0.006154760718345642 0.04347285255789757) 0.20225828052606354)
  ("emb.weight" (32 8) float32 (0.152635395526886 -0.2932601273059845 0.18627798557281494 0.23017123341560364) 0.544318585190922 (0.07479417324066162 0.22069501876831055 0.2882395088672638 -0.007923733443021774) -1.43487208986762)
  ("emb.bias" (32) float32 (-0.07916324585676193 0.21145369112491608 0.03532538190484047 0.33837035298347473) 1.4707987967412919 (0.3486683666706085 0.037907592952251434 0.2688603103160858 -0.004239298403263092) -0.46829567725571697)
  ("norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (32 32 3 3) float32 (0.019216496497392654 -0.027549996972084045 -0.04685257375240326 -0.04522786661982536) 3.009494467865352 (0.00023804539523553103 -0.027772700414061546 0.015233514830470085 -0.023276643827557564) 2.4300193325024777)
  ("conv2.bias" (32) float32 (0.005928382743149996 0.004685682710260153 0.008238732814788818 0.03758616745471954) 0.2679575649090111 (0.01916254311800003 0.002139198360964656 -0.0500418096780777 -0.006451994180679321) 0.06142367512336941))
 (frozen)
 (evaluating))
(torch/vision/diffusion (ResBlock 32 64 8)
 (next-draw 0.34985384345054626 -0.13248755037784576)
 (hparams)
 (descendants
  "norm1"
  "conv1"
  "emb"
  "norm2"
  "drop"
  "conv2"
  "skip")
 (parameters
  "norm1.weight"
  "norm1.bias"
  "conv1.weight"
  "conv1.bias"
  "emb.weight"
  "emb.bias"
  "norm2.weight"
  "norm2.bias"
  "conv2.weight"
  "conv2.bias"
  "skip.weight"
  "skip.bias")
 (state
  ("norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv1.weight" (64 32 3 3) float32 (-0.0004411651170812547 0.031610243022441864 -0.048498399555683136 -0.04336562380194664) 4.584242174827068 (-0.05686654523015022 -0.028921518474817276 -0.048328906297683716 -0.034276507794857025) -2.6385906827413868)
  ("conv1.bias" (64) float32 (0.01759203150868416 -0.03656560927629471 -0.02315830998122692 -0.04136666655540466) -0.3946263305551838 (-0.045215755701065063 0.016654018312692642 0.007879640907049179 0.03982744365930557) 0.3176091735571121)
  ("emb.weight" (64 8) float32 (0.23276902735233307 -0.2725483775138855 0.31414860486984253 0.08670361340045929) -3.6720430938294157 (-0.17313013970851898 0.28317368030548096 -0.0316767692565918 0.13694922626018524) -3.5346963628688597)
  ("emb.bias" (64) float32 (0.1500408798456192 -0.22729331254959106 0.2947928309440613 0.230350524187088) 1.9120106037589721 (0.3518511652946472 0.08851689100265503 -0.20809946954250336 -0.1688908040523529) -1.5983389927954494)
  ("norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("conv2.weight" (64 64 3 3) float32 (0.023733651265501976 0.038871586322784424 -0.03809770196676254 -0.03391609340906143) 1.7461696614645916 (0.0036488971672952175 -0.010183444246649742 0.02346561849117279 -0.002906138775870204) 0.5267744367663341)
  ("conv2.bias" (64) float32 (-0.005094081163406372 -0.00762900710105896 0.002720783231779933 -0.008999383077025414) 0.40930325957015157 (0.036480166018009186 -0.001489425776526332 -0.035711195319890976 -0.021004116162657738) -0.07248592291599361)
  ("skip.weight" (64 32 1 1) float32 (-0.02891465462744236 -0.05786760151386261 0.10186062753200531 -0.09008342772722244) -10.929629632511933 (-0.015070701017975807 0.07531686127185822 0.04020828381180763 0.036485303193330765) -7.087364701352419)
  ("skip.bias" (64) float32 (0.037232398986816406 -0.028124675154685974 0.1380399614572525 0.1601092517375946) -0.3090603858581744 (-0.16312378644943237 -0.047218505293130875 0.15921851992607117 0.0003483226173557341) 0.9042238411008928))
 (frozen)
 (evaluating))
(torch/vision/diffusion (AttentionBlock 32)
 (next-draw 0.16624325513839722 -1.8358876705169678)
 (hparams)
 (descendants
  "norm"
  "q"
  "k"
  "v"
  "proj")
 (parameters
  "norm.weight"
  "norm.bias"
  "q.weight"
  "q.bias"
  "k.weight"
  "k.bias"
  "v.weight"
  "v.bias"
  "proj.weight"
  "proj.bias")
 (state
  ("norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("q.weight" (32 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -0.07515731389867142 (0.10067031532526016 -0.11044122278690338 -0.10258235037326813 0.07813498377799988) 2.0615226369708277)
  ("q.bias" (32) float32 (-0.012386031448841095 -0.16696535050868988 -0.10192679613828659 0.07168875634670258) -0.1352496650069952 (0.11226272583007813 0.12892860174179077 -0.1553744524717331 -0.01598474010825157) -0.5093582749650105)
  ("k.weight" (32 32) float32 (0.1451701819896698 0.0684632733464241 0.1489289402961731 -0.06058114022016525) -0.2927332590188598 (0.03085435926914215 -0.09075318276882172 0.03786320984363556 -0.08195770531892776) 1.9799275315920335)
  ("k.bias" (32) float32 (-0.06886421889066696 -0.1183372437953949 -0.14741410315036774 0.14107032120227814) -0.32286632899194956 (0.13142456114292145 0.11106343567371368 0.031750526279211044 -0.048350442200899124) -0.019520322117766303)
  ("v.weight" (32 32) float32 (0.0074528902769088745 0.15756000578403473 0.019170472398400307 -0.03483651950955391) -0.9484208127905731 (0.021492384374141693 -0.17097987234592438 0.035477425903081894 0.1686619073152542) -0.8139322169126028)
  ("v.bias" (32) float32 (0.05087213218212128 -0.0009401065181009471 -0.036646198481321335 0.046976666897535324) -0.5090504420222715 (-0.03474282845854759 0.08454299718141556 0.04482882097363472 -0.07653964310884476) 0.5190540323425799)
  ("proj.weight" (32 32) float32 (-0.1416846513748169 0.09569667279720306 -0.10620933771133423 -0.019552217796444893) -4.4927630993770435 (0.1407625526189804 -0.0976727306842804 0.167441263794899 0.05448470637202263) 0.9811377320330394)
  ("proj.bias" (32) float32 (-0.07660691440105438 0.10781237483024597 -0.15655215084552765 -0.11198640614748001) -0.542811406776309 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.029533832953309136))
 (frozen)
 (evaluating))
(torch/vision/diffusion (Downsample 32)
 (next-draw -0.06905891746282578 -0.47188735008239746)
 (hparams)
 (descendants
  "conv")
 (parameters
  "conv.weight"
  "conv.bias")
 (state
  ("conv.weight" (32 32 3 3) float32 (-0.0004411651170812547 0.031610243022441864 -0.048498399555683136 -0.04336562380194664) 0.9008763386100327 (0.010073799639940262 0.05758965015411377 0.020773639902472496 -0.005390546750277281) 2.8717098528286655)
  ("conv.bias" (32) float32 (-0.023495681583881378 0.005719215143471956 -0.027582695707678795 0.009294195100665092) -0.11052979936357588 (0.005150380078703165 -0.01619684509932995 0.006154760718345642 0.04347285255789757) 0.20225828052606354))
 (frozen)
 (evaluating))
(torch/vision/diffusion (Upsample 32)
 (next-draw -0.06905891746282578 -0.47188735008239746)
 (hparams)
 (descendants
  "conv")
 (parameters
  "conv.weight"
  "conv.bias")
 (state
  ("conv.weight" (32 32 3 3) float32 (-0.0004411651170812547 0.031610243022441864 -0.048498399555683136 -0.04336562380194664) 0.9008763386100327 (0.010073799639940262 0.05758965015411377 0.020773639902472496 -0.005390546750277281) 2.8717098528286655)
  ("conv.bias" (32) float32 (-0.023495681583881378 0.005719215143471956 -0.027582695707678795 0.009294195100665092) -0.11052979936357588 (0.005150380078703165 -0.01619684509932995 0.006154760718345642 0.04347285255789757) 0.20225828052606354))
 (frozen)
 (evaluating))
(torch/vision/diffusion (UNet)
 (next-draw -0.22061879932880402 -0.974177896976471)
 (hparams)
 (descendants
  "time"
  "time.fc1"
  "time.fc2"
  "in-conv"
  "downs"
  "downs.0"
  "downs.0.res"
  "downs.0.res.norm1"
  "downs.0.res.conv1"
  "downs.0.res.emb"
  "downs.0.res.norm2"
  "downs.0.res.drop"
  "downs.0.res.conv2"
  "downs.1"
  "downs.1.res"
  "downs.1.res.norm1"
  "downs.1.res.conv1"
  "downs.1.res.emb"
  "downs.1.res.norm2"
  "downs.1.res.drop"
  "downs.1.res.conv2"
  "downs.2"
  "downs.2.conv"
  "downs.3"
  "downs.3.res"
  "downs.3.res.norm1"
  "downs.3.res.conv1"
  "downs.3.res.emb"
  "downs.3.res.norm2"
  "downs.3.res.drop"
  "downs.3.res.conv2"
  "downs.3.res.skip"
  "downs.3.attn"
  "downs.3.attn.norm"
  "downs.3.attn.q"
  "downs.3.attn.k"
  "downs.3.attn.v"
  "downs.3.attn.proj"
  "downs.4"
  "downs.4.res"
  "downs.4.res.norm1"
  "downs.4.res.conv1"
  "downs.4.res.emb"
  "downs.4.res.norm2"
  "downs.4.res.drop"
  "downs.4.res.conv2"
  "downs.4.attn"
  "downs.4.attn.norm"
  "downs.4.attn.q"
  "downs.4.attn.k"
  "downs.4.attn.v"
  "downs.4.attn.proj"
  "downs.5"
  "downs.5.conv"
  "downs.6"
  "downs.6.res"
  "downs.6.res.norm1"
  "downs.6.res.conv1"
  "downs.6.res.emb"
  "downs.6.res.norm2"
  "downs.6.res.drop"
  "downs.6.res.conv2"
  "downs.7"
  "downs.7.res"
  "downs.7.res.norm1"
  "downs.7.res.conv1"
  "downs.7.res.emb"
  "downs.7.res.norm2"
  "downs.7.res.drop"
  "downs.7.res.conv2"
  "downs.8"
  "downs.8.conv"
  "downs.9"
  "downs.9.res"
  "downs.9.res.norm1"
  "downs.9.res.conv1"
  "downs.9.res.emb"
  "downs.9.res.norm2"
  "downs.9.res.drop"
  "downs.9.res.conv2"
  "downs.10"
  "downs.10.res"
  "downs.10.res.norm1"
  "downs.10.res.conv1"
  "downs.10.res.emb"
  "downs.10.res.norm2"
  "downs.10.res.drop"
  "downs.10.res.conv2"
  "mid1"
  "mid1.norm1"
  "mid1.conv1"
  "mid1.emb"
  "mid1.norm2"
  "mid1.drop"
  "mid1.conv2"
  "mid-attn"
  "mid-attn.norm"
  "mid-attn.q"
  "mid-attn.k"
  "mid-attn.v"
  "mid-attn.proj"
  "mid2"
  "mid2.norm1"
  "mid2.conv1"
  "mid2.emb"
  "mid2.norm2"
  "mid2.drop"
  "mid2.conv2"
  "ups"
  "ups.0"
  "ups.0.res"
  "ups.0.res.norm1"
  "ups.0.res.conv1"
  "ups.0.res.emb"
  "ups.0.res.norm2"
  "ups.0.res.drop"
  "ups.0.res.conv2"
  "ups.0.res.skip"
  "ups.1"
  "ups.1.res"
  "ups.1.res.norm1"
  "ups.1.res.conv1"
  "ups.1.res.emb"
  "ups.1.res.norm2"
  "ups.1.res.drop"
  "ups.1.res.conv2"
  "ups.1.res.skip"
  "ups.2"
  "ups.2.res"
  "ups.2.res.norm1"
  "ups.2.res.conv1"
  "ups.2.res.emb"
  "ups.2.res.norm2"
  "ups.2.res.drop"
  "ups.2.res.conv2"
  "ups.2.res.skip"
  "ups.3"
  "ups.3.conv"
  "ups.4"
  "ups.4.res"
  "ups.4.res.norm1"
  "ups.4.res.conv1"
  "ups.4.res.emb"
  "ups.4.res.norm2"
  "ups.4.res.drop"
  "ups.4.res.conv2"
  "ups.4.res.skip"
  "ups.5"
  "ups.5.res"
  "ups.5.res.norm1"
  "ups.5.res.conv1"
  "ups.5.res.emb"
  "ups.5.res.norm2"
  "ups.5.res.drop"
  "ups.5.res.conv2"
  "ups.5.res.skip"
  "ups.6"
  "ups.6.res"
  "ups.6.res.norm1"
  "ups.6.res.conv1"
  "ups.6.res.emb"
  "ups.6.res.norm2"
  "ups.6.res.drop"
  "ups.6.res.conv2"
  "ups.6.res.skip"
  "ups.7"
  "ups.7.conv"
  "ups.8"
  "ups.8.res"
  "ups.8.res.norm1"
  "ups.8.res.conv1"
  "ups.8.res.emb"
  "ups.8.res.norm2"
  "ups.8.res.drop"
  "ups.8.res.conv2"
  "ups.8.res.skip"
  "ups.8.attn"
  "ups.8.attn.norm"
  "ups.8.attn.q"
  "ups.8.attn.k"
  "ups.8.attn.v"
  "ups.8.attn.proj"
  "ups.9"
  "ups.9.res"
  "ups.9.res.norm1"
  "ups.9.res.conv1"
  "ups.9.res.emb"
  "ups.9.res.norm2"
  "ups.9.res.drop"
  "ups.9.res.conv2"
  "ups.9.res.skip"
  "ups.9.attn"
  "ups.9.attn.norm"
  "ups.9.attn.q"
  "ups.9.attn.k"
  "ups.9.attn.v"
  "ups.9.attn.proj"
  "ups.10"
  "ups.10.res"
  "ups.10.res.norm1"
  "ups.10.res.conv1"
  "ups.10.res.emb"
  "ups.10.res.norm2"
  "ups.10.res.drop"
  "ups.10.res.conv2"
  "ups.10.res.skip"
  "ups.10.attn"
  "ups.10.attn.norm"
  "ups.10.attn.q"
  "ups.10.attn.k"
  "ups.10.attn.v"
  "ups.10.attn.proj"
  "ups.11"
  "ups.11.conv"
  "ups.12"
  "ups.12.res"
  "ups.12.res.norm1"
  "ups.12.res.conv1"
  "ups.12.res.emb"
  "ups.12.res.norm2"
  "ups.12.res.drop"
  "ups.12.res.conv2"
  "ups.12.res.skip"
  "ups.13"
  "ups.13.res"
  "ups.13.res.norm1"
  "ups.13.res.conv1"
  "ups.13.res.emb"
  "ups.13.res.norm2"
  "ups.13.res.drop"
  "ups.13.res.conv2"
  "ups.13.res.skip"
  "ups.14"
  "ups.14.res"
  "ups.14.res.norm1"
  "ups.14.res.conv1"
  "ups.14.res.emb"
  "ups.14.res.norm2"
  "ups.14.res.drop"
  "ups.14.res.conv2"
  "ups.14.res.skip"
  "out-norm"
  "out-conv")
 (parameters
  "time.fc1.weight"
  "time.fc1.bias"
  "time.fc2.weight"
  "time.fc2.bias"
  "in-conv.weight"
  "in-conv.bias"
  "downs.0.res.norm1.weight"
  "downs.0.res.norm1.bias"
  "downs.0.res.conv1.weight"
  "downs.0.res.conv1.bias"
  "downs.0.res.emb.weight"
  "downs.0.res.emb.bias"
  "downs.0.res.norm2.weight"
  "downs.0.res.norm2.bias"
  "downs.0.res.conv2.weight"
  "downs.0.res.conv2.bias"
  "downs.1.res.norm1.weight"
  "downs.1.res.norm1.bias"
  "downs.1.res.conv1.weight"
  "downs.1.res.conv1.bias"
  "downs.1.res.emb.weight"
  "downs.1.res.emb.bias"
  "downs.1.res.norm2.weight"
  "downs.1.res.norm2.bias"
  "downs.1.res.conv2.weight"
  "downs.1.res.conv2.bias"
  "downs.2.conv.weight"
  "downs.2.conv.bias"
  "downs.3.res.norm1.weight"
  "downs.3.res.norm1.bias"
  "downs.3.res.conv1.weight"
  "downs.3.res.conv1.bias"
  "downs.3.res.emb.weight"
  "downs.3.res.emb.bias"
  "downs.3.res.norm2.weight"
  "downs.3.res.norm2.bias"
  "downs.3.res.conv2.weight"
  "downs.3.res.conv2.bias"
  "downs.3.res.skip.weight"
  "downs.3.res.skip.bias"
  "downs.3.attn.norm.weight"
  "downs.3.attn.norm.bias"
  "downs.3.attn.q.weight"
  "downs.3.attn.q.bias"
  "downs.3.attn.k.weight"
  "downs.3.attn.k.bias"
  "downs.3.attn.v.weight"
  "downs.3.attn.v.bias"
  "downs.3.attn.proj.weight"
  "downs.3.attn.proj.bias"
  "downs.4.res.norm1.weight"
  "downs.4.res.norm1.bias"
  "downs.4.res.conv1.weight"
  "downs.4.res.conv1.bias"
  "downs.4.res.emb.weight"
  "downs.4.res.emb.bias"
  "downs.4.res.norm2.weight"
  "downs.4.res.norm2.bias"
  "downs.4.res.conv2.weight"
  "downs.4.res.conv2.bias"
  "downs.4.attn.norm.weight"
  "downs.4.attn.norm.bias"
  "downs.4.attn.q.weight"
  "downs.4.attn.q.bias"
  "downs.4.attn.k.weight"
  "downs.4.attn.k.bias"
  "downs.4.attn.v.weight"
  "downs.4.attn.v.bias"
  "downs.4.attn.proj.weight"
  "downs.4.attn.proj.bias"
  "downs.5.conv.weight"
  "downs.5.conv.bias"
  "downs.6.res.norm1.weight"
  "downs.6.res.norm1.bias"
  "downs.6.res.conv1.weight"
  "downs.6.res.conv1.bias"
  "downs.6.res.emb.weight"
  "downs.6.res.emb.bias"
  "downs.6.res.norm2.weight"
  "downs.6.res.norm2.bias"
  "downs.6.res.conv2.weight"
  "downs.6.res.conv2.bias"
  "downs.7.res.norm1.weight"
  "downs.7.res.norm1.bias"
  "downs.7.res.conv1.weight"
  "downs.7.res.conv1.bias"
  "downs.7.res.emb.weight"
  "downs.7.res.emb.bias"
  "downs.7.res.norm2.weight"
  "downs.7.res.norm2.bias"
  "downs.7.res.conv2.weight"
  "downs.7.res.conv2.bias"
  "downs.8.conv.weight"
  "downs.8.conv.bias"
  "downs.9.res.norm1.weight"
  "downs.9.res.norm1.bias"
  "downs.9.res.conv1.weight"
  "downs.9.res.conv1.bias"
  "downs.9.res.emb.weight"
  "downs.9.res.emb.bias"
  "downs.9.res.norm2.weight"
  "downs.9.res.norm2.bias"
  "downs.9.res.conv2.weight"
  "downs.9.res.conv2.bias"
  "downs.10.res.norm1.weight"
  "downs.10.res.norm1.bias"
  "downs.10.res.conv1.weight"
  "downs.10.res.conv1.bias"
  "downs.10.res.emb.weight"
  "downs.10.res.emb.bias"
  "downs.10.res.norm2.weight"
  "downs.10.res.norm2.bias"
  "downs.10.res.conv2.weight"
  "downs.10.res.conv2.bias"
  "mid1.norm1.weight"
  "mid1.norm1.bias"
  "mid1.conv1.weight"
  "mid1.conv1.bias"
  "mid1.emb.weight"
  "mid1.emb.bias"
  "mid1.norm2.weight"
  "mid1.norm2.bias"
  "mid1.conv2.weight"
  "mid1.conv2.bias"
  "mid-attn.norm.weight"
  "mid-attn.norm.bias"
  "mid-attn.q.weight"
  "mid-attn.q.bias"
  "mid-attn.k.weight"
  "mid-attn.k.bias"
  "mid-attn.v.weight"
  "mid-attn.v.bias"
  "mid-attn.proj.weight"
  "mid-attn.proj.bias"
  "mid2.norm1.weight"
  "mid2.norm1.bias"
  "mid2.conv1.weight"
  "mid2.conv1.bias"
  "mid2.emb.weight"
  "mid2.emb.bias"
  "mid2.norm2.weight"
  "mid2.norm2.bias"
  "mid2.conv2.weight"
  "mid2.conv2.bias"
  "ups.0.res.norm1.weight"
  "ups.0.res.norm1.bias"
  "ups.0.res.conv1.weight"
  "ups.0.res.conv1.bias"
  "ups.0.res.emb.weight"
  "ups.0.res.emb.bias"
  "ups.0.res.norm2.weight"
  "ups.0.res.norm2.bias"
  "ups.0.res.conv2.weight"
  "ups.0.res.conv2.bias"
  "ups.0.res.skip.weight"
  "ups.0.res.skip.bias"
  "ups.1.res.norm1.weight"
  "ups.1.res.norm1.bias"
  "ups.1.res.conv1.weight"
  "ups.1.res.conv1.bias"
  "ups.1.res.emb.weight"
  "ups.1.res.emb.bias"
  "ups.1.res.norm2.weight"
  "ups.1.res.norm2.bias"
  "ups.1.res.conv2.weight"
  "ups.1.res.conv2.bias"
  "ups.1.res.skip.weight"
  "ups.1.res.skip.bias"
  "ups.2.res.norm1.weight"
  "ups.2.res.norm1.bias"
  "ups.2.res.conv1.weight"
  "ups.2.res.conv1.bias"
  "ups.2.res.emb.weight"
  "ups.2.res.emb.bias"
  "ups.2.res.norm2.weight"
  "ups.2.res.norm2.bias"
  "ups.2.res.conv2.weight"
  "ups.2.res.conv2.bias"
  "ups.2.res.skip.weight"
  "ups.2.res.skip.bias"
  "ups.3.conv.weight"
  "ups.3.conv.bias"
  "ups.4.res.norm1.weight"
  "ups.4.res.norm1.bias"
  "ups.4.res.conv1.weight"
  "ups.4.res.conv1.bias"
  "ups.4.res.emb.weight"
  "ups.4.res.emb.bias"
  "ups.4.res.norm2.weight"
  "ups.4.res.norm2.bias"
  "ups.4.res.conv2.weight"
  "ups.4.res.conv2.bias"
  "ups.4.res.skip.weight"
  "ups.4.res.skip.bias"
  "ups.5.res.norm1.weight"
  "ups.5.res.norm1.bias"
  "ups.5.res.conv1.weight"
  "ups.5.res.conv1.bias"
  "ups.5.res.emb.weight"
  "ups.5.res.emb.bias"
  "ups.5.res.norm2.weight"
  "ups.5.res.norm2.bias"
  "ups.5.res.conv2.weight"
  "ups.5.res.conv2.bias"
  "ups.5.res.skip.weight"
  "ups.5.res.skip.bias"
  "ups.6.res.norm1.weight"
  "ups.6.res.norm1.bias"
  "ups.6.res.conv1.weight"
  "ups.6.res.conv1.bias"
  "ups.6.res.emb.weight"
  "ups.6.res.emb.bias"
  "ups.6.res.norm2.weight"
  "ups.6.res.norm2.bias"
  "ups.6.res.conv2.weight"
  "ups.6.res.conv2.bias"
  "ups.6.res.skip.weight"
  "ups.6.res.skip.bias"
  "ups.7.conv.weight"
  "ups.7.conv.bias"
  "ups.8.res.norm1.weight"
  "ups.8.res.norm1.bias"
  "ups.8.res.conv1.weight"
  "ups.8.res.conv1.bias"
  "ups.8.res.emb.weight"
  "ups.8.res.emb.bias"
  "ups.8.res.norm2.weight"
  "ups.8.res.norm2.bias"
  "ups.8.res.conv2.weight"
  "ups.8.res.conv2.bias"
  "ups.8.res.skip.weight"
  "ups.8.res.skip.bias"
  "ups.8.attn.norm.weight"
  "ups.8.attn.norm.bias"
  "ups.8.attn.q.weight"
  "ups.8.attn.q.bias"
  "ups.8.attn.k.weight"
  "ups.8.attn.k.bias"
  "ups.8.attn.v.weight"
  "ups.8.attn.v.bias"
  "ups.8.attn.proj.weight"
  "ups.8.attn.proj.bias"
  "ups.9.res.norm1.weight"
  "ups.9.res.norm1.bias"
  "ups.9.res.conv1.weight"
  "ups.9.res.conv1.bias"
  "ups.9.res.emb.weight"
  "ups.9.res.emb.bias"
  "ups.9.res.norm2.weight"
  "ups.9.res.norm2.bias"
  "ups.9.res.conv2.weight"
  "ups.9.res.conv2.bias"
  "ups.9.res.skip.weight"
  "ups.9.res.skip.bias"
  "ups.9.attn.norm.weight"
  "ups.9.attn.norm.bias"
  "ups.9.attn.q.weight"
  "ups.9.attn.q.bias"
  "ups.9.attn.k.weight"
  "ups.9.attn.k.bias"
  "ups.9.attn.v.weight"
  "ups.9.attn.v.bias"
  "ups.9.attn.proj.weight"
  "ups.9.attn.proj.bias"
  "ups.10.res.norm1.weight"
  "ups.10.res.norm1.bias"
  "ups.10.res.conv1.weight"
  "ups.10.res.conv1.bias"
  "ups.10.res.emb.weight"
  "ups.10.res.emb.bias"
  "ups.10.res.norm2.weight"
  "ups.10.res.norm2.bias"
  "ups.10.res.conv2.weight"
  "ups.10.res.conv2.bias"
  "ups.10.res.skip.weight"
  "ups.10.res.skip.bias"
  "ups.10.attn.norm.weight"
  "ups.10.attn.norm.bias"
  "ups.10.attn.q.weight"
  "ups.10.attn.q.bias"
  "ups.10.attn.k.weight"
  "ups.10.attn.k.bias"
  "ups.10.attn.v.weight"
  "ups.10.attn.v.bias"
  "ups.10.attn.proj.weight"
  "ups.10.attn.proj.bias"
  "ups.11.conv.weight"
  "ups.11.conv.bias"
  "ups.12.res.norm1.weight"
  "ups.12.res.norm1.bias"
  "ups.12.res.conv1.weight"
  "ups.12.res.conv1.bias"
  "ups.12.res.emb.weight"
  "ups.12.res.emb.bias"
  "ups.12.res.norm2.weight"
  "ups.12.res.norm2.bias"
  "ups.12.res.conv2.weight"
  "ups.12.res.conv2.bias"
  "ups.12.res.skip.weight"
  "ups.12.res.skip.bias"
  "ups.13.res.norm1.weight"
  "ups.13.res.norm1.bias"
  "ups.13.res.conv1.weight"
  "ups.13.res.conv1.bias"
  "ups.13.res.emb.weight"
  "ups.13.res.emb.bias"
  "ups.13.res.norm2.weight"
  "ups.13.res.norm2.bias"
  "ups.13.res.conv2.weight"
  "ups.13.res.conv2.bias"
  "ups.13.res.skip.weight"
  "ups.13.res.skip.bias"
  "ups.14.res.norm1.weight"
  "ups.14.res.norm1.bias"
  "ups.14.res.conv1.weight"
  "ups.14.res.conv1.bias"
  "ups.14.res.emb.weight"
  "ups.14.res.emb.bias"
  "ups.14.res.norm2.weight"
  "ups.14.res.norm2.bias"
  "ups.14.res.conv2.weight"
  "ups.14.res.conv2.bias"
  "ups.14.res.skip.weight"
  "ups.14.res.skip.bias"
  "out-norm.weight"
  "out-norm.bias"
  "out-conv.weight"
  "out-conv.bias")
 (state
  ("time.fc1.weight" (512 128) float32 (-0.0006617476465180516 0.0474153608083725 -0.0727475956082344 -0.06504843384027481) 2.7541739435876025 (-0.06651309877634048 -0.08480468392372131 -0.011287431232631207 0.0380406379699707) -3.386551699498)
  ("time.fc1.bias" (512) float32 (-0.08633621782064438 -0.07029038667678833 -0.05006851628422737 -0.06388352811336517) 0.1739991415233817 (-0.02764224261045456 0.036222539842128754 0.08313478529453278 -0.04082989692687988) -0.5076097073933861)
  ("time.fc2.weight" (512 512) float32 (0.0232551246881485 0.03463863953948021 0.026703858748078346 0.040528930723667145) 1.5188698563523673 (-0.02122560515999794 0.021015075966715813 -0.01959100365638733 0.021191198378801346) 2.7661946379689497)
  ("time.fc2.bias" (512) float32 (-0.031074965372681618 -0.006388540379703045 -0.03804846853017807 -0.0054946159943938255) 0.4159443579192157 (0.014398759230971336 0.03509864583611488 -0.03142189234495163 0.01906888373196125) -0.13445640111498888)
  ("in-conv.weight" (128 3 3 3) float32 (-0.07673432677984238 -0.11180595308542252 0.1865207999944687 0.009939849376678467) 9.501515864307294 (0.024390455335378647 -0.04767598584294319 0.1785620003938675 -0.010517364367842674) 0.3788884147667688)
  ("in-conv.bias" (128) float32 (0.10350249707698822 -0.04962264746427536 0.0565079040825367 0.12827050685882568) 1.0195835238555446 (-0.04136000573635101 0.07518786191940308 -0.14675600826740265 0.16873116791248322) 0.776241716727982)
  ("downs.0.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("downs.0.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv1.weight" (128 128 3 3) float32 (-0.009226735681295395 0.020039888098835945 -0.010427035391330719 -0.0004619224346242845) 8.89840772950251 (0.028523694723844528 -0.022031348198652267 -0.0031532375141978264 0.01138828881084919) -1.4271466729434388)
  ("downs.0.res.conv1.bias" (128) float32 (0.02755575440824032 0.0038013437297195196 -0.01472330279648304 -0.00317480624653399) 0.31664526598979137 (0.00406064186245203 0.0028068642131984234 0.027094164863228798 -0.01648855395615101) -0.038532480093858464)
  ("downs.0.res.emb.weight" (128 512) float32 (-0.02306612767279148 0.03612922504544258 -0.023929957300424576 -0.04179346188902855) -0.4894321112903981 (0.03988022729754448 0.03408185392618179 -0.017461085692048073 0.016323674470186234) 4.196401405323577)
  ("downs.0.res.emb.bias" (128) float32 (0.03672041371464729 0.04186138138175011 -0.006546975579112768 0.009161023423075676) -0.6356582690714276 (0.011764396913349628 -0.0250706784427166 -0.04054899141192436 0.004743306431919336) 0.048570209281630375)
  ("downs.0.res.norm2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("downs.0.res.norm2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv2.weight" (128 128 3 3) float32 (0.0020647565834224224 0.012982496991753578 0.02788952924311161 0.015337997116148472) 6.311646020480115 (-0.0014885424170643091 -0.027963504195213318 -0.009327167645096779 -0.0287375058978796) -2.5798482541242587)
  ("downs.0.res.conv2.bias" (128) float32 (-0.0278550386428833 0.011796821840107441 -0.014625578187406063 -0.0005483059212565422) 0.05013191941543482 (0.008203529752790928 0.01537746749818325 -0.01748589798808098 -0.01034516841173172) 0.07886244563449843)
  ("downs.1.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("downs.1.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.1.res.conv1.weight" (128 128 3 3) float32 (-0.01331612840294838 0.014582419767975807 0.028937147930264473 -0.01987486705183983) -4.194509786045117 (0.014986172318458557 0.015567721799015999 -0.00839514285326004 -0.02223908342421055) 8.577525488740662)
  ("downs.1.res.conv1.bias" (128) float32 (0.005471865646541119 0.015870217233896255 -0.02735791727900505 -0.008907862938940525) -0.12626131958677433 (-0.019241265952587128 0.00980463158339262 -0.016272597014904022 -0.022634519264101982) -0.044606140003452435)
  ("downs.1.res.emb.weight" (128 512) float32 (0.013465285301208496 -0.008267994970083237 -0.005798415746539831 0.026210112497210503) -1.4394471906789477 (-0.00668352609500289 0.040190190076828 -0.017778830602765083 0.034869879484176636) -4.49769336605192)
  ("downs.1.res.emb.bias" (128) float32 (-0.03265552595257759 -0.008137602359056473 0.04091641306877136 -0.00668535940349102) 0.18459001958399313 (0.007131657563149929 0.003912718500941992 0.0010430817492306232 0.015393841080367565) -0.07695751641219928)
  ("downs.1.res.norm2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("downs.1.res.norm2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.1.res.conv2.weight" (128 128 3 3) float32 (-0.020927688106894493 0.004742735531181097 0.025282559916377068 0.0003389519697520882) -2.7752691445832482 (0.026149854063987732 -0.008605227805674076 -0.00017213827231898904 -0.004430100787431002) -0.7782987777632986)
  ("downs.1.res.conv2.bias" (128) float32 (0.017097512260079384 -0.016283255070447922 0.011327478103339672 0.00027636392042040825) -0.049760242211050354 (0.00737416697666049 -0.023297429084777832 -0.0077215274795889854 0.017646169289946556) 0.07235135150753048)
  ("downs.2.conv.weight" (128 128 3 3) float32 (-0.020037559792399406 0.02677217312157154 0.028061101213097572 0.011378496885299683) -6.9909725437124735 (-0.011580376885831356 0.002416180446743965 0.021074235439300537 -0.003976003732532263) 4.671227639073225)
  ("downs.2.conv.bias" (128) float32 (0.0011097616516053677 -0.008522984571754932 -0.02173181064426899 0.028744390234351158) 0.27457749073801097 (0.018830368295311928 -0.006977473851293325 0.02586340345442295 -0.01913358084857464) -0.06557907786025505)
  ("downs.3.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("downs.3.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.3.res.conv1.weight" (256 128 3 3) float32 (-0.025400429964065552 -0.02068299613893032 0.01838253065943718 -0.023146742954850197) -2.682882508768884 (-0.026656556874513626 0.004214389715343714 0.02785121090710163 0.01807783730328083) -7.271676578942311)
  ("downs.3.res.conv1.bias" (256) float32 (-0.015995260328054428 0.01316144596785307 -0.010419248603284359 -0.02883564494550228) -0.08833289179165149 (-0.012580925598740578 0.0010192617774009705 -0.006312888581305742 0.01834961771965027) 0.05925354889507724)
  ("downs.3.res.emb.weight" (256 512) float32 (-0.03148464858531952 -0.013601246289908886 0.002852646168321371 -0.02381073497235775) 0.7688419520618481 (0.03586621582508087 -0.004522493574768305 0.04076339676976204 0.001781557803042233) 0.4590357069715649)
  ("downs.3.res.emb.bias" (256) float32 (-0.030292483046650887 -0.0023077086079865694 0.013356204144656658 -0.0109100965783) -0.24873247891446226 (-0.038895945996046066 -0.03527222201228142 0.02909918501973152 -0.04243803024291992) 0.0072171983421272234)
  ("downs.3.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.3.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.3.res.conv2.weight" (256 256 3 3) float32 (0.001795562682673335 0.015873169526457787 -0.019481679424643517 -0.01522073708474636) 10.586105105398854 (-0.011817604303359985 -0.005050679203122854 -0.009923222474753857 -0.01801214925944805) -1.7897640000969361)
  ("downs.3.res.conv2.bias" (256) float32 (-0.015209047123789787 -0.015428083948791027 0.013745586387813091 0.005504347383975983) 0.16047109579085372 (-0.01994636282324791 0.018491212278604507 -0.006640804465860128 0.0036407262086868286) -0.18059046389889583)
  ("downs.3.res.skip.weight" (256 128 1 1) float32 (-0.025397099554538727 -0.028903042897582054 0.07288546115159988 0.03827368840575218) 3.671175206146927 (0.04388957843184471 -0.02395596355199814 -0.06306172907352448 -0.017001710832118988) 0.7892797460237284)
  ("downs.3.res.skip.bias" (256) float32 (0.06591299176216125 -0.008391004987061024 -0.037947505712509155 -0.08383040875196457) 0.062493429835740244 (0.06934983283281326 0.05572213605046272 -0.08712825924158096 0.012582583352923393) 0.04696033932168132)
  ("downs.3.attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.3.attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.3.attn.q.weight" (256 256) float32 (0.021939128637313843 0.03729662299156189 0.040627434849739075 0.031860336661338806) 3.53106127679348 (0.007384397089481354 -0.0036162808537483215 0.0034541040658950806 0.01784491539001465) -0.6077399196933393)
  ("downs.3.attn.q.bias" (256) float32 (0.013969652354717255 -0.03958689421415329 0.05226454883813858 0.023613341152668) 0.16445500403642654 (-0.05641777813434601 0.01907641440629959 0.03479134291410446 -0.002949841320514679) 0.053755585509949355)
  ("downs.3.attn.k.weight" (256 256) float32 (-0.055252090096473694 0.013633131980895996 0.0071756914258003235 -0.0054812952876091) -8.213873505592346 (0.042653270065784454 -0.026396170258522034 0.0624755322933197 0.060202330350875854) -6.587450910738998)
  ("downs.3.attn.k.bias" (256) float32 (0.037969835102558136 0.011261828243732452 -0.01046925038099289 0.024940125644207) 0.08597051352262497 (0.043698012828826904 0.035912372171878815 0.03726371377706528 -0.03130382299423218) 0.1708479775108598)
  ("downs.3.attn.v.weight" (256 256) float32 (0.03517438471317291 0.05578043311834335 0.02873186767101288 -0.04791918396949768) -0.5943463817238808 (0.06241074949502945 -0.0034360140562057495 0.008920855820178986 -0.04831917583942413) 3.900237849628277)
  ("downs.3.attn.v.bias" (256) float32 (-0.03878910839557648 0.020108766853809357 0.04577258229255676 0.06174876540899277) 0.028097033500671387 (0.009172476828098297 -0.027046501636505127 -0.060041025280952454 -0.034736230969429016) 0.11188480963823573)
  ("downs.3.attn.proj.weight" (256 256) float32 (-0.014448024332523346 0.009088598191738129 -0.006367020308971405 0.026568703353405) 1.5925022065639496 (-0.026213958859443665 0.051880791783332825 -0.057455629110336304 0.041570357978343964) 3.606114227273353)
  ("downs.3.attn.proj.bias" (256) float32 (-0.03771185129880905 -0.04547294229269028 0.0310976505279541 -0.021579720079898834) 0.2587788328528404 (-0.043579377233982086 0.0024940073490142822 -0.011706389486789703 -0.060699693858623505) -0.18539861886217568)
  ("downs.4.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.4.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.4.res.conv1.weight" (256 256 3 3) float32 (0.015364624559879303 -0.014015178196132183 0.006161156110465527 -0.014481003396213055) -2.199936653852612 (0.017555229365825653 -0.013764021918177605 -0.0026559631805866957 -0.010439513251185417) 6.444790098582525)
  ("downs.4.res.conv1.bias" (256) float32 (0.0028247337322682142 0.0019547268748283386 0.006555942352861166 -0.008809156715869904) -0.16878685687697725 (-0.012084757909178734 -0.012043379247188568 -0.002363806124776602 0.020420599728822708) -0.20838803739600623)
  ("downs.4.res.emb.weight" (256 512) float32 (0.02752511575818062 -0.04208375886082649 -0.009699675254523754 -0.005776220001280308) -5.900577167880606 (-0.0057144854217767715 -0.012150272727012634 -0.03370504453778267 0.00965110119432211) 7.690130848692887)
  ("downs.4.res.emb.bias" (256) float32 (0.008890582248568535 -0.040410418063402176 0.009737449698150158 -0.04167933017015457) 0.2176418241870124 (-0.00763090793043375 0.002968671265989542 0.024019762873649597 -0.000672611000481993) 0.21648918921424823)
  ("downs.4.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.4.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.4.res.conv2.weight" (256 256 3 3) float32 (0.0066141835413873196 -0.00013314436364453286 -0.008317319676280022 0.01217702031135559) 8.282153962664166 (-0.005575776100158691 0.0052687725983560085 -0.00934243481606245 -0.01388140581548214) 0.6297206061715147)
  ("downs.4.res.conv2.bias" (256) float32 (0.01771438680589199 0.01849556714296341 -0.0019106989493593574 -0.013541549444198608) -0.23535514780087397 (0.006441866513341665 0.013864013366401196 -0.00590573251247406 -0.01957017555832863) 0.07925512330237221)
  ("downs.4.attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.4.attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.4.attn.q.weight" (256 256) float32 (0.03203677386045456 6.771087646484375e-5 -0.015358656644821167 -0.027671873569488525) -1.680419310927391 (0.06244648993015289 0.004815496504306793 0.03724471479654312 -0.014283239841461182) 2.201766090474224)
  ("downs.4.attn.q.bias" (256) float32 (0.024993151426315308 -0.045699119567871094 0.04052294045686722 0.041611239314079285) -0.7907325997948647 (-0.004710718989372253 -0.04481019079685211 -0.027940034866333008 -0.026263974606990814) 0.0749308031853055)
  ("downs.4.attn.k.weight" (256 256) float32 (0.04748351126909256 0.037313349545001984 -0.03538715839385986 -0.004113435745239258) -3.8301175609230995 (-0.053926385939121246 0.029383257031440735 0.01672600954771042 -0.05356523394584656) -2.960799770450925)
  ("downs.4.attn.k.bias" (256) float32 (0.04237183928489685 -0.013543739914894104 -0.008200086653232574 0.033893369138240814) 0.1424950808286667 (-0.02932935208082199 -0.008999407291412354 0.0271524116396904 -0.013475514948368073) 0.20632517302570352)
  ("downs.4.attn.v.weight" (256 256) float32 (0.02897959202528 -0.025058269500732422 -0.023565582931041718 -0.0397149994969368) 0.22014357894659042 (-0.012046627700328827 0.02601679414510727 -0.0063329413533210754 -0.01236484944820404) 3.727202177367237)
  ("downs.4.attn.v.bias" (256) float32 (-0.01649043709039688 0.022364526987075806 -0.022962532937526703 0.03442923724651337) -0.28486569970846176 (-0.03334755450487137 0.021636098623275757 -0.007706828415393829 -0.016159772872924805) 0.415067255287205)
  ("downs.4.attn.proj.weight" (256 256) float32 (0.00605243444442749 -0.049355246126651764 -0.0179172083735466 0.036939047276973724) 2.193797007203102 (-0.03235984593629837 0.05491677671670914 0.03737196326255798 0.055231109261512756) -1.7941149358896524)
  ("downs.4.attn.proj.bias" (256) float32 (-0.007336542010307312 -0.04419887810945511 -0.015581153333187103 -0.04670281708240509) 0.23797829449176788 (0.004740454256534576 0.04714926332235336 -0.02988673746585846 0.049623340368270874) 0.060250501348240865)
  ("downs.5.conv.weight" (256 256 3 3) float32 (-0.0018390144687145948 0.001092463731765747 0.0020603612065315247 0.012710869312286377) -3.817876523424708 (0.008192470297217369 0.003232727525755763 -0.009770269505679607 0.01712808385491371) -0.5196388721113825)
  ("downs.5.conv.bias" (256) float32 (-0.018253562971949577 0.01184285432100296 0.020488319918513298 0.017028851434588432) 0.35897168638621224 (0.020703230053186417 0.013579326681792736 0.01852448657155037 0.0138555271551013) -0.3503091052526637)
  ("downs.6.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.6.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.6.res.conv1.weight" (256 256 3 3) float32 (0.01479271799325943 0.0020123447757214308 -0.011572584509849548 0.016150077804923058) 15.493965155396598 (-0.0029799193143844604 0.0034651905298233032 -0.009410250000655651 -0.01352594792842865) -3.630858544748381)
  ("downs.6.res.conv1.bias" (256) float32 (-0.00015514096594415605 -0.00704607367515564 0.008319556713104248 -0.018556099385023117) -0.306542386955698 (0.017466004937887192 0.016647502779960632 -0.009308025240898132 -0.016968298703432083) 0.20352327032284073)
  ("downs.6.res.emb.weight" (256 512) float32 (0.021406427025794983 0.03483065962791443 -0.027214720845222473 -0.0012679878855124116) -3.168475218001703 (0.02032693475484848 -0.0008123014704324305 0.0013823218178004026 0.02119019255042076) 12.652115774308504)
  ("downs.6.res.emb.bias" (256) float32 (0.028711281716823578 0.02797439508140087 -0.004220374394208193 -0.02466723322868347) 0.15397341691641486 (0.028349533677101135 -0.035901933908462524 0.00048723863437771797 -0.0048791770823299885) -0.12752759405244085)
  ("downs.6.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.6.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.6.res.conv2.weight" (256 256 3 3) float32 (0.006357516162097454 -0.004904677625745535 0.010829821228981018 -0.01578257791697979) -5.40042161948163 (-0.018095117062330246 0.0117636201903224 -0.012988967821002007 -0.0011377533664926887) 6.310034895127848)
  ("downs.6.res.conv2.bias" (256) float32 (0.008777646347880363 0.009740623645484447 -0.010775106959044933 -0.00460660457611084) 0.050892534854938276 (-0.016553789377212524 0.01332456897944212 0.011091692373156548 -0.0013069238048046827) 0.14626891692082064)
  ("downs.7.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.7.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.7.res.conv1.weight" (256 256 3 3) float32 (0.004619275685399771 0.012425984255969524 -0.015070761553943157 0.007971721701323986) -3.757523873520972 (-0.018733909353613853 0.0022298446856439114 0.001623449265025556 -0.01173686794936657) -1.986481743429371)
  ("downs.7.res.conv1.bias" (256) float32 (0.010104184970259666 0.007410089485347271 0.011955410242080688 -0.018863951787352562) 0.022134077191822144 (-0.013081471435725689 0.018009629100561142 -0.018136940896511078 0.005703027360141277) 0.17624188908515115)
  ("downs.7.res.emb.weight" (256 512) float32 (0.030042331665754318 -0.026521509513258934 -0.023295199498534203 0.024799052625894547) 0.8008403052970721 (-0.02120734006166458 -0.03699769452214241 0.016178462654352188 -0.02359905280172825) -9.860668433324774)
  ("downs.7.res.emb.bias" (256) float32 (0.010415413416922092 -0.009759487584233284 0.01735650934278965 0.019664401188492775) -0.13791064600809477 (-0.03290228918194771 -0.03991829231381416 0.027972504496574402 0.028612684458494186) -0.38638959413063173)
  ("downs.7.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.7.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.7.res.conv2.weight" (256 256 3 3) float32 (0.01893705502152443 0.0014699375024065375 0.0014035850763320923 -0.015936829149723053) -17.18487221934567 (0.013020170852541924 -0.013750622980296612 -0.0012030750513076782 0.002805769443511963) 5.332720342770656)
  ("downs.7.res.conv2.bias" (256) float32 (-0.0009747123112902045 -0.017262306064367294 -0.01154777966439724 0.016542252153158188) 0.07575607172839227 (0.0028989240527153015 0.007710903882980347 -0.01692681387066841 -0.009435763582587242) 0.24611147799709465)
  ("downs.8.conv.weight" (256 256 3 3) float32 (-0.0067864833399653435 0.009578081779181957 -0.007185076829046011 0.003883577883243561) 5.457788278281832 (0.00906246155500412 -0.0139572499319911 0.013556098565459251 -0.006791137158870697) -0.23046852619831992)
  ("downs.8.conv.bias" (256) float32 (0.0014717256417497993 -0.016123121604323387 0.006251628510653973 -0.013718826696276665) -0.07270389714358316 (0.015019616112112999 -0.0002317577600479126 -0.010910175740718842 -0.011174775660037994) -0.28038969948073195)
  ("downs.9.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.9.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.9.res.conv1.weight" (256 256 3 3) float32 (0.019873112440109253 0.002391703426837921 0.005722883157432079 0.0013198753586038947) 1.9175774507420256 (-0.018952591344714165 0.004860731773078442 -0.017192428931593895 0.013065658509731293) 7.278787682828435)
  ("downs.9.res.conv1.bias" (256) float32 (0.011731838807463646 0.008878335356712341 0.009555469267070293 -0.019808966666460037) -0.16824171909684082 (0.008897118270397186 -0.007451991550624371 0.014371737837791443 0.00704733794555068) -0.04065318090730083)
  ("downs.9.res.emb.weight" (256 512) float32 (-0.013986015692353249 0.008143281564116478 -0.025146812200546265 0.041903864592313766) -7.633845095478563 (-0.024802107363939285 0.01310458779335022 -0.03950249031186104 0.0024446172174066305) -11.671174278918738)
  ("downs.9.res.emb.bias" (256) float32 (-0.031729210168123245 0.0326281301677227 0.033394914120435715 0.042762648314237595) 0.5959720345313144 (0.009071635082364082 -0.004754338413476944 0.019391153007745743 -0.0209738090634346) 0.2532224605700779)
  ("downs.9.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.9.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.9.res.conv2.weight" (256 256 3 3) float32 (-0.012488221749663353 -0.006094984710216522 -0.018045853823423386 -0.0027431598864495754) -10.758727852104101 (-0.00044118365622125566 0.01771094650030136 -0.003831853624433279 -0.008309821598231792) -3.9213213845266015)
  ("downs.9.res.conv2.bias" (256) float32 (0.020331639796495438 -0.012515070848166943 -0.009461276233196259 0.005654911510646343) -0.052452771682055754 (-0.010379558429121971 -0.005100920796394348 0.012968681752681732 0.020547863095998764) -0.017697606190223005)
  ("downs.10.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.10.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.10.res.conv1.weight" (256 256 3 3) float32 (0.014106723479926586 -0.003961498849093914 0.018159886822104454 -0.0064663393422961235) -1.3163619072073658 (-0.005290336906909943 0.01373330783098936 0.015169469639658928 0.009604757651686668) -22.241291925946225)
  ("downs.10.res.conv1.bias" (256) float32 (-0.012243194505572319 -0.015562459826469421 -0.016705859452486038 0.00744464248418808) 0.009191745761199854 (-0.020720206201076508 0.018837008625268936 0.005218486301600933 -0.020468495786190033) -0.08815106402705777)
  ("downs.10.res.emb.weight" (256 512) float32 (0.033770445734262466 -0.02020900323987007 -0.023615499958395958 0.015429254621267319) 7.407751566096863 (0.0388077013194561 -0.010770500637590885 -0.042652908712625504 0.015998680144548416) 5.240405028342692)
  ("downs.10.res.emb.bias" (256) float32 (-0.018687548115849495 0.02256717160344124 -0.005983630195260048 0.01033107191324234) 0.37786840526678134 (-0.01801162399351597 -0.023567041382193565 0.039367273449897766 -0.037753503769636154) -0.05796592006895818)
  ("downs.10.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("downs.10.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.10.res.conv2.weight" (256 256 3 3) float32 (0.005312805529683828 0.014771221205592155 0.007634843699634075 0.004735755734145641) 3.9125936392586356 (-0.009293211624026299 0.014198638498783112 0.009749649092555046 -0.002903982996940613) -4.370219646005744)
  ("downs.10.res.conv2.bias" (256) float32 (0.011786657385528088 -0.014685372821986675 -0.019584082067012787 -0.01955227367579937) -0.04098930238978937 (-0.017798444256186485 -0.019640188664197922 0.010087788105010986 -0.0026333308778703213) 0.1654518391198636)
  ("mid1.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("mid1.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv1.weight" (256 256 3 3) float32 (-0.01175755076110363 -0.011727402918040752 -0.014424076303839684 -0.018846562132239342) -2.0086069815767686 (-0.0005809342255815864 0.018499862402677536 -0.014537444338202477 0.018862660974264145) -18.100782248524965)
  ("mid1.conv1.bias" (256) float32 (-0.015957122668623924 0.007503633853048086 -0.01860344037413597 0.0021447862964123487) -0.13917051372118294 (0.009176768362522125 0.013020208105444908 -0.006554353050887585 0.0043711913749575615) -0.10563419649312172)
  ("mid1.emb.weight" (256 512) float32 (-0.040572769939899445 0.03129695728421211 0.02983810380101204 0.02679196558892727) 16.397529420711418 (0.034163698554039 0.011426610872149467 0.03392767161130905 -0.006790220737457275) -15.617564347377801)
  ("mid1.emb.bias" (256) float32 (0.03001396171748638 0.006196255795657635 0.007250701542943716 0.02705775387585163) 0.32005526663851924 (-0.0014035057974979281 0.025938598439097404 0.03764141723513603 -0.028284860774874687) 0.05408662778580782)
  ("mid1.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("mid1.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv2.weight" (256 256 3 3) float32 (-0.0075879646465182304 -0.02044098451733589 0.0190572552382946 0.013212596997618675) -7.87604149988146 (0.009954659268260002 -0.005591129418462515 0.010801929049193859 0.003946383949369192) -0.46013218845391934)
  ("mid1.conv2.bias" (256) float32 (0.007093735039234161 -0.005790330469608307 -0.001479079364798963 -0.003609890816733241) 0.135474987415364 (0.014638232998549938 -0.018393829464912415 0.012447541579604149 0.008820464834570885) -0.032110679594109424)
  ("mid-attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("mid-attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid-attn.q.weight" (256 256) float32 (-0.03968258202075958 0.056724369525909424 -0.044068723917007446 0.04314202070236206) 1.3216009885072708 (-0.050945356488227844 0.04672542214393616 0.03336462378501892 0.018536187708377838) 1.602086484712909)
  ("mid-attn.q.bias" (256) float32 (0.01820632815361023 -0.058508746325969696 0.0021847710013389587 -0.007326841354370117) 0.9616529643535614 (-0.010508224368095398 0.04834742844104767 -0.057565055787563324 0.007568128407001495) 0.3466727429668693)
  ("mid-attn.k.weight" (256 256) float32 (-0.06169921159744263 -0.04483087360858917 -0.04578780382871628 -0.05942937731742859) -4.800906866788864 (0.03585273027420044 0.0014182999730110168 0.002585284411907196 0.047129176557064056) 6.996874763321601)
  ("mid-attn.k.bias" (256) float32 (0.008183404803276062 -0.048486724495887756 -0.055220723152160645 0.02644374966621399) -0.1165921613574028 (0.05318010598421097 0.04443678259849548 0.011627823114395142 -0.02196214348077774) 0.04376424168077046)
  ("mid-attn.v.weight" (256 256) float32 (0.02303115278482437 -0.06057284027338028 -0.05814909189939499 0.026148363947868347) 7.95333506911993 (0.020353205502033234 -0.02423734962940216 -0.02100561559200287 0.019184142351150513) -8.326679434838343)
  ("mid-attn.v.bias" (256) float32 (0.043318524956703186 -0.060105107724666595 0.0036379024386405945 0.022686898708343506) 2.274952709674835 (-0.004708863794803619 0.013078153133392334 -0.003783002495765686 -0.05537071079015732) 0.05636947990498306)
  ("mid-attn.proj.weight" (256 256) float32 (-0.04420586675405502 0.06248725950717926 -0.011570170521736145 -0.010336615145206451) -0.5914601534605026 (0.03684879094362259 0.0020349323749542236 0.028364136815071106 -0.01244017481803894) 11.382046804332212)
  ("mid-attn.proj.bias" (256) float32 (-0.01955292373895645 -0.028460636734962463 0.014831595122814178 0.06181792914867401) -0.509651206433773 (-0.04314137250185013 -0.025870680809020996 0.03589548170566559 0.0068864524364471436) -0.636921573911892)
  ("mid2.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("mid2.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv1.weight" (256 256 3 3) float32 (-0.013897567987442017 0.010532367043197155 0.00099848210811615 0.017284920439124107) 16.835912802883268 (0.00945785641670227 -0.00858946144580841 -0.018989965319633484 0.006765467580407858) 2.8281199835437167)
  ("mid2.conv1.bias" (256) float32 (0.002565456088632345 -0.008079243823885918 -0.017889615148305893 -0.007249591406434774) 0.2028693278080027 (-0.003969766199588776 0.0034692115150392056 0.00908087007701397 -2.4902325094444677e-5) -0.10037040256563227)
  ("mid2.emb.weight" (256 512) float32 (-0.029360216110944748 0.04353174939751625 0.02539246901869774 0.041540343314409256) 18.62370607738015 (-0.014896376989781857 0.031013358384370804 0.032478801906108856 0.04271147772669792) 7.563857469773561)
  ("mid2.emb.bias" (256) float32 (0.020654473453760147 -0.0023254682309925556 0.034379784017801285 0.018891187384724617) 0.2642664900595264 (0.01891404576599598 0.004698256496340036 0.03117908351123333 0.034513939172029495) 0.007528523168175649)
  ("mid2.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("mid2.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv2.weight" (256 256 3 3) float32 (0.020621683448553085 0.007265885826200247 0.01946503482758999 0.015363494865596294) 1.3770864357301917 (-0.0025494820438325405 0.012704871594905853 -0.00911007635295391 0.0016572102904319763) 1.8393287842259256)
  ("mid2.conv2.bias" (256) float32 (0.0024324730038642883 0.013549817726016045 0.002797837136313319 0.01131388358771801) 0.1677610906699556 (-0.01419266127049923 0.017475521191954613 0.01313227228820324 -0.005026109516620636) -0.015743927940414366)
  ("ups.0.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.0.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv1.weight" (256 512 3 3) float32 (0.0027422672137618065 -0.012290590442717075 0.0030919471755623817 -0.004617747385054827) -5.886240349613531 (-0.005534301046282053 -0.001431368407793343 -0.009699486196041107 -0.012914111837744713) -3.3755552950983483)
  ("ups.0.res.conv1.bias" (256) float32 (0.010470262728631496 -0.004059900529682636 -0.011608731001615524 -0.003018987597897649) -0.06323229506233474 (0.011405091732740402 -0.008245768956840038 0.0017961985431611538 0.012442352250218391) 0.1450587520659847)
  ("ups.0.res.emb.weight" (256 512) float32 (0.03049847111105919 0.032203979790210724 -0.004076353739947081 0.006623524706810713) 11.420458840927921 (0.024432817474007607 0.02903924137353897 -0.006095925346016884 0.041906826198101044) -2.528798856597666)
  ("ups.0.res.emb.bias" (256) float32 (-0.021004607900977135 0.0011497291270643473 -0.035900507122278214 -0.04095098003745079) -0.1534117892751965 (-0.03949575871229172 -2.930786467914004e-5 0.037183381617069244 0.03368115797638893) 0.31360717432621354)
  ("ups.0.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.0.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv2.weight" (256 256 3 3) float32 (0.0022111486177891493 0.01591756008565426 0.0061118826270103455 -0.016290536150336266) 16.96622095390911 (-0.016720710322260857 -0.018434112891554832 0.0006259630317799747 0.01450330764055252) -2.4525177932999362)
  ("ups.0.res.conv2.bias" (256) float32 (-0.019843047484755516 0.0021765357814729214 0.016881335526704788 -0.004560977220535278) -0.14359246102685574 (0.01246254425495863 0.01272116880863905 0.0026637515984475613 0.01173031609505415) -0.13249292890874048)
  ("ups.0.res.skip.weight" (256 512 1 1) float32 (-0.03878161311149597 -0.030392060056328773 7.606452709296718e-5 0.007522606290876865) 2.0903080272433385 (-0.02327759377658367 -0.04304744303226471 0.024302609264850616 0.022495005279779434) -0.6971587923599003)
  ("ups.0.res.skip.bias" (256) float32 (-0.0004828395613003522 0.017069652676582336 0.023087352514266968 -0.04418224096298218) 0.018376743346379953 (0.0233367420732975 -0.023072553798556328 0.015514924190938473 0.014127307571470737) 0.3522688768605541)
  ("ups.1.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.1.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv1.weight" (256 512 3 3) float32 (-0.00236428901553154 0.006180961616337299 -0.008975673466920853 -0.0049067274667322636) 4.0779665923774235 (-0.0019152002641931176 0.009382348507642746 -0.005664655938744545 -0.001140544656664133) 5.755945064016826)
  ("ups.1.res.conv1.bias" (256) float32 (-0.012580903246998787 0.01032289583235979 -0.0122420284897089 -0.008868369273841381) -0.027222665055887774 (0.004429538734257221 0.0006630208808928728 0.011132129468023777 -0.012309464626014233) 0.02983856824591157)
  ("ups.1.res.emb.weight" (256 512) float32 (0.03214272856712341 -0.03903117775917053 0.009463063441216946 0.024384332820773125) 1.019742594948049 (-0.030733829364180565 -0.03892379254102707 -0.0007265168242156506 -0.0055768974125385284) -0.7519823548599069)
  ("ups.1.res.emb.bias" (256) float32 (-0.040809545665979385 -0.031235897913575172 -0.005282828118652105 0.03236018121242523) 0.6701942887557379 (0.0220039002597332 -0.008770816959440708 -0.027193846181035042 -0.02469932846724987) -0.08273989154033415)
  ("ups.1.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.1.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv2.weight" (256 256 3 3) float32 (-0.008432726375758648 -0.0006712129106745124 -0.003594212234020233 -0.006340543739497662) -19.55818972639083 (0.014934904873371124 -0.00592445582151413 0.002779955742880702 0.01346577238291502) 2.216057424387852)
  ("ups.1.res.conv2.bias" (256) float32 (-0.012630438432097435 0.014249618165194988 0.0017456834902986884 0.011559216305613518) 0.06204933893241105 (-0.0034363865852355957 -0.018284542486071587 0.017595430836081505 0.00826601218432188) -0.17180783518830267)
  ("ups.1.res.skip.weight" (256 512 1 1) float32 (0.026768669486045837 0.006286629009991884 -0.014135509729385376 0.01906907744705677) -10.054173743511669 (-0.031699396669864655 -0.03226823732256889 -0.04380423575639725 -0.0031717978417873383) 18.723957259219937)
  ("ups.1.res.skip.bias" (256) float32 (0.005876455921679735 0.024374112486839294 -0.041558194905519485 0.006269849371165037) -0.4454907029867172 (0.04130345210433006 -0.04382709041237831 -0.021892374381422997 0.03627682104706764) 0.13438787157020618)
  ("ups.2.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.2.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.2.res.conv1.weight" (256 512 3 3) float32 (-0.012114740908145905 -0.011128504760563374 -0.0005810065777041018 0.007640099618583918) -1.1518852079892987 (-0.0076620373874902725 -0.01084350049495697 -0.009422584436833858 -0.0023184928577393293) 8.451827627733866)
  ("ups.2.res.conv1.bias" (256) float32 (0.01307944767177105 -0.009138436056673527 0.007324711419641972 0.005489569157361984) 0.011405999310227344 (-0.0026275732088834047 -0.013956224545836449 -0.005949870683252811 0.0052594332955777645) -0.19246567960861505)
  ("ups.2.res.emb.weight" (256 512) float32 (0.006631174124777317 -0.022056208923459053 0.03409549966454506 0.008123915642499924) 4.622786689687302 (0.033303938806056976 0.014003822579979897 0.011994387023150921 0.0023088622838258743) 9.369137335204972)
  ("ups.2.res.emb.bias" (256) float32 (0.027291806414723396 0.04325820133090019 0.038837846368551254 -0.037616271525621414) -0.6414905474957777 (-0.011618142016232014 -0.03871789202094078 -0.025427067652344704 0.0012778766686096787) 0.29065836064630557)
  ("ups.2.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.2.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.2.res.conv2.weight" (256 256 3 3) float32 (0.01890120469033718 0.008307437412440777 0.020805831998586655 0.019073834642767906) 7.9888428335336386 (0.010761435143649578 -0.0077380044385790825 -0.01045236550271511 0.005429543554782867) 0.3429925702922705)
  ("ups.2.res.conv2.bias" (256) float32 (0.014677045866847038 -0.010865281336009502 0.002002654131501913 0.0203609149903059) -0.07510895986342803 (-0.014578506350517273 0.0072534456849098206 -0.0005133649101480842 -0.009368157014250755) 0.2532189410866389)
  ("ups.2.res.skip.weight" (256 512 1 1) float32 (-0.020563172176480293 -0.024522658437490463 0.011388346552848816 0.03258917108178139) 7.525342386053211 (-0.04126031696796417 -0.042071714997291565 -0.025421077385544777 -0.01339811459183693) -4.65617184752389)
  ("ups.2.res.skip.bias" (256) float32 (0.025321904569864273 0.015442868694663048 0.044180333614349365 0.02619016170501709) -0.08601480672950856 (0.0025378249119967222 -0.017945127561688423 -0.0028433685656636953 -0.010710388422012329) 0.4874891943582646)
  ("ups.3.conv.weight" (256 256 3 3) float32 (-0.01815316453576088 0.012023444287478924 0.010092278942465782 -0.006526033394038677) -4.1729958128349764 (0.001947551965713501 -0.008470664732158184 -0.011903425678610802 0.019016966223716736) -2.290627976852397)
  ("ups.3.conv.bias" (256) float32 (0.018647989258170128 -0.017453137785196304 -0.006232890300452709 0.014469616115093231) 0.0761206673560082 (0.016160547733306885 -0.015545281581580639 0.00351163512095809 0.0071900514885783195) 0.004604104619176059)
  ("ups.4.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.4.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv1.weight" (256 512 3 3) float32 (0.0029971327167004347 -0.0015262620290741324 0.00656884117051959 -0.012475772760808468) -11.768446006500561 (-0.013331141322851181 0.00354758626781404 -0.0011079388204962015 0.0005860712262801826) -1.948515171589185)
  ("ups.4.res.conv1.bias" (256) float32 (-0.002594665391370654 0.010990881361067295 -0.0042900326661765575 0.014361890032887459) -0.16502946973923827 (-0.007630771026015282 -0.0017228806391358376 0.006866257172077894 0.0018736820202320814) 0.06691108787057137)
  ("ups.4.res.emb.weight" (256 512) float32 (0.03440345078706741 0.0044733029790222645 -0.012753093615174294 0.04217544570565224) -19.059098403398764 (-0.012096593156456947 0.019750365987420082 0.042051684111356735 -0.0433434434235096) -3.4687025041728097)
  ("ups.4.res.emb.bias" (256) float32 (-0.01450465340167284 0.03859022259712219 -0.017345018684864044 -0.022830156609416008) 0.3271873207995668 (0.03464256599545479 -0.0204451996833086 -0.0049137272872030735 0.013676020316779613) -0.05161009194084193)
  ("ups.4.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.4.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv2.weight" (256 256 3 3) float32 (0.005229726433753967 0.007936614565551281 -0.0028232659678906202 -0.018875544890761375) 4.725178893134441 (-0.013710370287299156 0.014434750191867352 0.015377581119537354 0.012495565228164196) 6.725681260077349)
  ("ups.4.res.conv2.bias" (256) float32 (0.014948929660022259 0.01196067314594984 -0.013438289985060692 0.017630666494369507) -0.15726763898783247 (0.016198329627513885 -0.00760294497013092 -0.0026616256218403578 0.006086096167564392) 0.23487787107645203)
  ("ups.4.res.skip.weight" (256 512 1 1) float32 (0.03645268827676773 -0.03758269548416138 0.008076311089098454 0.016983062028884888) -5.89051846930812 (0.03376413509249687 -0.036298513412475586 0.01644178107380867 0.03415578976273537) 4.837456704961789)
  ("ups.4.res.skip.bias" (256) float32 (0.03381044417619705 -0.03157806769013405 0.011110351420938969 0.03498367965221405) 0.019071784045081586 (-0.02643691562116146 -0.042829688638448715 -0.016219181939959526 -0.042506590485572815) -0.09207461994627981)
  ("ups.5.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.5.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.5.res.conv1.weight" (256 512 3 3) float32 (-0.004476021509617567 0.011887836270034313 0.011446782387793064 -0.01349226851016283) -2.4246253002577447 (0.010614225640892982 -0.0056398226879537106 -0.002828352153301239 0.013797796331346035) 5.969721086391522)
  ("ups.5.res.conv1.bias" (256) float32 (0.004285979550331831 0.009044425562024117 0.001462713466025889 0.005331988912075758) -0.14756532698811498 (0.014227724634110928 -0.006822152528911829 0.008751052431762218 0.007501007989048958) -0.06988686690873298)
  ("ups.5.res.emb.weight" (256 512) float32 (0.036223214119672775 -0.035085052251815796 -0.030314894393086433 0.009667654521763325) 9.199593844641868 (0.006057692691683769 -0.02716200053691864 0.006214131135493517 0.015054458752274513) 2.477392333622853)
  ("ups.5.res.emb.bias" (256) float32 (-0.02169041708111763 0.026221055537462234 -0.030317191034555435 0.03743987902998924) -0.46838912200655614 (0.01123198214918375 0.04255888983607292 -0.00908303540199995 -0.029183626174926758) 0.46936252809689966)
  ("ups.5.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.5.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.5.res.conv2.weight" (256 256 3 3) float32 (0.0009638866176828742 -0.0011787291150540113 0.0108798174187541 -0.005618388764560223) -0.5809415705183465 (0.0031018531881272793 0.019966376945376396 -0.007394698914140463 -0.016671663150191307) -6.407600235388991)
  ("ups.5.res.conv2.bias" (256) float32 (-0.009019121527671814 0.009449981153011322 0.02039225772023201 0.019930660724639893) -0.04081846433109604 (-0.01863865926861763 0.0011676277499645948 -0.019297879189252853 -0.01151062548160553) -0.1492236676344444)
  ("ups.5.res.skip.weight" (256 512 1 1) float32 (0.030048273503780365 -0.010780125856399536 0.012822456657886505 -0.023751266300678253) 5.383711919877044 (0.004217071458697319 0.012065351940691471 -0.02824411913752556 0.01160120964050293) 0.7683928672601121)
  ("ups.5.res.skip.bias" (256) float32 (-0.008106650784611702 -0.010862949304282665 0.0014400840736925602 -0.030279533937573433) -0.149077678251615 (0.010956378653645515 0.012050505727529526 0.0046645235270261765 -0.03981096297502518) 0.2306834423218861)
  ("ups.6.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.6.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.6.res.conv1.weight" (256 512 3 3) float32 (0.0012623051879927516 -0.004718009382486343 0.005864043720066547 -0.008008893579244614) 23.07672025366744 (0.007685472723096609 0.013036392629146576 -0.009966665878891945 0.006750283297151327) -8.418148347930286)
  ("ups.6.res.conv1.bias" (256) float32 (0.013071302324533463 0.00891044270247221 0.005990048870444298 -0.01138253789395094) -0.19685699578440108 (-0.005351919215172529 -0.0050955768674612045 -0.009332476183772087 0.011987845413386822) 0.08923428854126997)
  ("ups.6.res.emb.weight" (256 512) float32 (-0.013987227343022823 0.04386303573846817 -0.021234087646007538 -0.0368754081428051) -9.976492544231448 (0.02083686925470829 0.024642877280712128 -0.02626136876642704 0.01373264379799366) -10.043886555268728)
  ("ups.6.res.emb.bias" (256) float32 (-0.02920445241034031 0.04091396927833557 -0.013863283209502697 -0.016937173902988434) 0.66611054999521 (-0.0418388806283474 -0.01021900400519371 -0.04031028226017952 -0.01709591969847679) 0.2223658968170022)
  ("ups.6.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.6.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.6.res.conv2.weight" (256 256 3 3) float32 (0.014822861179709435 -0.010124808177351952 -0.019944719970226288 -0.0022608216386288404) -10.589716402894716 (0.014756068587303162 0.003221904393285513 0.0072250766679644585 0.010065536014735699) 10.242846685994593)
  ("ups.6.res.conv2.bias" (256) float32 (-0.012090696021914482 -0.002095932839438319 -0.003352297004312277 -0.01677567884325981) -0.23993016434906167 (0.007072312291711569 0.0060727475211024284 -0.01677059195935726 -0.012482091784477234) -0.003287139304386358)
  ("ups.6.res.skip.weight" (256 512 1 1) float32 (-0.021198200061917305 0.03456742316484451 0.023550525307655334 -0.004484935663640499) -13.814223435066253 (-0.02356003038585186 -0.027485793456435204 -0.0021102558821439743 -0.015724793076515198) -11.019804706170675)
  ("ups.6.res.skip.bias" (256) float32 (0.024585673585534096 -0.04318724945187569 0.008197040297091007 -0.02476693131029606) -0.6453020583176112 (0.009104972705245018 0.027434099465608597 -0.03609391674399376 0.032492924481630325) 0.30035580369204906)
  ("ups.7.conv.weight" (256 256 3 3) float32 (-0.006021211855113506 0.009935582987964153 0.004108980298042297 -0.01785072311758995) 5.280842219095753 (0.003444334026426077 0.020560652017593384 0.0071811676025390625 0.009513686411082745) 3.650129141489261)
  ("ups.7.conv.bias" (256) float32 (0.010832546278834343 -0.01253962516784668 -0.018303290009498596 -0.00944816879928112) 0.09535254750517197 (0.01977856457233429 0.003985501825809479 0.006534017622470856 -0.0030157342553138733) -0.08936376879271563)
  ("ups.8.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.8.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.8.res.conv1.weight" (256 512 3 3) float32 (0.0127196554094553 -0.0010624043643474579 -0.0029865503311157227 -0.014366645365953445) 14.076019669895322 (0.002434841124340892 0.004734380170702934 -0.006357439327985048 0.00896158441901207) 17.750033495007358)
  ("ups.8.res.conv1.bias" (256) float32 (-0.002312722383067012 -0.0021261698566377163 0.007472000550478697 0.014422918669879436) 0.039647968558711 (0.006519820541143417 -0.008676054887473583 -0.010382379405200481 0.004807483870536089) -0.039263657855841363)
  ("ups.8.res.emb.weight" (256 512) float32 (-0.040494613349437714 0.03644806146621704 0.01535822730511427 -0.039511535316705704) -0.3573407991893873 (0.025641700252890587 0.03934133052825928 0.03678265959024429 0.017483582720160484) 4.562043633638925)
  ("ups.8.res.emb.bias" (256) float32 (-0.003396682906895876 0.04087342694401741 0.022871924564242363 0.004570499062538147) -0.6792643772496376 (-0.022574489936232567 0.015315237455070019 0.018231846392154694 0.00742369843646884) 0.3515382842659713)
  ("ups.8.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.8.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.8.res.conv2.weight" (256 256 3 3) float32 (-0.005568578839302063 0.005524111445993185 0.02014516294002533 -0.010619014501571655) -6.346319716758039 (0.012324015609920025 0.013471136800944805 -0.02072196826338768 -0.012861697003245354) 2.829567355853415)
  ("ups.8.res.conv2.bias" (256) float32 (-0.011782899498939514 0.006784494034945965 -0.014504192396998405 -0.0007478545303456485) -0.08803588805312756 (-0.005003271158784628 0.00933275930583477 -0.020539691671729088 0.01831774227321148) 0.2598080906320561)
  ("ups.8.res.skip.weight" (256 512 1 1) float32 (-0.038151200860738754 -0.029616011306643486 0.043483905494213104 0.04037898778915405) -9.187218130801938 (0.02465645968914032 -0.0033650307450443506 0.026935212314128876 -0.040842629969120026) 9.583808294819422)
  ("ups.8.res.skip.bias" (256) float32 (0.04123930633068085 0.03437018021941185 -0.02319374680519104 -0.02661709301173687) -0.2142181422241265 (0.016353072598576546 -0.03232470527291298 -0.0401371605694294 -0.01339022722095251) 0.21242376478238784)
  ("ups.8.attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.8.attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.8.attn.q.weight" (256 256) float32 (0.024535737931728363 -0.038180336356163025 -0.03599683195352554 0.05748513340950012) -1.4653542265295982 (-0.04791385680437088 -0.012219570577144623 0.04076680541038513 -0.048193253576755524) -4.481120929317461)
  ("ups.8.attn.q.bias" (256) float32 (0.005005069077014923 0.014150910079479218 0.0358213409781456 0.009584024548530579) -0.5758417546749115 (0.05779625475406647 0.004867367446422577 -0.004489101469516754 -0.034669771790504456) 0.42447348408935015)
  ("ups.8.attn.k.weight" (256 256) float32 (0.06058855354785919 0.04530053585767746 -0.01875125616788864 -0.016373902559280396) 2.3329180851578712 (-0.057355329394340515 -0.03012935072183609 -0.008219555020332336 0.045133814215660095) -12.820643269181701)
  ("ups.8.attn.k.bias" (256) float32 (0.03208286315202713 0.03139518201351166 0.013356976211071014 -0.00623563677072525) 0.4459262639284134 (-0.03506048768758774 0.011740148067474365 -0.06210777908563614 0.05699007213115692) 0.1407585652283997)
  ("ups.8.attn.v.weight" (256 256) float32 (-0.054716818034648895 0.003032214939594269 -0.037413761019706726 -0.06077001243829727) 7.127452567219734 (-0.04414962977170944 0.02870340645313263 -0.05727721005678177 -0.001127481460571289) 4.521206433313356)
  ("ups.8.attn.v.bias" (256) float32 (0.027681104838848114 -0.018551737070083618 -0.016487672924995422 -0.009653151035308838) -0.4771917387843132 (-0.003249742090702057 0.02921338379383087 0.054397664964199066 0.00986924022436142) 0.31954795134128966)
  ("ups.8.attn.proj.weight" (256 256) float32 (0.008236438035964966 -0.026176102459430695 -0.05437123775482178 -0.05897129327058792) 3.178534023463726 (-0.05721047520637512 0.042781099677085876 -0.04656480997800827 -0.03306691348552704) -9.933152542533115)
  ("ups.8.attn.proj.bias" (256) float32 (-0.05086415261030197 -0.00606151670217514 0.033459216356277466 0.05723985284566879) -0.8237432315945625 (-0.039552196860313416 -0.04857419431209564 0.059866197407245636 -0.017490185797214508) -0.047752835979032016)
  ("ups.9.res.norm1.weight" (512) float32 (1.0 1.0 1.0 1.0) 512.0 (1.0 1.0 1.0 1.0) 1.071195508893918)
  ("ups.9.res.norm1.bias" (512) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.9.res.conv1.weight" (256 512 3 3) float32 (-0.008540965616703033 0.004870886914432049 0.008692399598658085 -0.014544415287673473) -3.9302608349329926 (0.0016259183175861835 -0.00649098539724946 -0.009815569035708904 0.008709155023097992) -0.029741730914136788)
  ("ups.9.res.conv1.bias" (256) float32 (0.005079287104308605 -0.009722201153635979 -0.011912014335393906 0.011835169047117233) 0.11832424761450966 (-0.002102216240018606 0.0022878837771713734 0.0001792909315554425 0.007169312331825495) 0.031512389432115484)
  ("ups.9.res.emb.weight" (256 512) float32 (0.0063223643228411674 -0.007655453402549028 0.0413629375398159 0.03410367667675018) -11.089068027007727 (-0.017030566930770874 -0.017248118296265602 0.02325843833386898 0.006367403548210859) 12.793746698290764)
  ("ups.9.res.emb.bias" (256) float32 (0.022389348596334457 -0.0044030072167515755 -0.03007512167096138 -0.023713624104857445) -0.5326424816084909 (0.011934064328670502 -0.011652765795588493 -0.0017690190579742193 0.023516971617937088) 0.150084853507461)
  ("ups.9.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.9.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.9.res.conv2.weight" (256 256 3 3) float32 (-0.014928224496543407 -0.017592117190361023 -0.0200645811855793 0.012475299648940563) -15.801379342276984 (0.008817235939204693 -0.005942988209426403 0.015401868149638176 -0.005859526805579662) -0.22387904655660318)
  ("ups.9.res.conv2.bias" (256) float32 (0.015935517847537994 0.0006866554613225162 -0.008459064178168774 0.00534144788980484) -0.05093220847993507 (-0.0013623263221234083 0.006292673759162426 -0.013501222245395184 -0.006296391598880291) -0.14656527700686311)
  ("ups.9.res.skip.weight" (256 512 1 1) float32 (-0.019939810037612915 0.03864412382245064 -0.023184185847640038 0.002857724903151393) -11.011385709004621 (-0.011533653363585472 -0.04262915998697281 -0.02651100978255272 -0.043445952236652374) -5.598976081231404)
  ("ups.9.res.skip.bias" (256) float32 (0.011371045373380184 -0.024777451530098915 -0.032471321523189545 0.0061301481910049915) 0.40649471728829667 (0.018470218405127525 -0.010642468929290771 -0.008809207938611507 -0.029015470296144485) -0.21429442329526632)
  ("ups.9.attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.9.attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.9.attn.q.weight" (256 256) float32 (-0.020591430366039276 -0.04160148650407791 -0.044495388865470886 0.021221473813056946) 20.161829188466072 (0.054948724806308746 0.014327846467494965 -0.012659698724746704 0.03175527602434158) -13.546931743030617)
  ("ups.9.attn.q.bias" (256) float32 (0.006495483219623566 0.016773268580436707 0.027383379638195038 -0.006407774984836578) -0.1609790101647377 (0.044011443853378296 -0.02160615473985672 -0.053223662078380585 -0.01565350592136383) 0.1399373853034312)
  ("ups.9.attn.k.weight" (256 256) float32 (-0.0036946311593055725 -0.02076992392539978 0.06175149977207184 0.04488883167505264) -4.936569057404995 (-0.011743821203708649 -0.060318902134895325 -0.036801137030124664 -0.05353382229804993) -8.546087101315798)
  ("ups.9.attn.k.bias" (256) float32 (0.004791848361492157 -0.0054587870836257935 -0.01451081782579422 -0.032695554196834564) 1.361168585717678 (-0.04109634459018707 -0.010333776473999023 0.0419624000787735 -0.002309650182723999) 0.24251505820782782)
  ("ups.9.attn.v.weight" (256 256) float32 (0.010724842548370361 0.00814560055732727 0.0006712004542350769 0.02508636564016342) 0.9815189242362976 (0.03993687033653259 0.00647445023059845 -0.0187845379114151 0.038289256393909454) -5.4855180365380765)
  ("ups.9.attn.v.bias" (256) float32 (0.03521140664815903 0.015417829155921936 0.03343091160058975 -0.05660782754421234) -0.1774679645895958 (-0.007466137409210205 -0.007653787732124329 0.014780402183532715 -0.05249124765396118) 0.7410516243593147)
  ("ups.9.attn.proj.weight" (256 256) float32 (0.0595221146941185 -0.052594318985939026 -0.053021788597106934 0.02945370227098465) 2.5644171983003616 (0.05252181738615036 0.00030637532472610474 0.05894589424133301 -0.020656496286392212) 1.0558223980019763)
  ("ups.9.attn.proj.bias" (256) float32 (-0.05387195944786072 -1.529604196548462e-5 0.053970322012901306 -0.0368177592754364) -1.0003132000565529 (-0.019769810140132904 0.052828945219516754 0.04711093753576279 -0.02238040417432785) -0.02479860946251719)
  ("ups.10.res.norm1.weight" (384) float32 (1.0 1.0 1.0 1.0) 384.0 (1.0 1.0 1.0 1.0) 0.7333887143228259)
  ("ups.10.res.norm1.bias" (384) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.10.res.conv1.weight" (256 384 3 3) float32 (-0.0009624404483474791 0.0022617841605097055 0.006936477962881327 0.0024486491456627846) -6.1411968743637875 (0.015962669625878334 -0.013473127968609333 0.00854781735688448 0.009629654698073864) -0.5550894766889263)
  ("ups.10.res.conv1.bias" (256) float32 (-0.013797513209283352 -0.014623613096773624 0.014834635891020298 0.015312987379729748) 0.0010643331916071475 (-0.008352549746632576 0.002371828304603696 -0.01452020462602377 -0.00040650521987117827) 0.029163154841933436)
  ("ups.10.res.emb.weight" (256 512) float32 (3.229502226531622e-6 -0.021269528195261955 0.022937605157494545 0.04121166840195656) 8.547100903706315 (0.030196024104952812 -0.0058661880902945995 0.025541679933667183 0.010428921319544315) 4.934203829583081)
  ("ups.10.res.emb.bias" (256) float32 (0.021912751719355583 -0.03927519917488098 0.00828852504491806 0.043757714331150055) 0.166191972552042 (-0.007672053761780262 -0.005109783727675676 -0.024020468816161156 0.02117435447871685) -0.4401556108768537)
  ("ups.10.res.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.10.res.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.10.res.conv2.weight" (256 256 3 3) float32 (-0.0020905211567878723 0.019297420978546143 -0.020322009921073914 -0.015967531129717827) 15.51721126878058 (0.004931609146296978 -0.0026669353246688843 0.019747823476791382 -0.016758259385824203) 14.99820490744527)
  ("ups.10.res.conv2.bias" (256) float32 (-0.020520616322755814 -0.004919752478599548 0.006975370459258556 0.01191578060388565) -0.1614521226438228 (-0.007271242793649435 0.019518515095114708 -0.017979081720113754 0.0014071291079744697) -0.1577670095218198)
  ("ups.10.res.skip.weight" (256 384 1 1) float32 (-0.02945377305150032 -0.020023947581648827 -0.020193899050354958 0.028609802946448326) 19.2877886949409 (-0.01610640063881874 0.04189731925725937 0.03596484661102295 -0.0034987491089850664) -7.522061233940358)
  ("ups.10.res.skip.bias" (256) float32 (-0.03888998553156853 -0.02364531345665455 -0.023476384580135345 0.028856830671429634) -0.6312170225864975 (-0.039010703563690186 0.022260913625359535 -0.036720357835292816 0.03820895403623581) -0.8811876451815285)
  ("ups.10.attn.norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.10.attn.norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.10.attn.q.weight" (256 256) float32 (-0.005062870681285858 -0.027191944420337677 -0.013021685183048248 -0.011493220925331116) 7.916724905371666 (-0.053150832653045654 0.017123349010944366 -0.012914791703224182 0.030016668140888214) -3.8923316564405366)
  ("ups.10.attn.q.bias" (256) float32 (-0.02320075035095215 0.012770935893058777 -0.03575248271226883 0.03281794488430023) 1.1287700459361076 (-0.021494030952453613 -0.0383182093501091 -0.0343003049492836 0.046788305044174194) 0.31188811027479035)
  ("ups.10.attn.k.weight" (256 256) float32 (0.019241273403167725 -0.04624169319868088 0.04232858866453171 0.006090030074119568) 10.026646807789803 (0.020730942487716675 -0.004985354840755463 0.01707272231578827 0.04269690811634064) -3.6633374814472863)
  ("ups.10.attn.k.bias" (256) float32 (-0.061506487429142 -0.03979947417974472 0.0069693028926849365 0.009168028831481934) 0.378288596868515 (0.0003049522638320923 0.055392831563949585 -0.04391207545995712 0.0028803572058677673) 0.16623449840674812)
  ("ups.10.attn.v.weight" (256 256) float32 (0.04745635390281677 -0.04600843787193298 -0.03163290023803711 0.03481435775756836) -4.575961261987686 (0.03637683391571045 0.04840133339166641 -0.006742604076862335 -0.04641641676425934) 6.285025680552559)
  ("ups.10.attn.v.bias" (256) float32 (-0.021766752004623413 0.00790628045797348 0.03729566931724548 -0.0028254687786102295) 0.3097294569015503 (0.005952291190624237 -0.0006005614995956421 -0.05760315805673599 0.0496550127863884) -0.37400162763482386)
  ("ups.10.attn.proj.weight" (256 256) float32 (-0.035450279712677 -6.239861249923706e-5 -0.04102057218551636 -0.02786172926425934) -5.980332545936108 (0.05680985003709793 0.004639461636543274 -0.03568913787603378 -0.03285272419452667) 1.5647923631672422)
  ("ups.10.attn.proj.bias" (256) float32 (0.034282512962818146 0.004419051110744476 -0.009648121893405914 -0.026955336332321167) 0.44215138256549835 (0.017086543142795563 -0.015035368502140045 0.01452513039112091 -0.0029066726565361023) 0.044097518463412984)
  ("ups.11.conv.weight" (256 256 3 3) float32 (0.003501497209072113 0.017913108691573143 0.0008873045444488525 0.007867611944675446) -1.1360815220160418 (0.007866619154810905 0.01841210387647152 -0.009316007606685162 -0.014063432812690735) -0.49722396505155486)
  ("ups.11.conv.bias" (256) float32 (-0.0157757680863142 0.013984124176204205 -0.016864947974681854 0.018074942752718925) -0.015608125962899067 (-0.009119014255702496 -0.014180667698383331 -0.004144646227359772 -0.009964856319129467) -0.15253192828888812)
  ("ups.12.res.norm1.weight" (384) float32 (1.0 1.0 1.0 1.0) 384.0 (1.0 1.0 1.0 1.0) 0.7333887143228259)
  ("ups.12.res.norm1.bias" (384) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.12.res.conv1.weight" (128 384 3 3) float32 (-0.016098348423838615 0.014987869188189507 -0.007409985177218914 0.010947459377348423) -1.7188928408172899 (-0.012169639579951763 -0.014448493719100952 0.011570090427994728 0.0060366131365299225) 0.11673045589778563)
  ("ups.12.res.conv1.bias" (128) float32 (-0.003727072151377797 -0.006619601044803858 -0.010076683014631271 0.00016740633873268962) -0.27637513427907834 (-0.005184287670999765 0.00407088827341795 -0.006172278430312872 -0.0146561898291111) -0.12051786219520907)
  ("ups.12.res.emb.weight" (128 512) float32 (0.037982285022735596 -0.03764387220144272 -0.01998756267130375 -0.008541353978216648) -7.537673374526065 (0.03641239553689957 -0.03422404080629349 -0.04080846905708313 -0.021062470972537994) -3.81347168970503)
  ("ups.12.res.emb.bias" (128) float32 (0.014194557443261147 -0.04287591949105263 -0.008976456709206104 -0.0030664096120744944) 0.24327149816963356 (-0.008324608206748962 0.017614400014281273 -0.0249972902238369 0.038383565843105316) 0.05397662831037689)
  ("ups.12.res.norm2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.12.res.norm2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.12.res.conv2.weight" (128 128 3 3) float32 (0.0033729595597833395 -0.002390618436038494 0.0018306553829461336 -0.013975603505969048) -3.1492813069801286 (-0.00632096640765667 -0.006918457802385092 -0.0027929136995226145 0.012789071537554264) 6.006848369920658)
  ("ups.12.res.conv2.bias" (128) float32 (-0.015414577908813953 -0.0022776543628424406 -0.018788432702422142 0.011143057607114315) -0.3221641544078011 (-0.016889574006199837 -0.0013717464171350002 -0.025615470483899117 0.02082461677491665) 0.1525413279069242)
  ("ups.12.res.skip.weight" (128 384 1 1) float32 (0.04935646802186966 0.0038009709678590298 0.012076974846422672 0.01240985095500946) 10.141281634045015 (-0.030873626470565796 -0.01631629653275013 -0.0260663740336895 0.012319184839725494) -2.8942092529004895)
  ("ups.12.res.skip.bias" (128) float32 (-0.039636410772800446 -0.027638355270028114 0.004372984636574984 0.003546059364452958) -0.7548247517552227 (-0.0012424865271896124 -0.04142816364765167 -0.04687218368053436 0.005128393415361643) -0.4591127973605762)
  ("ups.13.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.13.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.13.res.conv1.weight" (128 256 3 3) float32 (0.018829911947250366 0.01126406341791153 -0.012330244295299053 0.01482505165040493) 0.2002442004571776 (-0.013579584658145905 -0.003699295222759247 -0.0021620020270347595 -0.016944749280810356) -1.3707945605485703)
  ("ups.13.res.conv1.bias" (128) float32 (-0.003976598381996155 -0.010314388200640678 0.006369288079440594 0.014214446768164635) -0.07455422522616573 (-0.0018324553966522217 -0.001305272220633924 0.006096867378801107 -0.0153169184923172) -0.07479004366842007)
  ("ups.13.res.emb.weight" (128 512) float32 (-0.024371173232793808 -0.007246043998748064 -0.0022135840263217688 0.034967273473739624) -0.26089860035585843 (-0.014376921579241753 0.028031356632709503 -0.044059209525585175 0.02876538224518299) 0.22543330107381676)
  ("ups.13.res.emb.bias" (128) float32 (-0.03596474975347519 -0.013071723282337189 0.04236091673374176 -0.008884117938578129) -0.49467538787575904 (-0.0030914924573153257 -0.02966069057583809 0.0339185856282711 -0.018104584887623787) 0.2446886319937191)
  ("ups.13.res.norm2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.13.res.norm2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.13.res.conv2.weight" (128 128 3 3) float32 (-0.0012049187207594514 -0.002767853904515505 0.021955428645014763 -0.019369356334209442) 5.254388319984734 (-0.028555139899253845 -0.004905373323708773 -0.015836067497730255 0.00654638884589076) -3.7657278081745895)
  ("ups.13.res.conv2.bias" (128) float32 (0.024332784116268158 -0.0012009182246401906 -0.01571589522063732 -0.016460461542010307) -0.09200778292483847 (0.002682492369785905 -0.029218437150120735 -0.018350478261709213 -0.005252540577203035) 0.059534327749990124)
  ("ups.13.res.skip.weight" (128 256 1 1) float32 (-0.027498774230480194 0.0014404505491256714 0.05031440407037735 -0.006212875247001648) 3.936723180115223 (-0.04209301620721817 0.03586383908987045 -0.022458069026470184 -0.06047873944044113) -2.503282515581032)
  ("ups.13.res.skip.bias" (128) float32 (-0.056062743067741394 0.0032617896795272827 -0.021793432533740997 -0.02209515869617462) -0.4495132192969322 (0.059676431119441986 -0.03837263584136963 -0.028234168887138367 0.03839818388223648) -0.07399785356518392)
  ("ups.14.res.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("ups.14.res.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.14.res.conv1.weight" (128 256 3 3) float32 (0.009309351444244385 0.019165154546499252 0.0028803572058677673 0.020185604691505432) 4.2850964365651265 (0.016597367823123932 0.0027099004946649075 -0.011318705976009369 0.003471029456704855) 12.897144478359484)
  ("ups.14.res.conv1.bias" (128) float32 (-0.01392906904220581 0.01693103276193142 -0.020039070397615433 0.011685806326568127) 0.10343918365833815 (0.005248089786618948 -0.006430670619010925 0.01567082665860653 -0.014669999480247498) -0.05675116426433055)
  ("ups.14.res.emb.weight" (128 512) float32 (0.010033889673650265 -0.021038968116044998 -0.002044601598754525 0.01308059599250555) 3.9029852893785346 (0.03000493533909321 0.001944255200214684 0.04172133281826973 -0.007843396626412868) -4.920918047213337)
  ("ups.14.res.emb.bias" (128) float32 (-0.00826581846922636 -0.03179117292165756 -0.03254633769392967 0.009592459537088871) 0.1357302776305005 (0.005534671247005463 0.006430623587220907 -0.028104344382882118 -0.026753980666399002) -0.009335490029812453)
  ("ups.14.res.norm2.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.14.res.norm2.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.14.res.conv2.weight" (128 128 3 3) float32 (-0.020925475284457207 -0.001121243112720549 -0.028815986588597298 -0.008477708324790001) 0.03283974843617443 (-0.016432739794254303 -0.011494847014546394 -0.011984515935182571 0.007562468759715557) 3.7392895626032785)
  ("ups.14.res.conv2.bias" (128) float32 (-0.011845276691019535 0.0265799593180418 0.017406322062015533 -0.02330377884209156) -0.08377651358750882 (0.000606096291448921 0.00566770788282156 0.01624445989727974 0.008493155241012573) -0.005098508156287797)
  ("ups.14.res.skip.weight" (128 256 1 1) float32 (0.012821078300476074 0.013099543750286102 0.02198266237974167 -0.023320414125919342) -0.906204104423523 (0.029288500547409058 0.04597833752632141 -0.044130899012088776 0.04553723335266113) -1.2556915326519051)
  ("ups.14.res.skip.bias" (128) float32 (-0.015967771410942078 0.03683494031429291 0.0023353472352027893 0.03215234726667404) -0.01935165375471115 (0.041079163551330566 -0.04930920898914337 -0.02504172921180725 0.05808506906032562) -0.33087757440620125)
  ("out-norm.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("out-norm.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out-conv.weight" (3 128 3 3) float32 (0.02438143827021122 0.010234213434159756 -0.021661899983882904 -0.011158835142850876) -0.5136254818553425 (-0.021414970979094505 0.010043193586170673 0.012858456000685692 0.010738658718764782) 1.1603540003726496)
  ("out-conv.bias" (3) float32 (-0.0014655934646725655 -0.019875312224030495 -0.008107195608317852) -0.029448101297020912 (-0.0014655934646725655 -0.019875312224030495 -0.008107195608317852) -0.008830486683495106))
 (frozen)
 (evaluating))
(torch/vision/diffusion (UNet #:base 32 #:mults (quote (1 2)) #:blocks 1)
 (next-draw 0.38967856764793396 0.006013083271682262)
 (hparams)
 (descendants
  "time"
  "time.fc1"
  "time.fc2"
  "in-conv"
  "downs"
  "downs.0"
  "downs.0.res"
  "downs.0.res.norm1"
  "downs.0.res.conv1"
  "downs.0.res.emb"
  "downs.0.res.norm2"
  "downs.0.res.drop"
  "downs.0.res.conv2"
  "downs.1"
  "downs.1.conv"
  "downs.2"
  "downs.2.res"
  "downs.2.res.norm1"
  "downs.2.res.conv1"
  "downs.2.res.emb"
  "downs.2.res.norm2"
  "downs.2.res.drop"
  "downs.2.res.conv2"
  "downs.2.res.skip"
  "downs.2.attn"
  "downs.2.attn.norm"
  "downs.2.attn.q"
  "downs.2.attn.k"
  "downs.2.attn.v"
  "downs.2.attn.proj"
  "mid1"
  "mid1.norm1"
  "mid1.conv1"
  "mid1.emb"
  "mid1.norm2"
  "mid1.drop"
  "mid1.conv2"
  "mid-attn"
  "mid-attn.norm"
  "mid-attn.q"
  "mid-attn.k"
  "mid-attn.v"
  "mid-attn.proj"
  "mid2"
  "mid2.norm1"
  "mid2.conv1"
  "mid2.emb"
  "mid2.norm2"
  "mid2.drop"
  "mid2.conv2"
  "ups"
  "ups.0"
  "ups.0.res"
  "ups.0.res.norm1"
  "ups.0.res.conv1"
  "ups.0.res.emb"
  "ups.0.res.norm2"
  "ups.0.res.drop"
  "ups.0.res.conv2"
  "ups.0.res.skip"
  "ups.0.attn"
  "ups.0.attn.norm"
  "ups.0.attn.q"
  "ups.0.attn.k"
  "ups.0.attn.v"
  "ups.0.attn.proj"
  "ups.1"
  "ups.1.res"
  "ups.1.res.norm1"
  "ups.1.res.conv1"
  "ups.1.res.emb"
  "ups.1.res.norm2"
  "ups.1.res.drop"
  "ups.1.res.conv2"
  "ups.1.res.skip"
  "ups.1.attn"
  "ups.1.attn.norm"
  "ups.1.attn.q"
  "ups.1.attn.k"
  "ups.1.attn.v"
  "ups.1.attn.proj"
  "ups.2"
  "ups.2.conv"
  "ups.3"
  "ups.3.res"
  "ups.3.res.norm1"
  "ups.3.res.conv1"
  "ups.3.res.emb"
  "ups.3.res.norm2"
  "ups.3.res.drop"
  "ups.3.res.conv2"
  "ups.3.res.skip"
  "ups.4"
  "ups.4.res"
  "ups.4.res.norm1"
  "ups.4.res.conv1"
  "ups.4.res.emb"
  "ups.4.res.norm2"
  "ups.4.res.drop"
  "ups.4.res.conv2"
  "ups.4.res.skip"
  "out-norm"
  "out-conv")
 (parameters
  "time.fc1.weight"
  "time.fc1.bias"
  "time.fc2.weight"
  "time.fc2.bias"
  "in-conv.weight"
  "in-conv.bias"
  "downs.0.res.norm1.weight"
  "downs.0.res.norm1.bias"
  "downs.0.res.conv1.weight"
  "downs.0.res.conv1.bias"
  "downs.0.res.emb.weight"
  "downs.0.res.emb.bias"
  "downs.0.res.norm2.weight"
  "downs.0.res.norm2.bias"
  "downs.0.res.conv2.weight"
  "downs.0.res.conv2.bias"
  "downs.1.conv.weight"
  "downs.1.conv.bias"
  "downs.2.res.norm1.weight"
  "downs.2.res.norm1.bias"
  "downs.2.res.conv1.weight"
  "downs.2.res.conv1.bias"
  "downs.2.res.emb.weight"
  "downs.2.res.emb.bias"
  "downs.2.res.norm2.weight"
  "downs.2.res.norm2.bias"
  "downs.2.res.conv2.weight"
  "downs.2.res.conv2.bias"
  "downs.2.res.skip.weight"
  "downs.2.res.skip.bias"
  "downs.2.attn.norm.weight"
  "downs.2.attn.norm.bias"
  "downs.2.attn.q.weight"
  "downs.2.attn.q.bias"
  "downs.2.attn.k.weight"
  "downs.2.attn.k.bias"
  "downs.2.attn.v.weight"
  "downs.2.attn.v.bias"
  "downs.2.attn.proj.weight"
  "downs.2.attn.proj.bias"
  "mid1.norm1.weight"
  "mid1.norm1.bias"
  "mid1.conv1.weight"
  "mid1.conv1.bias"
  "mid1.emb.weight"
  "mid1.emb.bias"
  "mid1.norm2.weight"
  "mid1.norm2.bias"
  "mid1.conv2.weight"
  "mid1.conv2.bias"
  "mid-attn.norm.weight"
  "mid-attn.norm.bias"
  "mid-attn.q.weight"
  "mid-attn.q.bias"
  "mid-attn.k.weight"
  "mid-attn.k.bias"
  "mid-attn.v.weight"
  "mid-attn.v.bias"
  "mid-attn.proj.weight"
  "mid-attn.proj.bias"
  "mid2.norm1.weight"
  "mid2.norm1.bias"
  "mid2.conv1.weight"
  "mid2.conv1.bias"
  "mid2.emb.weight"
  "mid2.emb.bias"
  "mid2.norm2.weight"
  "mid2.norm2.bias"
  "mid2.conv2.weight"
  "mid2.conv2.bias"
  "ups.0.res.norm1.weight"
  "ups.0.res.norm1.bias"
  "ups.0.res.conv1.weight"
  "ups.0.res.conv1.bias"
  "ups.0.res.emb.weight"
  "ups.0.res.emb.bias"
  "ups.0.res.norm2.weight"
  "ups.0.res.norm2.bias"
  "ups.0.res.conv2.weight"
  "ups.0.res.conv2.bias"
  "ups.0.res.skip.weight"
  "ups.0.res.skip.bias"
  "ups.0.attn.norm.weight"
  "ups.0.attn.norm.bias"
  "ups.0.attn.q.weight"
  "ups.0.attn.q.bias"
  "ups.0.attn.k.weight"
  "ups.0.attn.k.bias"
  "ups.0.attn.v.weight"
  "ups.0.attn.v.bias"
  "ups.0.attn.proj.weight"
  "ups.0.attn.proj.bias"
  "ups.1.res.norm1.weight"
  "ups.1.res.norm1.bias"
  "ups.1.res.conv1.weight"
  "ups.1.res.conv1.bias"
  "ups.1.res.emb.weight"
  "ups.1.res.emb.bias"
  "ups.1.res.norm2.weight"
  "ups.1.res.norm2.bias"
  "ups.1.res.conv2.weight"
  "ups.1.res.conv2.bias"
  "ups.1.res.skip.weight"
  "ups.1.res.skip.bias"
  "ups.1.attn.norm.weight"
  "ups.1.attn.norm.bias"
  "ups.1.attn.q.weight"
  "ups.1.attn.q.bias"
  "ups.1.attn.k.weight"
  "ups.1.attn.k.bias"
  "ups.1.attn.v.weight"
  "ups.1.attn.v.bias"
  "ups.1.attn.proj.weight"
  "ups.1.attn.proj.bias"
  "ups.2.conv.weight"
  "ups.2.conv.bias"
  "ups.3.res.norm1.weight"
  "ups.3.res.norm1.bias"
  "ups.3.res.conv1.weight"
  "ups.3.res.conv1.bias"
  "ups.3.res.emb.weight"
  "ups.3.res.emb.bias"
  "ups.3.res.norm2.weight"
  "ups.3.res.norm2.bias"
  "ups.3.res.conv2.weight"
  "ups.3.res.conv2.bias"
  "ups.3.res.skip.weight"
  "ups.3.res.skip.bias"
  "ups.4.res.norm1.weight"
  "ups.4.res.norm1.bias"
  "ups.4.res.conv1.weight"
  "ups.4.res.conv1.bias"
  "ups.4.res.emb.weight"
  "ups.4.res.emb.bias"
  "ups.4.res.norm2.weight"
  "ups.4.res.norm2.bias"
  "ups.4.res.conv2.weight"
  "ups.4.res.conv2.bias"
  "ups.4.res.skip.weight"
  "ups.4.res.skip.bias"
  "out-norm.weight"
  "out-norm.bias"
  "out-conv.weight"
  "out-conv.bias")
 (state
  ("time.fc1.weight" (128 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -6.865719798654027 (0.11191440373659134 0.07685237377882004 0.0421779528260231 -0.15429459512233734) 8.666314309004512)
  ("time.fc1.bias" (128) float32 (0.12859584391117096 -0.01870925910770893 -0.0741821825504303 0.09229685366153717) -0.4533325292286463 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.09698302308762763)
  ("time.fc2.weight" (128 128) float32 (0.03898748755455017 0.07031659036874771 0.08434776961803436 0.07609569281339645) 9.88813043792743 (0.054044924676418304 -0.05908402055501938 -0.03199472650885582 -0.05443010479211807) 3.12368719956673)
  ("time.fc2.bias" (128) float32 (0.06968477368354797 -0.07394431531429291 -0.001893689506687224 0.06866707652807236) 0.6116934397723526 (0.08616866916418076 0.008451759815216064 0.005755109712481499 -0.05023972690105438) -0.4346618794013456)
  ("in-conv.weight" (32 3 3 3) float32 (-0.13131456077098846 0.12749680876731873 0.09854749590158463 0.003784302156418562) -0.47585233061909094 (0.1314907819032669 0.06218571215867996 -0.15177375078201294 0.03466052934527397) -1.9203173863420004)
  ("in-conv.bias" (32) float32 (-0.09007646888494492 -0.10876806080341339 0.177957221865654 -0.10726509243249893) -1.2012112252414227 (0.08225851505994797 -0.049284644424915314 -0.08022935688495636 -0.16379506886005402) 0.15750580506040304)
  ("downs.0.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv1.weight" (32 32 3 3) float32 (0.0161554217338562 0.04065277799963951 0.00019322925072629005 0.002694307593628764) 5.260797336307405 (0.008953789249062538 0.05507465824484825 0.04025274142622948 0.031339243054389954) -3.9506580390483608)
  ("downs.0.res.conv1.bias" (32) float32 (0.032362744212150574 -0.04560868442058563 0.044521354138851166 0.013190924189984798) 0.1249861977994442 (0.022802406921982765 -0.019593022763729095 0.021159157156944275 0.0048757861368358135) -0.15420133689227894)
  ("downs.0.res.emb.weight" (32 128) float32 (-0.018933281302452087 0.00813071709126234 0.03899532929062843 0.060882627964019775) -2.5425101954388083 (0.05248260498046875 -0.05965200439095497 -0.0680500790476799 -0.053218014538288116) -4.155683597851546)
  ("downs.0.res.emb.bias" (32) float32 (-0.05386083573102951 0.0783323273062706 -0.02301199920475483 -0.03084852173924446) -0.011336352676153183 (0.034265220165252686 -0.04296262189745903 0.02232830412685871 0.03254830464720726) -0.10304824310220614)
  ("downs.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv2.weight" (32 32 3 3) float32 (-0.05758078023791313 0.00976723711937666 0.056914087384939194 -0.05694933608174324) 0.042535445443718345 (0.05369296297430992 0.0015185860684141517 -0.050151608884334564 0.03994442895054817) -3.5792844663045273)
  ("downs.0.res.conv2.bias" (32) float32 (-0.04117709770798683 -0.033182572573423386 -0.0016976399347186089 -0.032904867082834244) 0.2973064836114645 (-0.04006895422935486 -0.02559058926999569 0.04926673695445061 0.054413169622421265) 0.24152730363172653)
  ("downs.1.conv.weight" (32 32 3 3) float32 (0.005153133533895016 0.02234588749706745 0.0019194588530808687 0.011122616939246655) -3.071825245056516 (-0.009668339975178242 0.012258593924343586 -0.015466867946088314 0.017471794039011) 2.18071114997578)
  ("downs.1.conv.bias" (32) float32 (0.025499854236841202 -0.03311285376548767 -0.027651851996779442 -0.025615857914090157) 0.020399834495037794 (-0.054848916828632355 0.031103558838367462 -0.03195207566022873 -0.02816512994468212) -0.052526070923733875)
  ("downs.2.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.2.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv1.weight" (64 32 3 3) float32 (-0.009929952211678028 -0.0313415564596653 0.031351957470178604 0.032609064131975174) -4.294901290787493 (0.013694382272660732 0.04025166109204292 0.02553141675889492 9.917855641106144e-5) 6.81979548985855)
  ("downs.2.res.conv1.bias" (64) float32 (0.050274208188056946 0.05452858284115791 0.004331775940954685 0.0034465796779841185) 0.010453239141497761 (0.0005959072732366621 0.01910722441971302 -0.04472193866968155 -0.02258393168449402) 0.29919517059728973)
  ("downs.2.res.emb.weight" (64 128) float32 (-0.002360760932788253 0.037745293229818344 -0.014998398721218109 0.061469629406929016) -0.3576689323217579 (-0.0426752008497715 0.019880594685673714 -0.04478289186954498 -0.06103895977139473) 6.217982780859664)
  ("downs.2.res.emb.bias" (64) float32 (-0.009232762269675732 -0.021283073350787163 -0.0013553056633099914 0.03823315352201462) 0.30310284841107205 (0.025231441482901573 0.005844809114933014 -0.029638390988111496 0.020902538672089577) -0.24068609557611192)
  ("downs.2.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("downs.2.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv2.weight" (64 64 3 3) float32 (-0.009879976511001587 0.02374255284667015 0.03248041868209839 0.04114980250597) 3.4674457798238336 (0.01813446544110775 0.008553355932235718 -0.0187755785882473 0.02984568476676941) 1.561758456964679)
  ("downs.2.res.conv2.bias" (64) float32 (0.016018804162740707 0.00799104105681181 -0.002545783994719386 0.00950341485440731) -0.23591935844160616 (0.016704460605978966 -0.020278360694646835 -0.030956219881772995 0.008660739287734032) -0.1409529850986007)
  ("downs.2.res.skip.weight" (64 32 1 1) float32 (-0.16168497502803802 0.10434608906507492 0.17492429912090302 -0.08436549454927444) 7.435049426734622 (-0.038321495056152344 -0.021540537476539612 -0.038288746029138565 -0.12746459245681763) -0.7871605692713262)
  ("downs.2.res.skip.bias" (64) float32 (0.06808768212795258 0.1470789909362793 -0.07182436436414719 0.1029980480670929) -0.9197511491365731 (0.17662087082862854 -0.12668371200561523 -0.1613803505897522 -0.16676217317581177) 0.14689347833693578)
  ("downs.2.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("downs.2.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.attn.q.weight" (64 64) float32 (0.09273482859134674 0.0025106817483901978 0.07340796291828156 0.10085831582546234) -0.8906231671571732 (-0.011024713516235352 -0.014647066593170166 0.019780680537223816 -0.014947772026062012) -5.7039480297021905)
  ("downs.2.attn.q.bias" (64) float32 (0.03347064554691315 0.06637710332870483 0.08673378825187683 0.06539259850978851) 0.36898624897003174 (-0.016003131866455078 0.020178109407424927 -0.06542593240737915 0.10994644463062286) 0.13402890360207598)
  ("downs.2.attn.k.weight" (64 64) float32 (-0.1231595128774643 0.06663519144058228 0.10522408783435822 -0.050282835960388184) 6.002933591604233 (-0.051783666014671326 0.01841394603252411 0.09267926216125488 0.036723002791404724) 1.7864863901691166)
  ("downs.2.attn.k.bias" (64) float32 (-0.02093665301799774 0.11190609633922577 0.021747276186943054 0.02952563762664795) -0.508353054523468 (0.030999213457107544 -0.09118124842643738 -0.009113013744354248 0.028210699558258057) 0.35910550208284736)
  ("downs.2.attn.v.weight" (64 64) float32 (-0.09233705699443817 0.008338093757629395 0.010606437921524048 0.0036757439374923706) 10.784661889076233 (0.061749160289764404 -0.08552670478820801 0.044456273317337036 0.12369255721569061) 1.5127596759669153)
  ("downs.2.attn.v.bias" (64) float32 (-0.12250156700611115 0.0796072781085968 0.08474487066268921 -0.039842113852500916) 0.021634653210639954 (0.008208319544792175 0.09487928450107574 -0.021952450275421143 0.07395130395889282) -0.14084143167092888)
  ("downs.2.attn.proj.weight" (64 64) float32 (-0.07449397444725037 -0.04942958056926727 -0.10216258466243744 -0.04564841091632843) -8.293889701366425 (-0.11501096189022064 -0.10793755948543549 0.09020599722862244 0.007529601454734802) 4.744267402270668)
  ("downs.2.attn.proj.bias" (64) float32 (0.0476098358631134 -0.048546478152275085 -0.05627252161502838 0.03990970551967621) 0.5060326457023621 (0.0989159345626831 -0.016331836581230164 -0.02151501178741455 -0.07024002075195313) -0.17301405947818232)
  ("mid1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv1.weight" (64 64 3 3) float32 (0.015602454543113708 -0.027656322345137596 -0.011882211081683636 0.01843956671655178) 6.837882770486885 (-0.015020743012428284 -0.014104689471423626 0.03336793929338455 0.01228031050413847) 0.8936940053332122)
  ("mid1.conv1.bias" (64) float32 (0.03976133093237877 0.015443886630237103 0.029433201998472214 -0.037660688161849976) 0.43166989873861894 (-0.012175197713077068 0.03265119343996048 -0.009623393416404724 0.02881811559200287) 0.06012688085703579)
  ("mid1.emb.weight" (64 128) float32 (0.05606671795248985 0.0016561498632654548 0.06426948308944702 -0.02089710347354412) 5.606002611171334 (0.03787233680486679 -0.012901339679956436 -0.07456616312265396 -0.046272341161966324) 0.5762317572811905)
  ("mid1.emb.bias" (64) float32 (-0.05697026476264 -0.029977884143590927 0.06194202974438667 -0.009409378282725811) 0.1106789244513493 (-0.02237412892282009 0.054545607417821884 -0.015758443623781204 0.060005899518728256) -0.02711514496210657)
  ("mid1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv2.weight" (64 64 3 3) float32 (0.005816375371068716 -0.04032300040125847 -0.02624782919883728 -0.009952962398529053) -3.431013910492993 (-0.03411799669265747 -0.01527540385723114 -0.011286890134215355 -0.029780209064483643) 2.9057573909384944)
  ("mid1.conv2.bias" (64) float32 (-0.03440539538860321 0.027009230107069016 -0.02250499650835991 -0.02837936207652092) -0.1761756930500269 (0.00583118200302124 -0.03826384246349335 -0.040292929857969284 -0.029187258332967758) -0.18621880664145815)
  ("mid-attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid-attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid-attn.q.weight" (64 64) float32 (-0.09223364293575287 0.06687243282794952 0.09713362157344818 0.005901694297790527) 2.7032062709331512 (0.09327548742294312 0.022930815815925598 0.007182478904724121 0.06006738543510437) -1.1114107560303372)
  ("mid-attn.q.bias" (64) float32 (-0.05075022578239441 -0.035801246762275696 -0.07339610159397125 0.02077123522758484) -0.23312021791934967 (-0.009740710258483887 -0.09642918407917023 0.05512399971485138 0.0029098689556121826) 0.27264696509373854)
  ("mid-attn.k.weight" (64 64) float32 (-0.0022110342979431152 0.00032941997051239014 -0.01057751476764679 -0.05690903961658478) -6.323117598891258 (-0.10458846390247345 -0.04570251703262329 0.044378384947776794 0.0408155620098114) -4.182249311315866)
  ("mid-attn.k.bias" (64) float32 (0.006897956132888794 0.07899048924446106 0.023493453860282898 0.10825949907302856) -0.34739039838314056 (-0.011640802025794983 0.03862707316875458 -0.12256172299385071 0.11294582486152649) -0.3774062826013911)
  ("mid-attn.v.weight" (64 64) float32 (0.029733136296272278 0.04617445170879364 -0.09263724088668823 0.12126389145851135) 2.640640214085579 (0.02357470989227295 -0.09443926811218262 -0.01421801745891571 -0.023253053426742554) -0.8702866431545013)
  ("mid-attn.v.bias" (64) float32 (-0.005403980612754822 0.10294011235237122 0.013680994510650635 0.0121401846408844) 0.5402692258358002 (0.035936906933784485 -0.11215661466121674 0.10353097319602966 -0.09650871157646179) -0.4426773803205676)
  ("mid-attn.proj.weight" (64 64) float32 (0.020173951983451843 -0.037262484431266785 0.07763251662254333 0.06519292294979095) -4.738223761320114 (0.08383667469024658 0.11283832788467407 -0.10109837353229523 0.11949564516544342) -3.1471604119056047)
  ("mid-attn.proj.bias" (64) float32 (-0.027196422219276428 -0.1152847409248352 -0.07003653049468994 0.0812145322561264) 1.6150885969400406 (0.06429779529571533 0.05373595654964447 0.11824074387550354 0.08887770771980286) -0.7560944289736198)
  ("mid2.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv1.weight" (64 64 3 3) float32 (0.0022148541174829006 0.03345357999205589 0.030186926946043968 -0.035482849925756454) -12.197316810426287 (0.019137611612677574 -0.023107677698135376 -0.0005136331310495734 -0.01556415855884552) 1.466757032974243)
  ("mid2.conv1.bias" (64) float32 (-0.002686450956389308 0.03556625172495842 -0.01286258827894926 0.002956027863547206) 0.04101898235967383 (0.03383089229464531 -0.0010206501465290785 -0.0009071628446690738 -0.010795350186526775) -0.13773458965960958)
  ("mid2.emb.weight" (64 128) float32 (0.0827280804514885 0.022445030510425568 -0.022177839651703835 -0.05462085083127022) -1.522542611075579 (-0.01740538328886032 -0.08318258821964264 0.021247996017336845 -0.06289806962013245) 3.811533240526584)
  ("mid2.emb.bias" (64) float32 (0.06541676819324493 0.08104992657899857 0.013887607492506504 -0.010662351734936237) 0.1214882712229155 (0.016530584543943405 -0.06545981764793396 -0.039108648896217346 0.024043384939432144) 0.2277443840417863)
  ("mid2.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv2.weight" (64 64 3 3) float32 (0.002713089343160391 0.03728833422064781 0.023604368790984154 -0.011782079935073853) 3.3447941743431784 (-0.020496129989624023 0.026470115408301353 -0.0330640971660614 0.036370545625686646) -1.5128941986424875)
  ("mid2.conv2.bias" (64) float32 (0.03545157611370087 0.04079272970557213 0.010644952766597271 -0.037935830652713776) -0.007172785000875592 (0.013387247920036316 0.006328200455754995 -0.03344208747148514 0.0003572205896489322) 0.24852731353921564)
  ("ups.0.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.0.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv1.weight" (64 128 3 3) float32 (-0.006710652727633715 -0.01809951849281788 0.02173485979437828 -0.020328709855675697) 7.0592402855269825 (0.023148763924837112 -0.00532678933814168 0.0219598188996315 -0.0029486988205462694) 2.23327441294462)
  ("ups.0.res.conv1.bias" (64) float32 (-0.022568650543689728 0.000857681327033788 -0.02676408551633358 -0.016508793458342552) 0.09987606067443267 (-0.02408500574529171 -0.024508431553840637 0.022939926013350487 0.006609419826418161) 0.14132429662064624)
  ("ups.0.res.emb.weight" (64 128) float32 (0.04708654433488846 -0.06285782158374786 0.03494573384523392 -0.06819410622119904) 5.848687975205394 (-0.07508408278226852 -0.019542155787348747 -0.034760940819978714 0.019759759306907654) 0.5107990769956356)
  ("ups.0.res.emb.bias" (64) float32 (0.03023509494960308 -0.08704990148544312 0.03623807057738304 -0.07997212558984756) -0.09328345255926251 (-0.02954007312655449 -0.047621142119169235 0.04558153077960014 0.025969645008444786) -0.28011668455033184)
  ("ups.0.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.0.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv2.weight" (64 64 3 3) float32 (-0.005824148654937744 -0.04091111943125725 -0.01249556802213192 -0.026257779449224472) 1.4434869879682992 (0.018255209550261497 0.035361967980861664 -0.03340763598680496 0.0018363248091191053) -0.35537589021509985)
  ("ups.0.res.conv2.bias" (64) float32 (0.021183669567108154 0.04134199023246765 0.037770356982946396 0.032097332179546356) 0.18922741571441293 (0.009328266605734825 -0.022759195417165756 0.016331270337104797 -0.007039209362119436) 0.23443111072024025)
  ("ups.0.res.skip.weight" (64 128 1 1) float32 (0.04985858127474785 0.02206360176205635 0.012174696661531925 0.011208648793399334) -3.6056768069162217 (-0.045173559337854385 -0.017493439838290215 0.040327198803424835 0.006429385859519243) -3.430230409019658)
  ("ups.0.res.skip.bias" (64) float32 (0.07285916060209274 0.019452223554253578 -0.008722764439880848 -0.06138838082551956) 0.14428330940427259 (0.025223033502697945 0.08424552530050278 -0.07749279588460922 -0.08182457834482193) -0.06904798115974764)
  ("ups.0.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.0.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.attn.q.weight" (64 64) float32 (0.04423312842845917 -0.08036388456821442 0.06568498909473419 -0.12353511154651642) -2.2681249231100082 (0.07778111100196838 0.009488344192504883 0.12373875081539154 -0.07989990711212158) 1.3902876818063483)
  ("ups.0.attn.q.bias" (64) float32 (0.009675964713096619 0.035156622529029846 0.008408382534980774 0.08969679474830627) 0.2861884534358978 (0.1002441942691803 -0.05762118101119995 -0.035462215542793274 0.010110631585121155) 0.5962699152734312)
  ("ups.0.attn.k.weight" (64 64) float32 (0.1102849692106247 -0.09387163817882538 0.03192916512489319 0.08602362871170044) 7.911519348621368 (-0.06583146750926971 0.06466706097126007 0.0744885802268982 0.024740204215049744) -6.482682069214382)
  ("ups.0.attn.k.bias" (64) float32 (-0.03209403157234192 0.0770798921585083 -0.011352285742759705 -0.027280792593955994) 0.3455604910850525 (-0.04976113140583038 -0.05771885812282562 0.0327228307723999 0.005842864513397217) -0.14095610507221407)
  ("ups.0.attn.v.weight" (64 64) float32 (-0.09371782839298248 0.023909419775009155 -0.03752830624580383 0.04783329367637634) 3.9661143869161606 (-0.08514013886451721 0.05156707763671875 -0.12045492231845856 -0.0741972029209137) -2.4734312291733587)
  ("ups.0.attn.v.bias" (64) float32 (0.047120705246925354 -0.08859054744243622 -0.0258590430021286 0.0825432687997818) 0.0373668372631073 (-0.09742747247219086 0.04330919682979584 -0.06461597979068756 -0.08703292906284332) -0.1889193728513357)
  ("ups.0.attn.proj.weight" (64 64) float32 (-0.0402897447347641 0.041588813066482544 -0.010224670171737671 -0.11609101295471191) -3.5028446465730667 (0.04649612307548523 0.0276259183883667 -0.12189291417598724 0.100185826420784) -3.7786698544666413)
  ("ups.0.attn.proj.bias" (64) float32 (-0.04993923008441925 0.08113232254981995 -0.06885159015655518 -0.020032480359077454) -0.24992477893829346 (0.09526020288467407 0.011246740818023682 -0.0407581627368927 -0.0878298282623291) -0.17648494552898766)
  ("ups.1.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.1.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv1.weight" (64 96 3 3) float32 (0.028931690379977226 0.030239343643188477 0.0309932678937912 0.03401675820350647) 1.1661341439984199 (4.113982868148014e-5 -0.007928112521767616 -0.006076507735997438 -0.004265994299203157) -2.619513540763254)
  ("ups.1.res.conv1.bias" (64) float32 (-0.017772695049643517 0.002598938997834921 -0.010120641440153122 -0.018105575814843178) -0.22305097751086578 (-0.01745999976992607 0.033614322543144226 -0.026022300124168396 -0.012135252356529236) 0.1738432866871789)
  ("ups.1.res.emb.weight" (64 128) float32 (0.037357911467552185 0.02406216226518154 0.031586628407239914 -0.07768645137548447) -1.508816720816867 (-0.06168381869792938 -0.08707085996866226 -0.08046993613243103 0.0073218028992414474) 1.3583670462783481)
  ("ups.1.res.emb.bias" (64) float32 (0.050247397273778915 -0.08026621490716934 -0.06722672283649445 -0.014141279272735119) 0.22816685437283013 (-0.0785013735294342 0.004313561134040356 0.013276763260364532 0.0201735682785511) 0.5505951784557115)
  ("ups.1.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.1.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv2.weight" (64 64 3 3) float32 (0.02841024100780487 0.007777313701808453 -0.011746441945433617 0.027149781584739685) -1.2855934493227323 (0.003558258293196559 0.03844952583312988 -0.008613482117652893 0.016091451048851013) 2.668473501751696)
  ("ups.1.res.conv2.bias" (64) float32 (0.013104449026286602 -0.03795460984110832 -0.03154049813747406 0.0006256054039113224) -0.20209424011409283 (0.009379670023918152 -0.036039482802152634 0.0311850868165493 0.02886117994785309) 0.2801136268597437)
  ("ups.1.res.skip.weight" (64 96 1 1) float32 (0.05209390074014664 0.07912337779998779 -0.027498284354805946 0.010022114962339401) 7.731998798075665 (0.0705537423491478 -0.03936951607465744 -0.018539423123002052 0.07964882254600525) 1.9299087165340114)
  ("ups.1.res.skip.bias" (64) float32 (0.014795276336371899 -0.0077164676040410995 -0.09697891771793365 -0.0807851105928421) 0.10494721622671932 (0.030644217506051064 -0.05878952890634537 0.022778183221817017 -0.07597342878580093) 0.3384377837598578)
  ("ups.1.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.1.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.attn.q.weight" (64 64) float32 (-0.03395037353038788 0.016889169812202454 -0.012047350406646729 0.06883227825164795) -3.7964082807302475 (0.06001478433609009 -0.06408765912055969 -0.09661677479743958 -0.05077241361141205) -3.8153773836473377)
  ("ups.1.attn.q.bias" (64) float32 (-0.10114946961402893 -0.009808629751205444 0.07632826268672943 0.09000997245311737) 0.035379379987716675 (-0.12104754149913788 0.05007179081439972 0.06044313311576843 0.06348854303359985) -0.11842453896229035)
  ("ups.1.attn.k.weight" (64 64) float32 (0.020781919360160828 0.11725117266178131 -0.06755773723125458 0.11853845417499542) 4.312888458371162 (-0.07346685230731964 0.06699712574481964 0.036082446575164795 -0.038439005613327026) -3.025934581333541)
  ("ups.1.attn.k.bias" (64) float32 (0.06521095335483551 0.04613284766674042 0.02181728184223175 -0.03854820132255554) 0.3081793487071991 (0.08833049237728119 0.030757546424865723 -0.012870848178863525 0.06825484335422516) 0.21959599179134742)
  ("ups.1.attn.v.weight" (64 64) float32 (0.1002330631017685 -0.055222511291503906 -0.021162688732147217 0.027660071849822998) -3.926385074853897 (0.0312175452709198 -0.07250434160232544 0.10353291034698486 0.08448858559131622) -2.680682452804347)
  ("ups.1.attn.v.bias" (64) float32 (-0.07556256651878357 -0.0593688040971756 0.08115163445472717 0.02462249994277954) -0.6490446925163269 (-0.10777680575847626 0.029892101883888245 0.06573374569416046 0.030856892466545105) 0.09268689143258527)
  ("ups.1.attn.proj.weight" (64 64) float32 (-0.03251171112060547 0.027844473719596863 -0.07771207392215729 -0.10957330465316772) 2.559390977025032 (-0.053702011704444885 -0.01288546621799469 -0.026954248547554016 -0.11755582690238953) -5.258023180110767)
  ("ups.1.attn.proj.bias" (64) float32 (-0.05103793740272522 0.09729443490505219 -0.025049686431884766 0.0029285699129104614) -0.5120540857315063 (-0.1124783456325531 -0.03220552206039429 -0.011399313807487488 -0.09553563594818115) 0.05091155021179197)
  ("ups.2.conv.weight" (64 64 3 3) float32 (-0.01098776888102293 0.03014455735683441 -0.034367635846138 -0.03722923994064331) 1.5063360171188833 (0.02739662490785122 -0.0234203040599823 0.0075303614139556885 0.01584281027317047) -2.3345139850309486)
  ("ups.2.conv.bias" (64) float32 (0.03811260312795639 0.021573981270194054 -0.03137202560901642 -0.02901851199567318) -0.06032131193205714 (0.0088898791000247 0.007041086908429861 0.038031235337257385 0.007947216741740704) 0.19526516312990233)
  ("ups.3.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.3.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv1.weight" (32 96 3 3) float32 (0.026826636865735054 0.02379617840051651 0.009892186149954796 0.006254288367927074) -1.0744847095292016 (0.0063056196086108685 -0.012568100355565548 0.025822438299655914 -0.03236936032772064) 3.331887760331215)
  ("ups.3.res.conv1.bias" (32) float32 (-0.006059490609914064 0.01914234086871147 0.016964631155133247 0.011843444779515266) 0.019784472708124667 (0.012450548820197582 0.008419040590524673 0.006101494189351797 0.001658197958022356) 0.02745636910747555)
  ("ups.3.res.emb.weight" (32 128) float32 (-0.041001275181770325 -0.07155313342809677 -0.08405358344316483 0.07029237598180771) 3.476042231781321 (-0.050200942903757095 -0.015216013416647911 0.03369877487421036 0.01902819611132145) -3.2298022694103032)
  ("ups.3.res.emb.bias" (32) float32 (-0.025848230347037315 0.054535165429115295 0.05387837067246437 0.027543524280190468) -0.03622483927756548 (-0.039634715765714645 0.05318217724561691 0.03639945015311241 -0.08109927922487259) -0.3049623965211943)
  ("ups.3.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.3.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv2.weight" (32 32 3 3) float32 (0.04873299598693848 -0.028899554163217545 0.016327057033777237 0.04233791306614876) 1.273628419666693 (0.0014816232724115252 0.005408648867160082 -0.039694055914878845 0.05338989943265915) -1.547203421267147)
  ("ups.3.res.conv2.bias" (32) float32 (-0.01677745208144188 0.01918833702802658 -0.001103200833313167 -0.048457566648721695) 0.10177668250980787 (0.0006213990855030715 0.038024649024009705 -0.019530674442648888 -0.05256252735853195) -0.08212311672581414)
  ("ups.3.res.skip.weight" (32 96 1 1) float32 (0.042482439428567886 0.036782097071409225 -0.05971691757440567 -0.018557284027338028) 5.46488820204479 (-0.020595068112015724 -0.07953549921512604 0.03930021449923515 0.09235592931509018) 4.931326240897992)
  ("ups.3.res.skip.bias" (32) float32 (-0.0436580628156662 -0.09030789136886597 0.06673254072666168 -0.04962940514087677) 0.10411157947964966 (-0.04817800968885422 0.027689460664987564 0.02677767351269722 0.06848405301570892) -0.07638451039791057)
  ("ups.4.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.4.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv1.weight" (32 64 3 3) float32 (0.018057217821478844 0.026631643995642662 -0.02276761829853058 0.032706066966056824) 1.2921127387149909 (0.03434239327907562 0.031153520569205284 -0.025245007127523422 0.039939891546964645) -0.3450457803493573)
  ("ups.4.res.conv1.bias" (32) float32 (-0.026570629328489304 -0.008336752653121948 0.03548651933670044 -0.002612615702673793) 0.07194510847330093 (0.02292291820049286 -0.0038916668854653835 0.002274125814437866 0.014874851331114769) -0.1103150888114157)
  ("ups.4.res.emb.weight" (32 128) float32 (0.04782328009605408 -0.08657383173704147 -0.03168286010622978 0.05359617620706558) -1.2597163496611188 (0.05785758048295975 -0.07395075261592865 -0.015720752999186516 -0.08819909393787384) 0.13130919774364386)
  ("ups.4.res.emb.bias" (32) float32 (0.03514944761991501 0.07744619995355606 -0.02493743598461151 -0.03599713742733002) 0.33873850107192993 (0.0067430529743433 0.036156199872493744 -0.012559276074171066 -0.03465195745229721) 0.29447910111918996)
  ("ups.4.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.4.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv2.weight" (32 32 3 3) float32 (-0.0013197021326050162 -0.021765686571598053 0.023253610357642174 -0.055051419883966446) 0.20287466871138804 (-0.03401748836040497 0.03663858398795128 -0.03937801718711853 0.026828935369849205) 3.0182828404528306)
  ("ups.4.res.conv2.bias" (32) float32 (0.04186936095356941 0.018099157139658928 -0.03963953256607056 -0.013008730486035347) 0.05139180878177285 (-0.056584034115076065 0.05059041455388069 -0.05101626738905907 0.05739299952983856) 0.048065875297436375)
  ("ups.4.res.skip.weight" (32 64 1 1) float32 (-0.0566735714673996 0.040739983320236206 -0.017378538846969604 0.052943482995033264) 4.894078806042671 (0.06214520335197449 -0.06290192902088165 -0.08229607343673706 0.08183039724826813) -0.298171804844346)
  ("ups.4.res.skip.bias" (32) float32 (-0.06027141213417053 0.048859745264053345 0.06824181973934174 0.08847999572753906) 0.23438312113285065 (-0.046811312437057495 -0.11179165542125702 0.007117226719856262 -0.024556055665016174) 0.07253851464041987)
  ("out-norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("out-norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out-conv.weight" (3 32 3 3) float32 (-0.013344879262149334 0.03726421296596527 0.04861285537481308 0.020352313295006752) 1.3001861383927462 (0.053881675004959106 -0.048915814608335495 0.05413356050848961 -0.010219704359769821) -1.3251968480929095)
  ("out-conv.bias" (3) float32 (-0.012449554167687893 0.000893126823939383 -0.04777980223298073) -0.05933622957672924 (-0.012449554167687893 0.000893126823939383 -0.04777980223298073) 0.007916417864822264))
 (frozen)
 (evaluating))
(torch/vision/diffusion (UNet #:base 32 #:mults (quote (1 2)) #:blocks 1 #:classes 3)
 (next-draw 1.4654680490493774 -1.411607027053833)
 (hparams)
 (descendants
  "time"
  "time.fc1"
  "time.fc2"
  "classes"
  "in-conv"
  "downs"
  "downs.0"
  "downs.0.res"
  "downs.0.res.norm1"
  "downs.0.res.conv1"
  "downs.0.res.emb"
  "downs.0.res.norm2"
  "downs.0.res.drop"
  "downs.0.res.conv2"
  "downs.1"
  "downs.1.conv"
  "downs.2"
  "downs.2.res"
  "downs.2.res.norm1"
  "downs.2.res.conv1"
  "downs.2.res.emb"
  "downs.2.res.norm2"
  "downs.2.res.drop"
  "downs.2.res.conv2"
  "downs.2.res.skip"
  "downs.2.attn"
  "downs.2.attn.norm"
  "downs.2.attn.q"
  "downs.2.attn.k"
  "downs.2.attn.v"
  "downs.2.attn.proj"
  "mid1"
  "mid1.norm1"
  "mid1.conv1"
  "mid1.emb"
  "mid1.norm2"
  "mid1.drop"
  "mid1.conv2"
  "mid-attn"
  "mid-attn.norm"
  "mid-attn.q"
  "mid-attn.k"
  "mid-attn.v"
  "mid-attn.proj"
  "mid2"
  "mid2.norm1"
  "mid2.conv1"
  "mid2.emb"
  "mid2.norm2"
  "mid2.drop"
  "mid2.conv2"
  "ups"
  "ups.0"
  "ups.0.res"
  "ups.0.res.norm1"
  "ups.0.res.conv1"
  "ups.0.res.emb"
  "ups.0.res.norm2"
  "ups.0.res.drop"
  "ups.0.res.conv2"
  "ups.0.res.skip"
  "ups.0.attn"
  "ups.0.attn.norm"
  "ups.0.attn.q"
  "ups.0.attn.k"
  "ups.0.attn.v"
  "ups.0.attn.proj"
  "ups.1"
  "ups.1.res"
  "ups.1.res.norm1"
  "ups.1.res.conv1"
  "ups.1.res.emb"
  "ups.1.res.norm2"
  "ups.1.res.drop"
  "ups.1.res.conv2"
  "ups.1.res.skip"
  "ups.1.attn"
  "ups.1.attn.norm"
  "ups.1.attn.q"
  "ups.1.attn.k"
  "ups.1.attn.v"
  "ups.1.attn.proj"
  "ups.2"
  "ups.2.conv"
  "ups.3"
  "ups.3.res"
  "ups.3.res.norm1"
  "ups.3.res.conv1"
  "ups.3.res.emb"
  "ups.3.res.norm2"
  "ups.3.res.drop"
  "ups.3.res.conv2"
  "ups.3.res.skip"
  "ups.4"
  "ups.4.res"
  "ups.4.res.norm1"
  "ups.4.res.conv1"
  "ups.4.res.emb"
  "ups.4.res.norm2"
  "ups.4.res.drop"
  "ups.4.res.conv2"
  "ups.4.res.skip"
  "out-norm"
  "out-conv")
 (parameters
  "time.fc1.weight"
  "time.fc1.bias"
  "time.fc2.weight"
  "time.fc2.bias"
  "classes.weight"
  "in-conv.weight"
  "in-conv.bias"
  "downs.0.res.norm1.weight"
  "downs.0.res.norm1.bias"
  "downs.0.res.conv1.weight"
  "downs.0.res.conv1.bias"
  "downs.0.res.emb.weight"
  "downs.0.res.emb.bias"
  "downs.0.res.norm2.weight"
  "downs.0.res.norm2.bias"
  "downs.0.res.conv2.weight"
  "downs.0.res.conv2.bias"
  "downs.1.conv.weight"
  "downs.1.conv.bias"
  "downs.2.res.norm1.weight"
  "downs.2.res.norm1.bias"
  "downs.2.res.conv1.weight"
  "downs.2.res.conv1.bias"
  "downs.2.res.emb.weight"
  "downs.2.res.emb.bias"
  "downs.2.res.norm2.weight"
  "downs.2.res.norm2.bias"
  "downs.2.res.conv2.weight"
  "downs.2.res.conv2.bias"
  "downs.2.res.skip.weight"
  "downs.2.res.skip.bias"
  "downs.2.attn.norm.weight"
  "downs.2.attn.norm.bias"
  "downs.2.attn.q.weight"
  "downs.2.attn.q.bias"
  "downs.2.attn.k.weight"
  "downs.2.attn.k.bias"
  "downs.2.attn.v.weight"
  "downs.2.attn.v.bias"
  "downs.2.attn.proj.weight"
  "downs.2.attn.proj.bias"
  "mid1.norm1.weight"
  "mid1.norm1.bias"
  "mid1.conv1.weight"
  "mid1.conv1.bias"
  "mid1.emb.weight"
  "mid1.emb.bias"
  "mid1.norm2.weight"
  "mid1.norm2.bias"
  "mid1.conv2.weight"
  "mid1.conv2.bias"
  "mid-attn.norm.weight"
  "mid-attn.norm.bias"
  "mid-attn.q.weight"
  "mid-attn.q.bias"
  "mid-attn.k.weight"
  "mid-attn.k.bias"
  "mid-attn.v.weight"
  "mid-attn.v.bias"
  "mid-attn.proj.weight"
  "mid-attn.proj.bias"
  "mid2.norm1.weight"
  "mid2.norm1.bias"
  "mid2.conv1.weight"
  "mid2.conv1.bias"
  "mid2.emb.weight"
  "mid2.emb.bias"
  "mid2.norm2.weight"
  "mid2.norm2.bias"
  "mid2.conv2.weight"
  "mid2.conv2.bias"
  "ups.0.res.norm1.weight"
  "ups.0.res.norm1.bias"
  "ups.0.res.conv1.weight"
  "ups.0.res.conv1.bias"
  "ups.0.res.emb.weight"
  "ups.0.res.emb.bias"
  "ups.0.res.norm2.weight"
  "ups.0.res.norm2.bias"
  "ups.0.res.conv2.weight"
  "ups.0.res.conv2.bias"
  "ups.0.res.skip.weight"
  "ups.0.res.skip.bias"
  "ups.0.attn.norm.weight"
  "ups.0.attn.norm.bias"
  "ups.0.attn.q.weight"
  "ups.0.attn.q.bias"
  "ups.0.attn.k.weight"
  "ups.0.attn.k.bias"
  "ups.0.attn.v.weight"
  "ups.0.attn.v.bias"
  "ups.0.attn.proj.weight"
  "ups.0.attn.proj.bias"
  "ups.1.res.norm1.weight"
  "ups.1.res.norm1.bias"
  "ups.1.res.conv1.weight"
  "ups.1.res.conv1.bias"
  "ups.1.res.emb.weight"
  "ups.1.res.emb.bias"
  "ups.1.res.norm2.weight"
  "ups.1.res.norm2.bias"
  "ups.1.res.conv2.weight"
  "ups.1.res.conv2.bias"
  "ups.1.res.skip.weight"
  "ups.1.res.skip.bias"
  "ups.1.attn.norm.weight"
  "ups.1.attn.norm.bias"
  "ups.1.attn.q.weight"
  "ups.1.attn.q.bias"
  "ups.1.attn.k.weight"
  "ups.1.attn.k.bias"
  "ups.1.attn.v.weight"
  "ups.1.attn.v.bias"
  "ups.1.attn.proj.weight"
  "ups.1.attn.proj.bias"
  "ups.2.conv.weight"
  "ups.2.conv.bias"
  "ups.3.res.norm1.weight"
  "ups.3.res.norm1.bias"
  "ups.3.res.conv1.weight"
  "ups.3.res.conv1.bias"
  "ups.3.res.emb.weight"
  "ups.3.res.emb.bias"
  "ups.3.res.norm2.weight"
  "ups.3.res.norm2.bias"
  "ups.3.res.conv2.weight"
  "ups.3.res.conv2.bias"
  "ups.3.res.skip.weight"
  "ups.3.res.skip.bias"
  "ups.4.res.norm1.weight"
  "ups.4.res.norm1.bias"
  "ups.4.res.conv1.weight"
  "ups.4.res.conv1.bias"
  "ups.4.res.emb.weight"
  "ups.4.res.emb.bias"
  "ups.4.res.norm2.weight"
  "ups.4.res.norm2.bias"
  "ups.4.res.conv2.weight"
  "ups.4.res.conv2.bias"
  "ups.4.res.skip.weight"
  "ups.4.res.skip.bias"
  "out-norm.weight"
  "out-norm.bias"
  "out-conv.weight"
  "out-conv.bias")
 (state
  ("time.fc1.weight" (128 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -6.865719798654027 (0.11191440373659134 0.07685237377882004 0.0421779528260231 -0.15429459512233734) 8.666314309004512)
  ("time.fc1.bias" (128) float32 (0.12859584391117096 -0.01870925910770893 -0.0741821825504303 0.09229685366153717) -0.4533325292286463 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.09698302308762763)
  ("time.fc2.weight" (128 128) float32 (0.03898748755455017 0.07031659036874771 0.08434776961803436 0.07609569281339645) 9.88813043792743 (0.054044924676418304 -0.05908402055501938 -0.03199472650885582 -0.05443010479211807) 3.12368719956673)
  ("time.fc2.bias" (128) float32 (0.06968477368354797 -0.07394431531429291 -0.001893689506687224 0.06866707652807236) 0.6116934397723526 (0.08616866916418076 0.008451759815216064 0.005755109712481499 -0.05023972690105438) -0.4346618794013456)
  ("classes.weight" (4 128) float32 (0.5679543614387512 -0.6024141907691956 -1.6467063426971436 1.193153977394104) -22.974625162605662 (1.417535424232483 0.5047006011009216 -1.459969401359558 0.7005517482757568) -28.894523114000826)
  ("in-conv.weight" (32 3 3 3) float32 (0.1529015451669693 -0.045509908348321915 -0.17243213951587677 0.1905129998922348) -2.6148947556503117 (0.027273166924715042 0.1653788834810257 -0.04286313056945801 0.1291143000125885) -1.3076111616881396)
  ("in-conv.bias" (32) float32 (-0.06417472660541534 -0.16261520981788635 -0.14556008577346802 0.14614036679267883) -0.4462778577581048 (-0.16133537888526917 -0.037975188344717026 0.06608401238918304 -0.05858827009797096) -0.24814531111876828)
  ("downs.0.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv1.weight" (32 32 3 3) float32 (-0.023745359852910042 0.0288059301674366 -0.0518309585750103 -0.016237888485193253) 5.27386377314815 (-0.0023016182240098715 0.04426310583949089 -0.05598723515868187 0.05712948366999626) 3.8024157370031886)
  ("downs.0.res.conv1.bias" (32) float32 (0.040834009647369385 -0.037882860749959946 -0.015434358268976212 0.012348998337984085) 0.036227569449692965 (0.05261443927884102 -0.02656003087759018 -0.0010077522601932287 0.05142934247851372) 0.0026874236661162537)
  ("downs.0.res.emb.weight" (32 128) float32 (0.042641788721084595 -0.042429063469171524 -0.0035970332100987434 0.001998329535126686) -2.233787592331282 (0.011189323849976063 -0.03001582622528076 -0.013926645740866661 0.06678862124681473) 5.254142505889644)
  ("downs.0.res.emb.bias" (32) float32 (-0.005985727068036795 0.05241541191935539 -0.020543258637189865 0.0003541283658705652) 0.031179154699202627 (0.043726660311222076 -0.02612750604748726 -0.07474219799041748 0.04395710676908493) 0.25830684026138484)
  ("downs.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv2.weight" (32 32 3 3) float32 (0.04770997166633606 -0.04460315406322479 0.045154720544815063 0.058337461203336716) -0.15443597785451857 (-0.00732611957937479 -0.05065927654504776 -0.0587797574698925 0.0014613787643611431) 2.6136859242299972)
  ("downs.0.res.conv2.bias" (32) float32 (-0.05533560737967491 -0.014815586619079113 0.045254308730363846 -0.008858803659677505) -0.23536911059636623 (-0.009170438162982464 0.005048047285526991 0.023680241778492928 0.01203930377960205) -0.022856416743694985)
  ("downs.1.conv.weight" (32 32 3 3) float32 (0.04405342414975166 -0.014165653847157955 0.02433430403470993 0.01971735619008541) -1.759403439176367 (0.05013348162174225 -0.013038774020969868 -0.04696499928832054 -0.04310828819870949) -1.2516292236845106)
  ("downs.1.conv.bias" (32) float32 (0.05878341197967529 0.007375326007604599 -0.044301241636276245 0.021769050508737564) 0.11542281066067517 (0.022477462887763977 -0.02904164418578148 -0.0024260429199784994 -0.021860824897885323) 0.09463041174531742)
  ("downs.2.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.2.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv1.weight" (64 32 3 3) float32 (-0.00453721359372139 -0.04761646315455437 0.044053368270397186 0.023910194635391235) -3.7054904292826905 (-0.0586293488740921 -0.04387948289513588 0.00279979407787323 0.027025310322642326) -7.432492479227379)
  ("downs.2.res.conv1.bias" (64) float32 (0.004180040210485458 -0.023975634947419167 -0.017262373119592667 -0.052269406616687775) 0.36442369590804446 (0.02004670538008213 -0.019565951079130173 0.049362972378730774 -0.0047687264159321785) -0.21913267819223767)
  ("downs.2.res.emb.weight" (64 128) float32 (-0.07828989624977112 -0.019306901842355728 0.0855126902461052 -0.013548651710152626) -0.7267523318969324 (-0.014100512489676476 -0.08229441940784454 0.02946043573319912 -0.0338166169822216) -6.637220594537323)
  ("downs.2.res.emb.bias" (64) float32 (0.07408791780471802 -0.056607864797115326 -0.05009979009628296 -0.03643130138516426) -0.6060071045067161 (0.052285272628068924 0.07993610203266144 0.06817550957202911 -0.014309939928352833) 0.5138453373020457)
  ("downs.2.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("downs.2.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv2.weight" (64 64 3 3) float32 (0.033140879124403 -0.034415051341056824 0.038112327456474304 -0.03549114614725113) 3.003186921395468 (-0.014970466494560242 -0.02544509433209896 0.0035651675425469875 0.026182930916547775) -1.1120733634138018)
  ("downs.2.res.conv2.bias" (64) float32 (0.01738797128200531 -0.03180180490016937 -0.02646617218852043 0.01135983131825924) -0.030212523124646395 (0.023725947365164757 0.02185181900858879 -0.03799784928560257 -0.032023243606090546) 0.047419234941680516)
  ("downs.2.res.skip.weight" (64 32 1 1) float32 (-0.07857771962881088 -0.06239507719874382 0.0892210602760315 -0.014730365015566349) 6.161697575931612 (0.1375749260187149 -0.07687102258205414 -0.09801902621984482 0.04760389402508736) 1.2775973998068277)
  ("downs.2.res.skip.bias" (64) float32 (0.013905108906328678 0.05925564467906952 0.14693337678909302 -0.03322463482618332) -0.8863843358121812 (-0.030578549951314926 0.11738868802785873 -0.15535837411880493 0.08289654552936554) 1.1348909668938492)
  ("downs.2.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("downs.2.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.attn.q.weight" (64 64) float32 (0.01461726427078247 -0.07551698386669159 0.06257025897502899 0.07973849773406982) 0.9823169261217117 (-0.06934408843517303 -0.10806646943092346 0.05168730020523071 0.08436053991317749) 5.982450760252027)
  ("downs.2.attn.q.bias" (64) float32 (0.09475892782211304 -0.08862699568271637 -0.0688757449388504 0.08074469864368439) -0.23898117244243622 (0.0659557580947876 0.06965643167495728 0.08607865869998932 0.09920383989810944) 0.9157441966383265)
  ("downs.2.attn.k.weight" (64 64) float32 (-0.11838516592979431 0.036009758710861206 -0.06136493384838104 -0.00817127525806427) 3.863615110516548 (0.10342790186405182 -0.06033924221992493 0.0981663167476654 0.0437825471162796) -1.5805248360163753)
  ("downs.2.attn.k.bias" (64) float32 (-0.012051776051521301 -0.03533284366130829 -0.10374961793422699 -0.10618194937705994) 0.3633837103843689 (-0.05177085101604462 -0.03248818218708038 0.06955583393573761 -0.05262240767478943) 0.2948672011045265)
  ("downs.2.attn.v.weight" (64 64) float32 (0.11016161739826202 -0.002322673797607422 0.035761758685112 -0.11753973364830017) 10.335507154464722 (0.0758725255727768 0.028511375188827515 -0.10047587752342224 0.08738553524017334) -2.4066253154650785)
  ("downs.2.attn.v.bias" (64) float32 (-0.047870948910713196 0.1062803566455841 0.08651895821094513 0.06495368480682373) 0.6015816628932953 (0.11552649736404419 -0.052420660853385925 0.060926586389541626 0.0192527174949646) 0.34518471209232604)
  ("downs.2.attn.proj.weight" (64 64) float32 (-0.10600733757019043 -0.10099607706069946 0.05795310437679291 0.009926408529281616) -7.621652573347092 (-0.0775536447763443 -0.08181123435497284 -0.027319326996803284 -0.1133040189743042) -5.30590653340076)
  ("downs.2.attn.proj.bias" (64) float32 (0.02456974983215332 0.06656734645366669 -0.08534787595272064 -0.07615296542644501) -0.10699129104614258 (-0.09894059598445892 0.06102387607097626 0.018319234251976013 0.07025507092475891) 0.090803418873865)
  ("mid1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv1.weight" (64 64 3 3) float32 (-0.015971526503562927 -0.025971224531531334 0.014942243695259094 -0.020512372255325317) 6.602321364026466 (0.03668726608157158 0.02846476435661316 -0.003744751214981079 -0.025863390415906906) -0.6588108048722874)
  ("mid1.conv1.bias" (64) float32 (0.016476159915328026 -0.02755391225218773 0.0017450849991291761 0.012828449718654156) 0.2316159601759864 (0.029092496261000633 0.03616222366690636 0.03216218203306198 -0.03422507271170616) 0.04553111522479095)
  ("mid1.emb.weight" (64 128) float32 (-0.04626678675413132 0.06698904186487198 0.027456479147076607 0.04328484460711479) 5.600352704473153 (0.016077768057584763 -0.01711438037455082 -0.030007049441337585 0.013936012983322144) 0.7454250866162333)
  ("mid1.emb.bias" (64) float32 (-0.06253321468830109 0.04305674508213997 0.042656876146793365 -0.0333985835313797) -0.14779842202551663 (-0.02118237316608429 -0.014312468469142914 0.025302881374955177 0.05691158398985863) 0.13116311997621313)
  ("mid1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv2.weight" (64 64 3 3) float32 (-0.006511946674436331 -0.014723718166351318 -0.027923893183469772 0.00897155236452818) -4.061122168435986 (0.024927562102675438 0.011333739385008812 -0.013726463541388512 0.012077595107257366) -2.9500389415750337)
  ("mid1.conv2.bias" (64) float32 (-0.014984389767050743 0.008905689232051373 0.023847362026572227 0.03012373112142086) 0.2614207639126107 (0.0072985440492630005 0.03367752954363823 0.017576679587364197 0.004068747162818909) -0.2354594605493815)
  ("mid-attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid-attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid-attn.q.weight" (64 64) float32 (0.05734311044216156 -0.102457195520401 -0.04509449005126953 0.0909767895936966) 0.27385537326335907 (-0.008247464895248413 0.004692479968070984 -0.08415532112121582 0.035325899720191956) 1.8815914519568968)
  ("mid-attn.q.bias" (64) float32 (-0.059478551149368286 0.10526685416698456 0.08186529576778412 0.037393197417259216) -0.7334461957216263 (0.032654181122779846 -0.09375180304050446 -0.023925289511680603 0.08011764287948608) 0.4442203297326499)
  ("mid-attn.k.weight" (64 64) float32 (0.11973001062870026 0.0008127391338348389 0.11077265441417694 0.07900305092334747) 0.032756030559539795 (0.11515547335147858 0.12012919783592224 0.07602308690547943 -0.0013717114925384521) 3.229021872587639)
  ("mid-attn.k.bias" (64) float32 (0.020545706152915955 -0.08988058567047119 0.026619628071784973 -0.030975341796875) 0.30208976566791534 (0.10650604963302612 -0.11281169950962067 -0.0588516891002655 -0.03282530605792999) -0.7131581917683119)
  ("mid-attn.v.weight" (64 64) float32 (-0.017292499542236328 -0.0631580799818039 -0.037958353757858276 -0.01019372045993805) 0.11598038673400879 (0.013211563229560852 0.06995978951454163 0.013695940375328064 0.025983497500419617) 3.624924865551069)
  ("mid-attn.v.bias" (64) float32 (-0.08012948930263519 0.056190311908721924 -0.08192859590053558 0.04922585189342499) 0.3616993725299835 (0.10181815922260284 0.07891149818897247 0.09246517717838287 -0.07766637206077576) -0.6842948480725513)
  ("mid-attn.proj.weight" (64 64) float32 (0.1248214989900589 0.10662169754505157 0.10596176981925964 0.05867111682891846) -4.024719133973122 (0.06939783692359924 -0.0429903119802475 -0.05398668348789215 0.0650603175163269) 2.240496474977489)
  ("mid-attn.proj.bias" (64) float32 (-0.10912391543388367 -0.052284643054008484 0.11528095602989197 0.06288447976112366) -0.029415324330329895 (-0.11480523645877838 0.12194645404815674 0.119810551404953 0.01720374822616577) -0.006671501467039681)
  ("mid2.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv1.weight" (64 64 3 3) float32 (0.008287857286632061 0.035854972898960114 0.036138154566287994 0.03624194860458374) -11.03066982931891 (-0.027284931391477585 0.03511407971382141 0.005225415341556072 -0.010581235401332378) -0.43129337014329305)
  ("mid2.conv1.bias" (64) float32 (-0.0399325005710125 0.02624356374144554 -0.005209028720855713 -0.0013387402286753058) -0.17358698800671846 (0.020768648013472557 -0.02514064311981201 0.02110416255891323 0.018733054399490356) 0.14867731150768893)
  ("mid2.emb.weight" (64 128) float32 (0.08135892450809479 -6.926834612386301e-5 0.02228822186589241 0.02438870631158352) -2.26888321962997 (-0.006412864197045565 0.011814098805189133 -0.0067819757387042046 0.07761445641517639) -2.541800967922333)
  ("mid2.emb.bias" (64) float32 (0.012795351445674896 0.0051863593980669975 -0.08423451334238052 0.040159180760383606) 0.04386140263522975 (-0.0751245990395546 0.02879779227077961 -0.02131902426481247 0.05500984564423561) -0.013349651017223775)
  ("mid2.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv2.weight" (64 64 3 3) float32 (-0.00300317513756454 0.019514163956046104 -0.03887760266661644 0.006739075295627117) 3.9706867262864307 (-0.030610617250204086 0.0070487214252352715 -0.03750164434313774 0.030835583806037903) 0.8444226283986866)
  ("mid2.conv2.bias" (64) float32 (-0.0029614469967782497 0.02357599139213562 0.02961733005940914 -0.028391744941473007) 0.03079060441814363 (0.0009387284517288208 -0.037427421659231186 0.03266855329275131 0.011131664738059044) -0.013029128383314957)
  ("ups.0.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.0.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv1.weight" (64 128 3 3) float32 (-0.023977475240826607 -0.015999896451830864 -0.005176999140530825 -0.01431747805327177) 6.300992211253913 (-0.016198039054870605 0.020866377279162407 -0.028289351612329483 0.027254976332187653) -2.464914043677671)
  ("ups.0.res.conv1.bias" (64) float32 (0.006982289254665375 -0.012591603212058544 0.0074251084588468075 -0.009393640793859959) 0.061952696793014184 (-0.010750902816653252 -0.007805926725268364 -0.0002895980142056942 -0.02095099911093712) -0.009000344615922284)
  ("ups.0.res.emb.weight" (64 128) float32 (0.02449147030711174 0.07212822139263153 -0.04888034239411354 -0.0835408866405487) 8.232290699201258 (-0.04826520010828972 -0.010235141031444073 -0.08117128163576126 0.08670023083686829) 0.5901670292417409)
  ("ups.0.res.emb.bias" (64) float32 (0.08823202550411224 -0.05302728712558746 -0.035772714763879776 -0.02965954877436161) -0.5290357561316341 (0.018374614417552948 0.06138233095407486 0.006502763368189335 -0.0031208686996251345) 0.6236369594732484)
  ("ups.0.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.0.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv2.weight" (64 64 3 3) float32 (-0.006856153719127178 0.0032810966949909925 0.025864195078611374 -0.03211013227701187) 1.5369782126422251 (0.03551230952143669 0.03387463092803955 -0.03220101818442345 -0.027866333723068237) -0.30127194625674236)
  ("ups.0.res.conv2.bias" (64) float32 (-0.0009415994281880558 0.0063166869804263115 -0.012853140942752361 0.01792440377175808) 0.22278339677723125 (0.019698744639754295 -0.004762803670018911 0.027081146836280823 0.0005583366146311164) 0.09309677218230203)
  ("ups.0.res.skip.weight" (64 128 1 1) float32 (-0.08165447413921356 -0.06466391682624817 0.007169811055064201 0.007012972142547369) -4.464055814116932 (-0.029290741309523582 -0.05873961001634598 0.02473023161292076 -0.06966081261634827) 2.783716054829446)
  ("ups.0.res.skip.bias" (64) float32 (-0.05909896269440651 -0.04313935339450836 0.06138669326901436 -0.022113902494311333) -0.5536161641939543 (0.01193674560636282 -0.07907119393348694 -0.045797303318977356 -0.08829521387815475) -0.7378504854630312)
  ("ups.0.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.0.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.attn.q.weight" (64 64) float32 (-0.10965046286582947 -0.04336756467819214 -0.1217896044254303 0.09461154043674469) -1.0997076332569122 (0.014647349715232849 0.012659966945648193 -0.02784845232963562 0.1155872493982315) -0.6777593909810165)
  ("ups.0.attn.q.bias" (64) float32 (-0.04479794204235077 -0.11821259558200836 0.027265191078186035 0.11488883197307587) -0.5792951881885529 (-0.06095796823501587 -0.0635581761598587 0.013448193669319153 0.05179029703140259) -0.2699450741231808)
  ("ups.0.attn.k.weight" (64 64) float32 (0.07611790299415588 -0.12119323015213013 0.12220801413059235 0.11746855080127716) 7.8182759284973145 (0.08705990016460419 -0.009707033634185791 -0.05876137316226959 -0.05000966787338257) 7.725943286878046)
  ("ups.0.attn.k.bias" (64) float32 (-0.1068325936794281 -0.06693866848945618 0.05235359072685242 -0.06232093274593353) 0.4034218490123749 (0.04604963958263397 -0.00020298361778259277 0.09331619739532471 -0.08105747401714325) -0.09079826356974077)
  ("ups.0.attn.v.weight" (64 64) float32 (-0.026945486664772034 0.034998998045921326 0.007748961448669434 0.03777529299259186) 4.090618297457695 (0.03263799846172333 0.11361061036586761 0.10115104913711548 -0.016417711973190308) 1.2932279122104777)
  ("ups.0.attn.v.bias" (64) float32 (-0.10263748466968536 -0.010969340801239014 0.037123262882232666 -0.03402151167392731) 0.7808439135551453 (0.027220770716667175 0.0806335061788559 0.12483696639537811 0.06702330708503723) 0.11533423680262411)
  ("ups.0.attn.proj.weight" (64 64) float32 (0.07482510805130005 -0.1198660284280777 -0.058876439929008484 -0.10994306206703186) -4.564460560679436 (0.07424168288707733 -0.061031803488731384 0.0714779943227768 -0.10454244911670685) 0.8711543895259224)
  ("ups.0.attn.proj.bias" (64) float32 (-0.036469608545303345 -0.073487788438797 -0.09878095984458923 0.02816818654537201) 0.035466670989990234 (0.041797369718551636 -0.11321531236171722 0.11724947392940521 -0.08949680626392365) -0.6676601429102793)
  ("ups.1.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.1.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv1.weight" (64 96 3 3) float32 (0.011116067878901958 -0.014305045828223228 0.030914051458239555 0.00654252665117383) 0.8559930097807182 (-0.004052029922604561 0.0041411267593503 0.009653928689658642 -0.005718294531106949) 2.7606793222389303)
  ("ups.1.res.conv1.bias" (64) float32 (-0.008390096016228199 -0.024139339104294777 0.02003190480172634 -0.012773150578141212) 0.0869326529209502 (0.02121891640126705 0.019949929788708687 0.025342941284179688 -0.01021413505077362) 0.059825600028991406)
  ("ups.1.res.emb.weight" (64 128) float32 (0.00018349684251006693 -0.048955775797367096 0.0731845423579216 0.08410662412643433) -1.8491177188998336 (-0.013279744423925877 0.050629615783691406 -0.07254540175199509 0.014460941776633263) 0.669601961313607)
  ("ups.1.res.emb.bias" (64) float32 (0.04067756608128548 -0.05804700031876564 0.05332348495721817 -0.07961556315422058) 0.7207540145609528 (0.06082044169306755 -0.08072637766599655 0.06388343125581741 -0.014606401324272156) -0.14777319779637266)
  ("ups.1.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.1.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv2.weight" (64 64 3 3) float32 (-0.03350887447595596 -0.015573009848594666 0.02377440594136715 -0.0009399205446243286) -1.341264397496161 (-0.041575200855731964 0.009311298839747906 -0.0038103610277175903 0.004832690116018057) -2.565764805739482)
  ("ups.1.res.conv2.bias" (64) float32 (-0.029942180961370468 -0.03289150819182396 0.024233734235167503 0.012892778031527996) -0.20327251846902072 (0.023533960804343224 0.01273055374622345 -0.020569395273923874 -0.020496835932135582) -0.11168663567303849)
  ("ups.1.res.skip.weight" (64 96 1 1) float32 (-0.05623364821076393 -0.0531001016497612 0.015333898365497589 -0.09782552719116211) 8.112641050948014 (-0.06217716634273529 -0.025049934163689613 -0.09031340479850769 0.044299833476543427) -2.797110980637214)
  ("ups.1.res.skip.bias" (64) float32 (-0.08553144335746765 -0.08836225420236588 -0.07773251086473465 -0.08486368507146835) -0.5030469249468297 (-0.034853167831897736 0.028769029304385185 0.017020294442772865 0.05653011426329613) -0.03984200454997244)
  ("ups.1.attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.1.attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.attn.q.weight" (64 64) float32 (-0.09622742235660553 -0.027674049139022827 -0.0514245480298996 0.05395682156085968) -1.6445302516222 (-0.014931738376617432 -0.12499034404754639 -0.08985848724842072 0.07386630773544312) 5.467633954266659)
  ("ups.1.attn.q.bias" (64) float32 (0.11645938456058502 -0.03712137043476105 0.05129367113113403 -0.008539676666259766) -0.5118099004030228 (-0.002782002091407776 -0.10042749345302582 -0.1155811995267868 0.10927590727806091) -0.03094881427615903)
  ("ups.1.attn.k.weight" (64 64) float32 (0.01644378900527954 -0.021528273820877075 -0.10301509499549866 -0.0005632340908050537) 2.9420264065265656 (-0.05477622151374817 0.0018931180238723755 0.0717426985502243 0.11946959793567657) 3.225331365827081)
  ("ups.1.attn.k.bias" (64) float32 (-0.044163778424263 0.12402763962745667 -0.12143291532993317 0.1244928240776062) -0.719878762960434 (-0.07668103277683258 0.061898067593574524 -0.020843803882598877 0.07322114706039429) -0.09835396267794166)
  ("ups.1.attn.v.weight" (64 64) float32 (-0.10804754495620728 0.10131213068962097 -0.08087201416492462 0.011710718274116516) -2.4513955861330032 (0.09007471799850464 -0.11617003381252289 0.01045440137386322 -0.07516346871852875) 2.487305133085179)
  ("ups.1.attn.v.bias" (64) float32 (0.008942455053329468 0.12482868134975433 -0.0706397294998169 -0.030429482460021973) 0.06625829637050629 (0.077230304479599 0.0345083624124527 0.05410283803939819 0.10417512059211731) 0.24140841672955377)
  ("ups.1.attn.proj.weight" (64 64) float32 (-0.05025240778923035 0.1180766224861145 0.039447590708732605 0.10535454750061035) -1.794886752963066 (0.009970635175704956 0.12379971146583557 -0.06956888735294342 0.10958759486675262) 3.629974804795835)
  ("ups.1.attn.proj.bias" (64) float32 (0.01403219997882843 0.07871446013450623 0.034305229783058167 -0.03632642328739166) -0.7072359323501587 (0.03317898511886597 -0.07225668430328369 0.0938258171081543 -0.09682819247245789) -0.035209281392281744)
  ("ups.2.conv.weight" (64 64 3 3) float32 (0.037743743509054184 -0.0019189914455637336 -0.028749167919158936 0.002836192725226283) 3.1868378006256535 (-0.003372411010786891 5.466739457915537e-5 -0.004370927810668945 -0.0005801121587865055) 1.9386099146713502)
  ("ups.2.conv.bias" (64) float32 (-0.019170796498656273 -0.007901763543486595 0.027797242626547813 0.014336804859340191) 0.15185351441323292 (0.03228228539228439 -0.002231334801763296 -0.002018566010519862 0.014894451014697552) 0.054577882022132915)
  ("ups.3.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.3.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv1.weight" (32 96 3 3) float32 (-0.030377915129065514 0.0029717888683080673 -0.022732030600309372 0.020374249666929245) -1.709512150921796 (-0.023461444303393364 0.006003174465149641 0.003576569491997361 -0.027196424081921577) -3.2360045267618984)
  ("ups.3.res.conv1.bias" (32) float32 (0.02440888062119484 -0.007941638119518757 -0.020073840394616127 0.0037577892653644085) 0.029892692633438855 (0.01606106013059616 -0.018664155155420303 0.032255977392196655 -0.031163616105914116) 0.01493706474943532)
  ("ups.3.res.emb.weight" (32 128) float32 (-0.07404208928346634 -0.01897897757589817 0.01534964982420206 0.06816182285547256) 3.865562338327436 (-0.04115349054336548 0.07205073535442352 0.07906119525432587 -0.07816243916749954) 3.8898346641917296)
  ("ups.3.res.emb.bias" (32) float32 (-0.009891570545732975 -0.018374992534518242 -0.05922466516494751 -0.03465234860777855) -0.6495692599564791 (0.04280909150838852 -0.08287913352251053 0.030401553958654404 -0.07442165166139603) 0.11891250843107765)
  ("ups.3.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.3.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv2.weight" (32 32 3 3) float32 (-0.04562265798449516 -0.00023916931240819395 0.033383410423994064 0.05882996320724487) 1.9303302066050492 (-0.05085202679038048 -0.03254467993974686 0.04867801442742348 0.04714081436395645) 1.9976418555522306)
  ("ups.3.res.conv2.bias" (32) float32 (-0.05401129275560379 0.042057104408741 0.04813413321971893 0.030453704297542572) 0.07593149645254016 (0.054922521114349365 0.04302357882261276 -0.039377596229314804 -0.023430099710822105) -0.2570165444348925)
  ("ups.3.res.skip.weight" (32 96 1 1) float32 (-0.03484436124563217 -0.09553645551204681 0.04115178436040878 -0.10172297805547714) 4.1364213854686795 (-0.011572511866688728 -0.06920871883630753 -0.0601126030087471 -0.04491627588868141) -5.025748364850905)
  ("ups.3.res.skip.bias" (32) float32 (-0.0857141762971878 0.030416686087846756 0.02589796856045723 -0.10202249884605408) 0.24754445301368833 (0.05995989963412285 -0.004840346053242683 0.06419862061738968 -0.026034442707896233) 0.06310799222779212)
  ("ups.4.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.4.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv1.weight" (32 64 3 3) float32 (-0.0008524755830876529 -0.02278469130396843 -0.032164566218853 0.019181281328201294) 2.0076784336857827 (0.006804550997912884 -0.0006391754141077399 -0.012879153713583946 0.03220149129629135) -0.5327516304851889)
  ("ups.4.res.conv1.bias" (32) float32 (0.01754934713244438 0.009042988531291485 0.033070147037506104 0.03237325698137283) 0.19590136082842946 (-0.006210888735949993 -0.03910806402564049 0.013119742274284363 0.031279996037483215) 0.012027745507098828)
  ("ups.4.res.emb.weight" (32 128) float32 (0.0239041019231081 0.04934084042906761 -0.030049152672290802 0.044363949447870255) -0.4962469223900712 (0.00937702041119337 -0.020666833966970444 0.0029255179688334465 -0.05737262964248657) -0.036562197563416776)
  ("ups.4.res.emb.bias" (32) float32 (-0.04753866419196129 0.0323125459253788 0.02936871349811554 -0.032897260040044785) 0.08161953673698008 (0.07683568447828293 0.03664803132414818 -0.025862917304039 -0.028770670294761658) -0.09877876315780432)
  ("ups.4.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.4.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv2.weight" (32 32 3 3) float32 (0.04539710283279419 -0.02373187243938446 -0.046565841883420944 0.014060300774872303) 0.6321356590973437 (0.03726625069975853 -0.05757015943527222 -0.0036251768469810486 -0.01936080865561962) -3.755130469243051)
  ("ups.4.res.conv2.bias" (32) float32 (0.042517468333244324 0.00944959744811058 0.0005460264510475099 -0.04889973625540733) -0.03386933048022911 (-0.02891707979142666 -0.013609505258500576 0.0242229662835598 0.047520171850919724) 0.2669023768785731)
  ("ups.4.res.skip.weight" (32 64 1 1) float32 (-0.06042785942554474 -0.04295726120471954 0.006788790225982666 0.019718915224075317) 4.3710970133543015 (-0.06472530961036682 -0.06007686257362366 0.12313801050186157 0.08649878203868866) 2.116001334462834)
  ("ups.4.res.skip.bias" (32) float32 (-0.030507802963256836 0.1085648238658905 0.09596133232116699 -0.015651419758796692) 0.24726001918315887 (0.07159188389778137 0.016245707869529724 -0.022825926542282104 -0.021382495760917664) 0.23236159141622909)
  ("out-norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("out-norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out-conv.weight" (3 32 3 3) float32 (-0.043760474771261215 -0.041839536279439926 0.03161421790719032 0.022925224155187607) -0.3882697964745603 (0.0059454734437167645 -0.0457296185195446 -0.0008557636756449938 0.02254163846373558) 0.7445510287304977)
  ("out-conv.bias" (3) float32 (-0.007632618770003319 0.032174307852983475 -0.05436938628554344) -0.029827697202563286 (-0.007632618770003319 0.032174307852983475 -0.05436938628554344) 0.032376882060413545))
 (frozen)
 (evaluating))
(torch/vision/diffusion (UNet #:base 32 #:mults (quote (1 2)) #:blocks 1 #:attention (quote ()))
 (next-draw 0.23008029162883759 -1.7219419479370117)
 (hparams)
 (descendants
  "time"
  "time.fc1"
  "time.fc2"
  "in-conv"
  "downs"
  "downs.0"
  "downs.0.res"
  "downs.0.res.norm1"
  "downs.0.res.conv1"
  "downs.0.res.emb"
  "downs.0.res.norm2"
  "downs.0.res.drop"
  "downs.0.res.conv2"
  "downs.1"
  "downs.1.conv"
  "downs.2"
  "downs.2.res"
  "downs.2.res.norm1"
  "downs.2.res.conv1"
  "downs.2.res.emb"
  "downs.2.res.norm2"
  "downs.2.res.drop"
  "downs.2.res.conv2"
  "downs.2.res.skip"
  "mid1"
  "mid1.norm1"
  "mid1.conv1"
  "mid1.emb"
  "mid1.norm2"
  "mid1.drop"
  "mid1.conv2"
  "mid-attn"
  "mid-attn.norm"
  "mid-attn.q"
  "mid-attn.k"
  "mid-attn.v"
  "mid-attn.proj"
  "mid2"
  "mid2.norm1"
  "mid2.conv1"
  "mid2.emb"
  "mid2.norm2"
  "mid2.drop"
  "mid2.conv2"
  "ups"
  "ups.0"
  "ups.0.res"
  "ups.0.res.norm1"
  "ups.0.res.conv1"
  "ups.0.res.emb"
  "ups.0.res.norm2"
  "ups.0.res.drop"
  "ups.0.res.conv2"
  "ups.0.res.skip"
  "ups.1"
  "ups.1.res"
  "ups.1.res.norm1"
  "ups.1.res.conv1"
  "ups.1.res.emb"
  "ups.1.res.norm2"
  "ups.1.res.drop"
  "ups.1.res.conv2"
  "ups.1.res.skip"
  "ups.2"
  "ups.2.conv"
  "ups.3"
  "ups.3.res"
  "ups.3.res.norm1"
  "ups.3.res.conv1"
  "ups.3.res.emb"
  "ups.3.res.norm2"
  "ups.3.res.drop"
  "ups.3.res.conv2"
  "ups.3.res.skip"
  "ups.4"
  "ups.4.res"
  "ups.4.res.norm1"
  "ups.4.res.conv1"
  "ups.4.res.emb"
  "ups.4.res.norm2"
  "ups.4.res.drop"
  "ups.4.res.conv2"
  "ups.4.res.skip"
  "out-norm"
  "out-conv")
 (parameters
  "time.fc1.weight"
  "time.fc1.bias"
  "time.fc2.weight"
  "time.fc2.bias"
  "in-conv.weight"
  "in-conv.bias"
  "downs.0.res.norm1.weight"
  "downs.0.res.norm1.bias"
  "downs.0.res.conv1.weight"
  "downs.0.res.conv1.bias"
  "downs.0.res.emb.weight"
  "downs.0.res.emb.bias"
  "downs.0.res.norm2.weight"
  "downs.0.res.norm2.bias"
  "downs.0.res.conv2.weight"
  "downs.0.res.conv2.bias"
  "downs.1.conv.weight"
  "downs.1.conv.bias"
  "downs.2.res.norm1.weight"
  "downs.2.res.norm1.bias"
  "downs.2.res.conv1.weight"
  "downs.2.res.conv1.bias"
  "downs.2.res.emb.weight"
  "downs.2.res.emb.bias"
  "downs.2.res.norm2.weight"
  "downs.2.res.norm2.bias"
  "downs.2.res.conv2.weight"
  "downs.2.res.conv2.bias"
  "downs.2.res.skip.weight"
  "downs.2.res.skip.bias"
  "mid1.norm1.weight"
  "mid1.norm1.bias"
  "mid1.conv1.weight"
  "mid1.conv1.bias"
  "mid1.emb.weight"
  "mid1.emb.bias"
  "mid1.norm2.weight"
  "mid1.norm2.bias"
  "mid1.conv2.weight"
  "mid1.conv2.bias"
  "mid-attn.norm.weight"
  "mid-attn.norm.bias"
  "mid-attn.q.weight"
  "mid-attn.q.bias"
  "mid-attn.k.weight"
  "mid-attn.k.bias"
  "mid-attn.v.weight"
  "mid-attn.v.bias"
  "mid-attn.proj.weight"
  "mid-attn.proj.bias"
  "mid2.norm1.weight"
  "mid2.norm1.bias"
  "mid2.conv1.weight"
  "mid2.conv1.bias"
  "mid2.emb.weight"
  "mid2.emb.bias"
  "mid2.norm2.weight"
  "mid2.norm2.bias"
  "mid2.conv2.weight"
  "mid2.conv2.bias"
  "ups.0.res.norm1.weight"
  "ups.0.res.norm1.bias"
  "ups.0.res.conv1.weight"
  "ups.0.res.conv1.bias"
  "ups.0.res.emb.weight"
  "ups.0.res.emb.bias"
  "ups.0.res.norm2.weight"
  "ups.0.res.norm2.bias"
  "ups.0.res.conv2.weight"
  "ups.0.res.conv2.bias"
  "ups.0.res.skip.weight"
  "ups.0.res.skip.bias"
  "ups.1.res.norm1.weight"
  "ups.1.res.norm1.bias"
  "ups.1.res.conv1.weight"
  "ups.1.res.conv1.bias"
  "ups.1.res.emb.weight"
  "ups.1.res.emb.bias"
  "ups.1.res.norm2.weight"
  "ups.1.res.norm2.bias"
  "ups.1.res.conv2.weight"
  "ups.1.res.conv2.bias"
  "ups.1.res.skip.weight"
  "ups.1.res.skip.bias"
  "ups.2.conv.weight"
  "ups.2.conv.bias"
  "ups.3.res.norm1.weight"
  "ups.3.res.norm1.bias"
  "ups.3.res.conv1.weight"
  "ups.3.res.conv1.bias"
  "ups.3.res.emb.weight"
  "ups.3.res.emb.bias"
  "ups.3.res.norm2.weight"
  "ups.3.res.norm2.bias"
  "ups.3.res.conv2.weight"
  "ups.3.res.conv2.bias"
  "ups.3.res.skip.weight"
  "ups.3.res.skip.bias"
  "ups.4.res.norm1.weight"
  "ups.4.res.norm1.bias"
  "ups.4.res.conv1.weight"
  "ups.4.res.conv1.bias"
  "ups.4.res.emb.weight"
  "ups.4.res.emb.bias"
  "ups.4.res.norm2.weight"
  "ups.4.res.norm2.bias"
  "ups.4.res.conv2.weight"
  "ups.4.res.conv2.bias"
  "ups.4.res.skip.weight"
  "ups.4.res.skip.bias"
  "out-norm.weight"
  "out-norm.bias"
  "out-conv.weight"
  "out-conv.bias")
 (state
  ("time.fc1.weight" (128 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -6.865719798654027 (0.11191440373659134 0.07685237377882004 0.0421779528260231 -0.15429459512233734) 8.666314309004512)
  ("time.fc1.bias" (128) float32 (0.12859584391117096 -0.01870925910770893 -0.0741821825504303 0.09229685366153717) -0.4533325292286463 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.09698302308762763)
  ("time.fc2.weight" (128 128) float32 (0.03898748755455017 0.07031659036874771 0.08434776961803436 0.07609569281339645) 9.88813043792743 (0.054044924676418304 -0.05908402055501938 -0.03199472650885582 -0.05443010479211807) 3.12368719956673)
  ("time.fc2.bias" (128) float32 (0.06968477368354797 -0.07394431531429291 -0.001893689506687224 0.06866707652807236) 0.6116934397723526 (0.08616866916418076 0.008451759815216064 0.005755109712481499 -0.05023972690105438) -0.4346618794013456)
  ("in-conv.weight" (32 3 3 3) float32 (-0.13131456077098846 0.12749680876731873 0.09854749590158463 0.003784302156418562) -0.47585233061909094 (0.1314907819032669 0.06218571215867996 -0.15177375078201294 0.03466052934527397) -1.9203173863420004)
  ("in-conv.bias" (32) float32 (-0.09007646888494492 -0.10876806080341339 0.177957221865654 -0.10726509243249893) -1.2012112252414227 (0.08225851505994797 -0.049284644424915314 -0.08022935688495636 -0.16379506886005402) 0.15750580506040304)
  ("downs.0.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv1.weight" (32 32 3 3) float32 (0.0161554217338562 0.04065277799963951 0.00019322925072629005 0.002694307593628764) 5.260797336307405 (0.008953789249062538 0.05507465824484825 0.04025274142622948 0.031339243054389954) -3.9506580390483608)
  ("downs.0.res.conv1.bias" (32) float32 (0.032362744212150574 -0.04560868442058563 0.044521354138851166 0.013190924189984798) 0.1249861977994442 (0.022802406921982765 -0.019593022763729095 0.021159157156944275 0.0048757861368358135) -0.15420133689227894)
  ("downs.0.res.emb.weight" (32 128) float32 (-0.018933281302452087 0.00813071709126234 0.03899532929062843 0.060882627964019775) -2.5425101954388083 (0.05248260498046875 -0.05965200439095497 -0.0680500790476799 -0.053218014538288116) -4.155683597851546)
  ("downs.0.res.emb.bias" (32) float32 (-0.05386083573102951 0.0783323273062706 -0.02301199920475483 -0.03084852173924446) -0.011336352676153183 (0.034265220165252686 -0.04296262189745903 0.02232830412685871 0.03254830464720726) -0.10304824310220614)
  ("downs.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.0.res.conv2.weight" (32 32 3 3) float32 (-0.05758078023791313 0.00976723711937666 0.056914087384939194 -0.05694933608174324) 0.042535445443718345 (0.05369296297430992 0.0015185860684141517 -0.050151608884334564 0.03994442895054817) -3.5792844663045273)
  ("downs.0.res.conv2.bias" (32) float32 (-0.04117709770798683 -0.033182572573423386 -0.0016976399347186089 -0.032904867082834244) 0.2973064836114645 (-0.04006895422935486 -0.02559058926999569 0.04926673695445061 0.054413169622421265) 0.24152730363172653)
  ("downs.1.conv.weight" (32 32 3 3) float32 (0.005153133533895016 0.02234588749706745 0.0019194588530808687 0.011122616939246655) -3.071825245056516 (-0.009668339975178242 0.012258593924343586 -0.015466867946088314 0.017471794039011) 2.18071114997578)
  ("downs.1.conv.bias" (32) float32 (0.025499854236841202 -0.03311285376548767 -0.027651851996779442 -0.025615857914090157) 0.020399834495037794 (-0.054848916828632355 0.031103558838367462 -0.03195207566022873 -0.02816512994468212) -0.052526070923733875)
  ("downs.2.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("downs.2.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv1.weight" (64 32 3 3) float32 (-0.009929952211678028 -0.0313415564596653 0.031351957470178604 0.032609064131975174) -4.294901290787493 (0.013694382272660732 0.04025166109204292 0.02553141675889492 9.917855641106144e-5) 6.81979548985855)
  ("downs.2.res.conv1.bias" (64) float32 (0.050274208188056946 0.05452858284115791 0.004331775940954685 0.0034465796779841185) 0.010453239141497761 (0.0005959072732366621 0.01910722441971302 -0.04472193866968155 -0.02258393168449402) 0.29919517059728973)
  ("downs.2.res.emb.weight" (64 128) float32 (-0.002360760932788253 0.037745293229818344 -0.014998398721218109 0.061469629406929016) -0.3576689323217579 (-0.0426752008497715 0.019880594685673714 -0.04478289186954498 -0.06103895977139473) 6.217982780859664)
  ("downs.2.res.emb.bias" (64) float32 (-0.009232762269675732 -0.021283073350787163 -0.0013553056633099914 0.03823315352201462) 0.30310284841107205 (0.025231441482901573 0.005844809114933014 -0.029638390988111496 0.020902538672089577) -0.24068609557611192)
  ("downs.2.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("downs.2.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("downs.2.res.conv2.weight" (64 64 3 3) float32 (-0.009879976511001587 0.02374255284667015 0.03248041868209839 0.04114980250597) 3.4674457798238336 (0.01813446544110775 0.008553355932235718 -0.0187755785882473 0.02984568476676941) 1.561758456964679)
  ("downs.2.res.conv2.bias" (64) float32 (0.016018804162740707 0.00799104105681181 -0.002545783994719386 0.00950341485440731) -0.23591935844160616 (0.016704460605978966 -0.020278360694646835 -0.030956219881772995 0.008660739287734032) -0.1409529850986007)
  ("downs.2.res.skip.weight" (64 32 1 1) float32 (-0.16168497502803802 0.10434608906507492 0.17492429912090302 -0.08436549454927444) 7.435049426734622 (-0.038321495056152344 -0.021540537476539612 -0.038288746029138565 -0.12746459245681763) -0.7871605692713262)
  ("downs.2.res.skip.bias" (64) float32 (0.06808768212795258 0.1470789909362793 -0.07182436436414719 0.1029980480670929) -0.9197511491365731 (0.17662087082862854 -0.12668371200561523 -0.1613803505897522 -0.16676217317581177) 0.14689347833693578)
  ("mid1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv1.weight" (64 64 3 3) float32 (0.030911609530448914 0.0008368939161300659 0.024469321593642235 0.03361944109201431) 2.0043361699370053 (-0.010452181100845337 -0.016866441816091537 -0.008047511801123619 0.006462042685598135) -1.189175840579549)
  ("mid1.conv1.bias" (64) float32 (0.03998096287250519 -0.021205222234129906 0.015366996638476849 -0.021498441696166992) -0.07019243523245677 (-0.018723037093877792 -0.0010911723366007209 -0.0009997388115152717 -0.012681539170444012) 0.10248543633884966)
  ("mid1.emb.weight" (64 128) float32 (-0.07195337116718292 0.0039600650779902935 0.04884122312068939 0.018076708540320396) 4.912010747479144 (-0.017681898549199104 -0.02027248591184616 0.05110317841172218 -0.022090796381235123) 1.2679923425838242)
  ("mid1.emb.bias" (64) float32 (0.0418616384267807 0.019491441547870636 -0.0203098077327013 -0.016607027500867844) 0.596060785028385 (0.050713565200567245 0.02504991553723812 -0.0483359657227993 -0.02752043679356575) -0.3747767730160273)
  ("mid1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid1.conv2.weight" (64 64 3 3) float32 (-0.0292353592813015 0.035243548452854156 -0.03717717155814171 0.0035010825376957655) 2.7631154050638997 (-0.018116455525159836 -0.03703845664858818 0.0351845920085907 0.028998907655477524) -1.1590995784704854)
  ("mid1.conv2.bias" (64) float32 (-0.01586781069636345 0.026390697807073593 0.028507661074399948 -0.021560296416282654) -0.07726708729751408 (0.035073172301054 -0.0200631283223629 0.0303075909614563 0.004129265900701284) -0.07860007468534946)
  ("mid-attn.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid-attn.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid-attn.q.weight" (64 64) float32 (-0.05476978421211243 0.07761617004871368 -0.08547493815422058 -0.004934385418891907) 3.792866036295891 (0.05780918896198273 -0.11177787184715271 0.04577529430389404 0.028074920177459717) 0.5933521934731871)
  ("mid-attn.q.bias" (64) float32 (0.10264454782009125 0.12222683429718018 0.11469697952270508 0.06868335604667664) 0.6644155383110046 (-0.031687527894973755 0.010565400123596191 0.09579432010650635 -0.08909180760383606) 0.23060821089177586)
  ("mid-attn.k.weight" (64 64) float32 (0.04654954373836517 -0.12234771251678467 0.055553555488586426 0.09003013372421265) -0.3236006498336792 (0.03314545750617981 -0.03906872868537903 -0.10216310620307922 -0.0059251487255096436) 0.8446906682539155)
  ("mid-attn.k.bias" (64) float32 (0.033383771777153015 -0.11517660319805145 -0.08003871142864227 0.09870712459087372) -0.05909733474254608 (0.05555999279022217 0.06971068680286407 0.012568339705467224 -0.06743301451206207) 0.42913876184287447)
  ("mid-attn.v.weight" (64 64) float32 (-0.09835389256477356 0.10597977042198181 0.0037180930376052856 -0.04314573109149933) -2.3941638469696045 (-0.07413728535175323 -0.056224629282951355 0.04365110397338867 -0.11483316123485565) 0.7796019473198866)
  ("mid-attn.v.bias" (64) float32 (-0.0312623530626297 0.02885642647743225 0.11752456426620483 0.10116736590862274) 0.03495326638221741 (-0.029017940163612366 0.04216131567955017 -0.06888027489185333 -0.07782618701457977) -1.0345435833980239)
  ("mid-attn.proj.weight" (64 64) float32 (0.08122572302818298 -0.03100031614303589 0.04146665334701538 0.1165495365858078) 4.226668447256088 (-0.10235399007797241 -0.04582621157169342 -0.033860668540000916 -0.08934062719345093) 0.1821984034859998)
  ("mid-attn.proj.bias" (64) float32 (-0.10321618616580963 0.08102768659591675 -0.06751498579978943 -0.08513808250427246) -0.5285270661115646 (0.01749354600906372 -0.11479152739048004 -0.12087878584861755 -0.08756177127361298) -0.5586564081888707)
  ("mid2.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv1.weight" (64 64 3 3) float32 (-0.03074454888701439 0.02229081094264984 0.032377876341342926 0.001967231510207057) -7.424664505631426 (-0.01804846152663231 -0.017816409468650818 -0.032980483025312424 0.03247237950563431) -2.978048492270244)
  ("mid2.conv1.bias" (64) float32 (-0.0034872195683419704 0.02447960339486599 0.034435100853443146 -0.0016165276756510139) -0.12477652097004466 (-0.04149055480957031 -0.026079770177602768 0.034573715180158615 -0.011234447360038757) -0.09981824321541084)
  ("mid2.emb.weight" (64 128) float32 (0.08525796979665756 0.02438119240105152 0.04326141998171806 0.003977809101343155) -6.9343287575065915 (0.05012892186641693 -0.07328629493713379 0.009031258523464203 -0.06935303658246994) -3.874498214323667)
  ("mid2.emb.bias" (64) float32 (-0.019169071689248085 -0.08337648212909698 -0.06117650866508484 0.05360908433794975) -0.1844140961766243 (-0.053837161511182785 -0.07982850074768066 -0.06413719803094864 0.023473814129829407) -0.00971035061261516)
  ("mid2.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("mid2.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("mid2.conv2.weight" (64 64 3 3) float32 (0.039176832884550095 0.040709238499403 -0.035977255553007126 -0.03481123596429825) -0.13987910536188508 (0.04102285951375961 0.008745953440666199 -0.026521649211645126 -0.005138700362294912) -1.7608269584135008)
  ("mid2.conv2.bias" (64) float32 (0.04062240570783615 0.03561849892139435 0.01858934760093689 0.019166018813848495) -0.11269636556971818 (-0.0015982439508661628 0.03761971741914749 0.01755756139755249 -0.02670433185994625) -0.057931465137642926)
  ("ups.0.res.norm1.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("ups.0.res.norm1.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv1.weight" (64 128 3 3) float32 (-0.005630070809274912 -0.017701417207717896 -0.023555051535367966 0.02674606442451477) 4.703058162211562 (0.005850955378264189 -0.004501585382968187 -0.005626439116895199 0.02009991928935051) -3.6195464067042744)
  ("ups.0.res.conv1.bias" (64) float32 (0.014629789628088474 0.010137749835848808 -0.02177698165178299 -0.027901042252779007) 0.07853843650082126 (-0.026136647909879684 0.007083178497850895 0.0020828726701438427 0.023117205128073692) -0.03997694439439362)
  ("ups.0.res.emb.weight" (64 128) float32 (-0.05217982083559036 0.06711103767156601 -0.056321993470191956 -0.009369160048663616) 7.146953478347314 (0.051525015383958817 0.026992758736014366 -0.004534305538982153 -0.05090999975800514) 0.6613846210746754)
  ("ups.0.res.emb.bias" (64) float32 (-0.06934809684753418 0.03714028745889664 -0.03240269795060158 -0.04138294607400894) -0.2585221352055669 (0.04730384051799774 0.06820888817310333 -0.04553601145744324 -0.03704028204083443) -0.41352829295845606)
  ("ups.0.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.0.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.0.res.conv2.weight" (64 64 3 3) float32 (-0.005888909101486206 0.04081638157367706 -0.03212897107005119 -0.004684175364673138) 4.31564128590162 (-0.00033346813870593905 0.03603220731019974 0.038230713456869125 0.019233813509345055) -1.1759135601535857)
  ("ups.0.res.conv2.bias" (64) float32 (0.03193367272615433 -0.01910722255706787 0.022230904549360275 0.0247734934091568) 0.4121247073635459 (0.012661829590797424 -0.013581952080130577 0.031323712319135666 0.029778167605400085) -0.0740960596966238)
  ("ups.0.res.skip.weight" (64 128 1 1) float32 (0.07733140140771866 0.05385848879814148 -0.06858513504266739 0.07597658783197403) -7.00117210921826 (0.04987131059169769 -0.06386587768793106 -0.0643245056271553 0.058310795575380325) -2.154426433127089)
  ("ups.0.res.skip.bias" (64) float32 (-0.0573359914124012 -0.06852489709854126 0.039793748408555984 0.06278911232948303) -0.8026060611009598 (-0.05366814136505127 -0.07810419052839279 0.05167252942919731 0.07567296922206879) -0.00044740319069824785)
  ("ups.1.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.1.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv1.weight" (64 96 3 3) float32 (0.0252841729670763 0.023358922451734543 -0.0054374816827476025 0.0007724749157205224) 5.183937775539192 (0.02805841714143753 -0.03255334496498108 -0.025502363219857216 0.021397404372692108) 2.378112132060302)
  ("ups.1.res.conv1.bias" (64) float32 (0.01877552643418312 -0.0084229139611125 -0.010113390162587166 0.010087876580655575) 0.009378676331834868 (-0.020279141142964363 -0.02886524423956871 0.02147555910050869 0.019206229597330093) 0.12372337478401971)
  ("ups.1.res.emb.weight" (64 128) float32 (-0.042600683867931366 -0.04928915947675705 0.051238976418972015 -0.0607084259390831) 4.0817649828418325 (-0.04363994300365448 0.016475697979331017 -0.06830092519521713 -0.029045574367046356) -1.8102425619956355)
  ("ups.1.res.emb.bias" (64) float32 (0.036135170608758926 -0.0833098292350769 -0.06678647547960281 -0.08332309871912003) -0.41938454017508775 (-0.021411841735243797 -0.05461258813738823 -0.03575783967971802 0.030945153906941414) 0.041243349471840766)
  ("ups.1.res.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.1.res.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.1.res.conv2.weight" (64 64 3 3) float32 (0.03273535519838333 0.02091600000858307 0.011226072907447815 -0.033014994114637375) -3.7619544666297315 (-0.013226564042270184 -0.03584323078393936 0.029722681269049644 -0.010322630405426025) -0.90330462340621)
  ("ups.1.res.conv2.bias" (64) float32 (0.018717413768172264 0.01646094024181366 -0.025087684392929077 0.029346734285354614) -0.22833866852306528 (-0.03158622607588768 0.035731323063373566 -0.017164405435323715 0.031534381210803986) 0.11651438256525638)
  ("ups.1.res.skip.weight" (64 96 1 1) float32 (0.0020898215007036924 -0.04017404094338417 0.038162048906087875 -0.05539726838469505) 1.2834250371752205 (0.07106425613164902 0.0048181903548538685 0.060775239020586014 -0.06467247754335403) 2.1421593192834623)
  ("ups.1.res.skip.bias" (64) float32 (0.04547823220491409 -0.010663460940122604 -0.06723933666944504 -0.015120383352041245) 0.5000640484504402 (-0.010680762119591236 -0.03847227618098259 0.04738624393939972 0.06450033187866211) 0.31612162424620033)
  ("ups.2.conv.weight" (64 64 3 3) float32 (0.030884426087141037 -0.004345427267253399 -0.0058769239112734795 -0.006911382079124451) 0.8100278215061962 (0.012273724190890789 0.006962756626307964 0.03616206347942352 0.024356380105018616) -1.0675970538478252)
  ("ups.2.conv.bias" (64) float32 (-0.014989158138632774 -0.005654618144035339 0.03034250997006893 0.030716951936483383) -0.00925566186197102 (0.010058179497718811 -0.015375177375972271 0.03464467450976372 0.01412452757358551) -0.01702346361705474)
  ("ups.3.res.norm1.weight" (96) float32 (1.0 1.0 1.0 1.0) 96.0 (1.0 1.0 1.0 1.0) 1.490437870267743)
  ("ups.3.res.norm1.bias" (96) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv1.weight" (32 96 3 3) float32 (-0.03269660100340843 0.008049438707530499 -0.025521954521536827 0.00842589046806097) -1.0840652937041 (0.027403900399804115 -0.005545631982386112 0.022764232009649277 -0.03037106618285179) -1.392665842827854)
  ("ups.3.res.conv1.bias" (32) float32 (0.0014462369726970792 -0.026781046763062477 -0.01255712565034628 0.014691238291561604) 0.015640834462828934 (-0.023310523480176926 -0.03214532881975174 -0.018473563715815544 0.032457705587148666) -0.04686229042344474)
  ("ups.3.res.emb.weight" (32 128) float32 (0.06176500394940376 0.007999113760888577 0.05696076899766922 0.046160828322172165) -1.2274222250016464 (-0.05889866128563881 0.03823349252343178 -0.018761111423373222 0.053860340267419815) 5.099810381842145)
  ("ups.3.res.emb.bias" (32) float32 (-0.03316045552492142 0.05774618685245514 0.02845597080886364 -0.07561857998371124) -0.15350262494757771 (-0.024276120588183403 0.002623261883854866 0.0465681366622448 -0.06944265216588974) -0.10020380365812125)
  ("ups.3.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.3.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.3.res.conv2.weight" (32 32 3 3) float32 (0.0353856235742569 -0.03453604131937027 -0.05087507516145706 0.020358353853225708) -0.685647019462067 (-0.049922458827495575 0.04668763652443886 0.0568125955760479 0.049433350563049316) -1.91811273209577)
  ("ups.3.res.conv2.bias" (32) float32 (0.0555148608982563 0.005572452675551176 0.020335039123892784 0.05205913260579109) 0.4263186709722504 (-0.028842780739068985 0.012599624693393707 0.03115152195096016 -0.01914716511964798) 0.02518795783671597)
  ("ups.3.res.skip.weight" (32 96 1 1) float32 (-0.03491990268230438 -0.036036886274814606 0.0682254508137703 -0.08604485541582108) 2.4078622053675645 (0.06809405237436295 0.08006378263235092 0.07574935257434845 0.048392437398433685) -0.49294720014870963)
  ("ups.3.res.skip.bias" (32) float32 (0.08390029519796371 0.04318831488490105 0.0635380670428276 0.007452388294041157) 0.07817252291715704 (-0.04998704791069031 0.08095045387744904 -0.10042793303728104 0.04418667033314705) 0.26194559512997073)
  ("ups.4.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("ups.4.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv1.weight" (32 64 3 3) float32 (0.009390577673912048 -0.02488171122968197 0.005715156905353069 -0.027945494279265404) 5.146029493231708 (0.007491867057979107 -0.008585726842284203 -0.01920486055314541 0.03528975695371628) -0.3147720105606525)
  ("ups.4.res.conv1.bias" (32) float32 (-0.008846133947372437 -0.026014775037765503 -0.007174834609031677 -0.041180320084095) -0.02163132405257784 (0.018254205584526062 -0.021780386567115784 0.005966926924884319 0.031334616243839264) 0.07338638876193787)
  ("ups.4.res.emb.weight" (32 128) float32 (0.0826546773314476 0.028020605444908142 -0.06397328525781631 0.0738629624247551) -6.4748676004237495 (0.07140589505434036 0.07196652144193649 -0.005493483506143093 -0.04392342269420624) -1.6888923958792386)
  ("ups.4.res.emb.bias" (32) float32 (0.06009814888238907 0.018226521089673042 -0.05993666499853134 0.047798339277505875) -0.30790905200410634 (-0.06967831403017044 0.04976978898048401 -0.08692048490047455 0.028942661359906197) -0.05653709353794194)
  ("ups.4.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("ups.4.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ups.4.res.conv2.weight" (32 32 3 3) float32 (-0.02716742269694805 0.03448629379272461 0.049353938549757004 -0.0038390089757740498) 0.6109552145330781 (-0.01667361706495285 0.028256624937057495 0.020332258194684982 0.04248178377747536) 1.2703655433649563)
  ("ups.4.res.conv2.bias" (32) float32 (-0.022332455962896347 0.007935668341815472 0.008578632958233356 0.05295729637145996) 0.07112648850306869 (-0.04176238551735878 0.02233804762363434 -0.03797672688961029 -0.009055720642209053) 0.06122014997068821)
  ("ups.4.res.skip.weight" (32 64 1 1) float32 (-0.11772504448890686 0.0969962477684021 0.04530772566795349 -0.07833144068717957) -2.8061509877443314 (0.10985644161701202 -0.06460464000701904 -0.0019072145223617554 0.1227550208568573) 1.4658649803692825)
  ("ups.4.res.skip.bias" (32) float32 (0.08842812478542328 -0.031611740589141846 -0.013062611222267151 -0.03716966509819031) 0.2677075266838074 (-0.08620284497737885 0.022057071328163147 0.013141155242919922 -0.09992603957653046) 0.1022239429813881)
  ("out-norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("out-norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("out-conv.weight" (3 32 3 3) float32 (0.042277418076992035 -0.013755319640040398 -0.034768909215927124 0.006508681457489729) -0.4608418760508357 (-0.05177614092826843 -0.03558547794818878 -0.04158080369234085 -0.01741642691195011) 0.3371422946661399)
  ("out-conv.bias" (3) float32 (0.025376293808221817 -0.029539989307522774 -0.03052687831223011) -0.03469057381153107 (0.025376293808221817 -0.029539989307522774 -0.03052687831223011) 0.0221194333093412))
 (frozen)
 (evaluating))
(torch/train (hparam-scheduler (quote scale) (lambda (t) 1.0))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (hparam-scheduler (quote scale) (procedure->Layer (lambda (t) 1.0) #:children (list (cons "net" (Linear 1 1)))) #:interval (quote epoch))
 (next-draw -0.29050925374031067 -1.0703703165054321)
 (hparams)
 (descendants
  "curve"
  "curve.net")
 (parameters
  "curve.net.weight"
  "curve.net.bias")
 (state
  ("curve.net.weight" (1 1) float32 (-0.007486820220947266) -0.007486820220947266 (-0.007486820220947266) -0.007486820220947266)
  ("curve.net.bias" (1) float32 (0.5364435911178589) 0.5364435911178589 (0.5364435911178589) 0.5364435911178589))
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (param-group-scheduler (quote lr) (lambda (t) 0.1))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (param-group-scheduler (quote lr) (procedure->Layer (lambda (t) 0.1) #:children (list (cons "net" (Linear 1 1)))) #:groups (quote (0)) #:interval (quote epoch))
 (next-draw -0.29050925374031067 -1.0703703165054321)
 (hparams)
 (descendants
  "curve"
  "curve.net")
 (parameters
  "curve.net.weight"
  "curve.net.bias")
 (state
  ("curve.net.weight" (1 1) float32 (-0.007486820220947266) -0.007486820220947266 (-0.007486820220947266) -0.007486820220947266)
  ("curve.net.bias" (1) float32 (0.5364435911178589) 0.5364435911178589 (0.5364435911178589) 0.5364435911178589))
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (gradient-accumulation-scheduler (hash 0 2))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (callbacks)
 (metrics
  "loss"))
(torch/train (lambda-callback)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (callbacks)
 (metrics
  "loss"))
(torch/train (lambda-callback #:state-dict (lambda (r) (hash "batches" 0)))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (callbacks
  ("lambda-callback"
   "batches"))
 (metrics
  "loss"))
(torch/train (lambda-callback #:state-key "mine" #:state-dict (lambda (r) (hash "batches" 0)))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (callbacks
  ("mine"
   "batches"))
 (metrics
  "loss"))
(torch/train (model-checkpoint #:dirpath "checkpoints")
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("ModelCheckpoint{'monitor': None, 'mode': 'min', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}"
   "best_k_models"
   "best_k_models_order"
   "best_model_path"
   "best_model_score"
   "current_score"
   "defer_save_until_validation"
   "dirpath"
   "kth_best_model_path"
   "kth_value"
   "last_global_step_saved"
   "last_model_path"
   "monitor"))
 (metrics
  "loss"))
(torch/train (model-checkpoint #:dirpath "checkpoints" #:monitor (quote loss))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("ModelCheckpoint{'monitor': 'loss', 'mode': 'min', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}"
   "best_k_models"
   "best_k_models_order"
   "best_model_path"
   "best_model_score"
   "current_score"
   "defer_save_until_validation"
   "dirpath"
   "kth_best_model_path"
   "kth_value"
   "last_global_step_saved"
   "last_model_path"
   "monitor"))
 (metrics
  "loss"))
(torch/train (model-checkpoint #:dirpath "checkpoints" #:monitor (quote loss) #:mode (quote max) #:save-last #t #:every-n-train-steps 1)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("ModelCheckpoint{'monitor': 'loss', 'mode': 'max', 'every_n_train_steps': 1, 'every_n_epochs': 0, 'train_time_interval': None}"
   "best_k_models"
   "best_k_models_order"
   "best_model_path"
   "best_model_score"
   "current_score"
   "defer_save_until_validation"
   "dirpath"
   "kth_best_model_path"
   "kth_value"
   "last_global_step_saved"
   "last_model_path"
   "monitor"))
 (metrics
  "loss"))
(torch/train (on-exception-checkpoint #:dirpath "checkpoints")
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (ssl-online-evaluator 3 #:classes 2)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants
  "head")
 (parameters
  "head.weight"
  "head.bias")
 (state
  ("head.weight" (2 3) float32 (-0.004322517663240433 0.3097158372402191 -0.4751853346824646 -0.4248946011066437) -0.6622348614037037 (-0.4751853346824646 -0.4248946011066437 -0.2223689705133438 0.15482072532176971) 0.9706738484586815)
  ("head.bias" (2) float32 (-0.011439144611358643 0.45777493715286255) 0.4463357925415039 (-0.011439144611358643 0.45777493715286255) 0.23589770950097574))
 (frozen)
 (evaluating)
 (callbacks
  ("ssl-online-evaluator/online"
   "optimizer_state"
   "state_dict"))
 (metrics
  "loss"
  "online/train-acc"
  "online/train-loss"))
(torch/train (ssl-online-evaluator 3 #:classes 2 #:name (quote probed) #:val-features (lambda (features x y) (values features y)))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants
  "head")
 (parameters
  "head.weight"
  "head.bias")
 (state
  ("head.weight" (2 3) float32 (-0.004322517663240433 0.3097158372402191 -0.4751853346824646 -0.4248946011066437) -0.6622348614037037 (-0.4751853346824646 -0.4248946011066437 -0.2223689705133438 0.15482072532176971) 0.9706738484586815)
  ("head.bias" (2) float32 (-0.011439144611358643 0.45777493715286255) 0.4463357925415039 (-0.011439144611358643 0.45777493715286255) 0.23589770950097574))
 (frozen)
 (evaluating)
 (callbacks
  ("ssl-online-evaluator/probed"
   "optimizer_state"
   "state_dict"))
 (metrics
  "loss"
  "probed/train-acc"
  "probed/train-loss"
  "probed/val-acc"
  "probed/val-loss"))
(torch/train (ssl-online-evaluator 3 #:classes 2 #:features (procedure->Layer (lambda (features x y) (values features y)) #:children (list (cons "net" (Linear 1 1)))) #:val-features (procedure->Layer (lambda (features x y) (values features y)) #:children (list (cons "net" (Linear 1 1)))))
 (next-draw -2.1787893772125244 0.5684312582015991)
 (hparams)
 (descendants
  "head")
 (parameters
  "head.weight"
  "head.bias")
 (state
  ("head.weight" (2 3) float32 (-0.004322517663240433 0.3097158372402191 -0.4751853346824646 -0.4248946011066437) -0.6622348614037037 (-0.4751853346824646 -0.4248946011066437 -0.2223689705133438 0.15482072532176971) 0.9706738484586815)
  ("head.bias" (2) float32 (-0.011439144611358643 0.45777493715286255) 0.4463357925415039 (-0.011439144611358643 0.45777493715286255) 0.23589770950097574))
 (frozen)
 (evaluating)
 (callbacks
  ("ssl-online-evaluator/online"
   "optimizer_state"
   "state_dict"))
 (metrics
  "loss"
  "online/train-acc"
  "online/train-loss"
  "online/val-acc"
  "online/val-loss"))
(torch/train (probe-evaluator (tensor-dataset (ones 6 3) (tensor (quote (0 1 0 1 0 1)))) #:pool #f #:select-per-class 1 #:k 1 #:max-iter 1)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("probe-evaluator/probe"
   "pixels"
   "random-init"))
 (metrics
  "loss"
  "probe/knn-train-acc"
  "probe/knn-val-acc"
  "probe/knn-val-acc-over-pixels"
  "probe/knn-val-acc-over-random-init"
  "probe/pixels/knn-train-acc"
  "probe/pixels/knn-val-acc"
  "probe/pixels/train-acc"
  "probe/pixels/val-acc"
  "probe/random-init/knn-train-acc"
  "probe/random-init/knn-val-acc"
  "probe/random-init/train-acc"
  "probe/random-init/val-acc"
  "probe/train-acc"
  "probe/val-acc"
  "probe/val-acc-over-pixels"
  "probe/val-acc-over-random-init"
  "probe/weight-decay"))
(torch/train (probe-evaluator (tensor-dataset (ones 6 3) (tensor (quote (0 1 0 1 0 1)))) #:pool #f #:select-per-class 1 #:k 1 #:max-iter 1 #:floors (quote (pixels)) #:name (quote other) #:forward (procedure->Layer (lambda (trainer x) x) #:children (list (cons "net" (Linear 1 1)))))
 (next-draw -0.29050925374031067 -1.0703703165054321)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("probe-evaluator/other"
   "pixels"))
 (metrics
  "loss"
  "other/knn-train-acc"
  "other/knn-val-acc"
  "other/knn-val-acc-over-pixels"
  "other/pixels/knn-train-acc"
  "other/pixels/knn-val-acc"
  "other/pixels/train-acc"
  "other/pixels/val-acc"
  "other/train-acc"
  "other/val-acc"
  "other/val-acc-over-pixels"
  "other/weight-decay"))
(torch/train (early-stopping (quote loss))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("EarlyStopping{'monitor': 'loss', 'mode': 'min'}"
   "best_score"
   "patience"
   "stopped_epoch"
   "stopping_reason"
   "stopping_reason_message"
   "wait_count"))
 (metrics
  "loss"))
(torch/train (early-stopping (quote loss) #:mode (quote max) #:patience 1)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("EarlyStopping{'monitor': 'loss', 'mode': 'max'}"
   "best_score"
   "patience"
   "stopped_epoch"
   "stopping_reason"
   "stopping_reason_message"
   "wait_count"))
 (metrics
  "loss"))
(torch/train (timer)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("Timer"
   "time_elapsed"))
 (metrics
  "loss"))
(torch/train (timer #:duration "00:01:00:00" #:interval (quote epoch) #:verbose? #f)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("Timer"
   "time_elapsed"))
 (metrics
  "loss"))
(torch/train (spike-guard)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("SpikeGuard"
   "consecutive_skips"
   "last_record"
   "last_value"
   "seen"
   "spikes"
   "values"))
 (metrics
  "loss"))
(torch/train (spike-guard #:mode (quote max) #:window 2 #:warmup 0 #:atol 1.0 #:rtol #f)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("SpikeGuard"
   "consecutive_skips"
   "last_record"
   "last_value"
   "seen"
   "spikes"
   "values"))
 (metrics
  "loss"))
(torch/train (ema-weight-averaging)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("EMAWeightAveraging"
   "latest_update_step"))
 (metrics
  "loss"))
(torch/train (ema-weight-averaging #:decay (procedure->Layer (lambda (step) 0.5) #:children (list (cons "net" (Linear 1 1)))) #:use-buffers? #f #:update-every-n-steps 2 #:update-starting-at-step 3)
 (next-draw -0.29050925374031067 -1.0703703165054321)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("EMAWeightAveraging"
   "latest_update_step"))
 (metrics
  "loss"))
(torch/train (hparam-monitor)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "hparam/scale"
  "loss"
  "lr-SGD"))
(torch/train (hparam-monitor #:logging-interval (quote epoch) #:log-momentum? #t #:log-weight-decay? #t #:hparams (quote (scale)))
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "hparam/scale"
  "loss"
  "lr-SGD"
  "lr-SGD-momentum"
  "lr-SGD-weight_decay"))
(torch/train (update-monitor)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "grad-norm/net"
  "loss"
  "param-norm/net"
  "update-ratio/net"))
(torch/train (update-monitor #:block-of (lambda (name) "all") #:every-n-steps 1)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "grad-norm/all"
  "loss"
  "param-norm/all"
  "update-ratio/all"))
(torch/train (throughput-monitor)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"
  "train/batches"
  "train/gc_ms"
  "train/live_bytes"
  "train/samples"
  "train/time"))
(torch/train (throughput-monitor #:batch-size-fn (lambda (x y) 2) #:length-fn (lambda (x y) 3) #:window-size 2)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"
  "train/batches"
  "train/device/batches_per_sec"
  "train/device/items_per_sec"
  "train/device/samples_per_sec"
  "train/gc_ms"
  "train/lengths"
  "train/live_bytes"
  "train/samples"
  "train/time"))
(torch/train (model-summary)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (prediction-writer "predictions")
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks)
 (metrics
  "loss"))
(torch/train (backbone-finetuning #:backbone (lambda (tr) (Sequential)) #:unfreeze-backbone-at-epoch 0)
 (next-draw 1.5409960746765137 -0.293428897857666)
 (hparams)
 (descendants)
 (parameters)
 (state)
 (frozen)
 (evaluating)
 (callbacks
  ("BackboneFinetuning"
   "previous_backbone_lr"
   "unfrozen"))
 (metrics
  "loss"))
(torch/scribblings/examples/04-mlp (let-values (((_losses net _device) (run-example (quote cpu)))) net)
 (next-draw 0.6104733347892761 0.9971080422401428)
 (hparams)
 (descendants
  "fc1"
  "fc2")
 (parameters
  "fc1.weight"
  "fc1.bias"
  "fc2.weight"
  "fc2.bias")
 (state
  ("fc1.weight" (8 4) float32 (0.004410439636558294 0.27855709195137024 -0.4175901412963867 -0.360598087310791) -0.940839562099427 (-0.30236172676086426 -0.14254093170166016 -0.19677592813968658 0.4220772683620453) 0.7058349055471582)
  ("fc1.bias" (8) float32 (-0.3223680853843689 -0.22166350483894348 -0.34427955746650696 -0.47549861669540405) -0.7460910677909851 (-0.3064827024936676 0.4250427782535553 0.2690277695655823 0.2301308512687683) 0.9245851881951677)
  ("fc2.weight" (2 8) float32 (0.08259827643632889 -0.19493228197097778 0.06152372807264328 -0.3215419054031372) 0.5305306264199317 (0.1303080916404724 0.0015916652046144009 0.3466440737247467 -0.20441603660583496) 0.9780947256943892)
  ("fc2.bias" (2) float32 (0.1448097825050354 -0.24223682284355164) -0.09742704033851624 (0.1448097825050354 -0.24223682284355164) 0.013928668556492385))
 (frozen)
 (evaluating))
(torch/scribblings/examples/05-mnist (convnet)
 (next-draw 0.5793190002441406 0.921716570854187)
 (hparams)
 (descendants
  "0"
  "0.conv"
  "0.pool"
  "1"
  "1.conv"
  "1.pool"
  "2"
  "3"
  "4"
  "5")
 (parameters
  "0.conv.weight"
  "0.conv.bias"
  "1.conv.weight"
  "1.conv.bias"
  "3.weight"
  "3.bias"
  "5.weight"
  "5.bias")
 (state
  ("0.conv.weight" (16 1 3 3) float32 (-0.0024956068955361843 0.17881453037261963 -0.2743483781814575 -0.24531301856040955) -1.0519974026829004 (0.31574875116348267 0.21168529987335205 0.3164711892604828 -0.02410721778869629) 1.407483893529752)
  ("0.conv.bias" (16) float32 (-0.29944050312042236 -0.15802574157714844 0.2269684076309204 -0.0021608273964375257) -1.5316754307132214 (0.20792734622955322 -0.26083648204803467 -0.07047009468078613 -0.13515755534172058) -1.2304686875583335)
  ("1.conv.weight" (32 16 3 3) float32 (-0.0160512737929821 -0.016361892223358154 -0.07477916777133942 -0.07195316255092621) -3.4190548679725907 (-0.038591884076595306 -0.08174409717321396 0.05104094743728638 0.06504195183515549) -5.829280099055389)
  ("1.conv.bias" (32) float32 (-0.030330121517181396 0.02673112414777279 0.020186176523566246 -0.07169648259878159) 0.24710378027521074 (-0.07006533443927765 0.007904937490820885 0.05092834681272507 -0.04456654191017151) 0.040480524124114785)
  ("3.weight" (128 800) float32 (0.034712180495262146 0.008063034154474735 0.015036862343549728 -0.013652300462126732) 2.930044549280865 (0.034973446279764175 -0.005483339074999094 0.01276813168078661 -0.022623982280492783) -8.900580157092529)
  ("3.bias" (128) float32 (-0.018628418445587158 0.024927522987127304 -0.010744648054242134 -0.017208583652973175) -0.06990878749638796 (0.02148556150496006 0.032496701925992966 -0.0027249413542449474 0.013026436790823936) 0.08497581820838293)
  ("5.weight" (10 128) float32 (-0.00918909814208746 -0.06473333388566971 -0.013125644996762276 0.007671758998185396) 2.8640067506639753 (-0.06942661851644516 -0.010063054971396923 0.07722030580043793 0.062782883644104) -1.3776183954758454)
  ("5.bias" (10) float32 (-0.029217658564448357 -0.052921541035175323 -0.004181778524070978 0.08083119243383408) -0.11669807089492679 (-0.03069668635725975 -0.03019537217915058 0.061808276921510696 -0.057091984897851944) -0.1581897914710887))
 (frozen)
 (evaluating))
(torch/scribblings/examples/05-mnist (MnistClassifier)
 (next-draw 0.5793190002441406 0.921716570854187)
 (hparams)
 (descendants
  "net"
  "net.0"
  "net.0.conv"
  "net.0.pool"
  "net.1"
  "net.1.conv"
  "net.1.pool"
  "net.2"
  "net.3"
  "net.4"
  "net.5")
 (parameters
  "net.0.conv.weight"
  "net.0.conv.bias"
  "net.1.conv.weight"
  "net.1.conv.bias"
  "net.3.weight"
  "net.3.bias"
  "net.5.weight"
  "net.5.bias")
 (state
  ("net.0.conv.weight" (16 1 3 3) float32 (-0.0024956068955361843 0.17881453037261963 -0.2743483781814575 -0.24531301856040955) -1.0519974026829004 (0.31574875116348267 0.21168529987335205 0.3164711892604828 -0.02410721778869629) 1.407483893529752)
  ("net.0.conv.bias" (16) float32 (-0.29944050312042236 -0.15802574157714844 0.2269684076309204 -0.0021608273964375257) -1.5316754307132214 (0.20792734622955322 -0.26083648204803467 -0.07047009468078613 -0.13515755534172058) -1.2304686875583335)
  ("net.1.conv.weight" (32 16 3 3) float32 (-0.0160512737929821 -0.016361892223358154 -0.07477916777133942 -0.07195316255092621) -3.4190548679725907 (-0.038591884076595306 -0.08174409717321396 0.05104094743728638 0.06504195183515549) -5.829280099055389)
  ("net.1.conv.bias" (32) float32 (-0.030330121517181396 0.02673112414777279 0.020186176523566246 -0.07169648259878159) 0.24710378027521074 (-0.07006533443927765 0.007904937490820885 0.05092834681272507 -0.04456654191017151) 0.040480524124114785)
  ("net.3.weight" (128 800) float32 (0.034712180495262146 0.008063034154474735 0.015036862343549728 -0.013652300462126732) 2.930044549280865 (0.034973446279764175 -0.005483339074999094 0.01276813168078661 -0.022623982280492783) -8.900580157092529)
  ("net.3.bias" (128) float32 (-0.018628418445587158 0.024927522987127304 -0.010744648054242134 -0.017208583652973175) -0.06990878749638796 (0.02148556150496006 0.032496701925992966 -0.0027249413542449474 0.013026436790823936) 0.08497581820838293)
  ("net.5.weight" (10 128) float32 (-0.00918909814208746 -0.06473333388566971 -0.013125644996762276 0.007671758998185396) 2.8640067506639753 (-0.06942661851644516 -0.010063054971396923 0.07722030580043793 0.062782883644104) -1.3776183954758454)
  ("net.5.bias" (10) float32 (-0.029217658564448357 -0.052921541035175323 -0.004181778524070978 0.08083119243383408) -0.11669807089492679 (-0.03069668635725975 -0.03019537217915058 0.061808276921510696 -0.057091984897851944) -0.1581897914710887))
 (frozen)
 (evaluating)
 (init-formals)
 (init-dropped)
 (hyper-parameters)
 (callbacks)
 (metrics
  "train/loss"
  "val/acc"))
(torch/scribblings/examples/06-gpt (gpt 5 4)
 (next-draw -0.49593809247016907 0.38797280192375183)
 (hparams)
 (descendants
  "tok-emb"
  "pos-emb"
  "transformer"
  "transformer.layers"
  "transformer.layers.0"
  "transformer.layers.0.self-attn"
  "transformer.layers.0.self-attn.query"
  "transformer.layers.0.self-attn.key"
  "transformer.layers.0.self-attn.value"
  "transformer.layers.0.self-attn.out"
  "transformer.layers.0.linear1"
  "transformer.layers.0.dropout"
  "transformer.layers.0.linear2"
  "transformer.layers.0.norm1"
  "transformer.layers.0.norm2"
  "transformer.layers.0.dropout1"
  "transformer.layers.0.dropout2"
  "transformer.layers.1"
  "transformer.layers.1.self-attn"
  "transformer.layers.1.self-attn.query"
  "transformer.layers.1.self-attn.key"
  "transformer.layers.1.self-attn.value"
  "transformer.layers.1.self-attn.out"
  "transformer.layers.1.linear1"
  "transformer.layers.1.dropout"
  "transformer.layers.1.linear2"
  "transformer.layers.1.norm1"
  "transformer.layers.1.norm2"
  "transformer.layers.1.dropout1"
  "transformer.layers.1.dropout2"
  "transformer.norm"
  "head")
 (parameters
  "tok-emb.weight"
  "pos-emb.weight"
  "transformer.layers.0.self-attn.query.weight"
  "transformer.layers.0.self-attn.query.bias"
  "transformer.layers.0.self-attn.key.weight"
  "transformer.layers.0.self-attn.key.bias"
  "transformer.layers.0.self-attn.value.weight"
  "transformer.layers.0.self-attn.value.bias"
  "transformer.layers.0.self-attn.out.weight"
  "transformer.layers.0.self-attn.out.bias"
  "transformer.layers.0.linear1.weight"
  "transformer.layers.0.linear1.bias"
  "transformer.layers.0.linear2.weight"
  "transformer.layers.0.linear2.bias"
  "transformer.layers.0.norm1.weight"
  "transformer.layers.0.norm1.bias"
  "transformer.layers.0.norm2.weight"
  "transformer.layers.0.norm2.bias"
  "transformer.layers.1.self-attn.query.weight"
  "transformer.layers.1.self-attn.query.bias"
  "transformer.layers.1.self-attn.key.weight"
  "transformer.layers.1.self-attn.key.bias"
  "transformer.layers.1.self-attn.value.weight"
  "transformer.layers.1.self-attn.value.bias"
  "transformer.layers.1.self-attn.out.weight"
  "transformer.layers.1.self-attn.out.bias"
  "transformer.layers.1.linear1.weight"
  "transformer.layers.1.linear1.bias"
  "transformer.layers.1.linear2.weight"
  "transformer.layers.1.linear2.bias"
  "transformer.layers.1.norm1.weight"
  "transformer.layers.1.norm1.bias"
  "transformer.layers.1.norm2.weight"
  "transformer.layers.1.norm2.bias"
  "transformer.norm.weight"
  "transformer.norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("tok-emb.weight" (5 32) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 3.5614208414335735 (-0.704293966293335 0.3147209584712982 0.15739288926124573 0.3853627145290375) 2.572283181346526)
  ("pos-emb.weight" (4 32) float32 (0.9671456813812256 -0.9910827279090881 0.3016054332256317 -0.10731692612171173) 1.9790029805153608 (-1.1559407711029053 -0.3166695237159729 0.9402980804443359 -1.1469545364379883) -0.5621297430340049)
  ("transformer.layers.0.self-attn.query.weight" (32 32) float32 (-0.07833632081747055 -0.05565696582198143 0.18654200434684753 -0.17679959535598755) 2.3859319958719425 (-0.14965344965457916 0.015838531777262688 -0.08576413244009018 0.01239953562617302) -0.9823821972598498)
  ("transformer.layers.0.self-attn.query.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.key.weight" (32 32) float32 (0.19125305116176605 -0.025098204612731934 -0.18460078537464142 -0.09841892868280411) -3.04560094144108 (0.11886926740407944 0.17719337344169617 -0.11599728465080261 -0.047864411026239395) 6.294112434759743)
  ("transformer.layers.0.self-attn.key.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.value.weight" (32 32) float32 (-0.194923996925354 0.04969975724816322 0.1543019562959671 -0.04204360395669937) -6.4069124323141295 (-0.18128702044487 -0.16345831751823425 -0.14918766915798187 0.05950723588466644) 1.7242269036943925)
  ("transformer.layers.0.self-attn.value.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.out.weight" (32 32) float32 (-0.04042462259531021 -0.007861461490392685 -0.1076648160815239 0.05978604033589363) 0.0873443415039219 (-0.1581466943025589 0.00876894686371088 0.17145222425460815 -0.03357740491628647) 2.247678904241245)
  ("transformer.layers.0.self-attn.out.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.linear1.weight" (128 32) float32 (0.13551178574562073 0.14005181193351746 -0.04867634177207947 -0.10268179327249527) 5.209656826853461 (-0.07744965702295303 0.17320963740348816 -0.16030196845531464 -0.02313065342605114) 0.9032845651350069)
  ("transformer.layers.0.linear1.bias" (128) float32 (-0.10293357819318771 -0.12031574547290802 0.09497471898794174 0.12973779439926147) 3.1771322762942873 (0.05627274140715599 0.17079280316829681 -0.05923033505678177 0.09725161641836166) 1.0316925900788292)
  ("transformer.layers.0.linear2.weight" (32 128) float32 (0.021647168323397636 0.055915411561727524 0.07209735363721848 -0.008453140035271645) 3.4596773250777915 (-0.002264381619170308 0.06407482177019119 -0.006826714612543583 0.06747762858867645) -5.268960761184701)
  ("transformer.layers.0.linear2.bias" (32) float32 (-0.07078780233860016 0.08451221883296967 -0.02462802641093731 -0.059853728860616684) 0.05598131148144603 (0.04523400962352753 0.019700143486261368 0.018845025449991226 0.06520011276006699) -0.08685784184885087)
  ("transformer.layers.0.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("transformer.layers.0.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("transformer.layers.0.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.self-attn.query.weight" (32 32) float32 (-0.07833632081747055 -0.05565696582198143 0.18654200434684753 -0.17679959535598755) 2.3859319958719425 (-0.14965344965457916 0.015838531777262688 -0.08576413244009018 0.01239953562617302) -0.9823821972598498)
  ("transformer.layers.1.self-attn.query.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.self-attn.key.weight" (32 32) float32 (0.19125305116176605 -0.025098204612731934 -0.18460078537464142 -0.09841892868280411) -3.04560094144108 (0.11886926740407944 0.17719337344169617 -0.11599728465080261 -0.047864411026239395) 6.294112434759743)
  ("transformer.layers.1.self-attn.key.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.self-attn.value.weight" (32 32) float32 (-0.194923996925354 0.04969975724816322 0.1543019562959671 -0.04204360395669937) -6.4069124323141295 (-0.18128702044487 -0.16345831751823425 -0.14918766915798187 0.05950723588466644) 1.7242269036943925)
  ("transformer.layers.1.self-attn.value.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.self-attn.out.weight" (32 32) float32 (-0.04042462259531021 -0.007861461490392685 -0.1076648160815239 0.05978604033589363) 0.0873443415039219 (-0.1581466943025589 0.00876894686371088 0.17145222425460815 -0.03357740491628647) 2.247678904241245)
  ("transformer.layers.1.self-attn.out.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.linear1.weight" (128 32) float32 (0.13551178574562073 0.14005181193351746 -0.04867634177207947 -0.10268179327249527) 5.209656826853461 (-0.07744965702295303 0.17320963740348816 -0.16030196845531464 -0.02313065342605114) 0.9032845651350069)
  ("transformer.layers.1.linear1.bias" (128) float32 (-0.10293357819318771 -0.12031574547290802 0.09497471898794174 0.12973779439926147) 3.1771322762942873 (0.05627274140715599 0.17079280316829681 -0.05923033505678177 0.09725161641836166) 1.0316925900788292)
  ("transformer.layers.1.linear2.weight" (32 128) float32 (0.021647168323397636 0.055915411561727524 0.07209735363721848 -0.008453140035271645) 3.4596773250777915 (-0.002264381619170308 0.06407482177019119 -0.006826714612543583 0.06747762858867645) -5.268960761184701)
  ("transformer.layers.1.linear2.bias" (32) float32 (-0.07078780233860016 0.08451221883296967 -0.02462802641093731 -0.059853728860616684) 0.05598131148144603 (0.04523400962352753 0.019700143486261368 0.018845025449991226 0.06520011276006699) -0.08685784184885087)
  ("transformer.layers.1.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("transformer.layers.1.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.1.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("transformer.layers.1.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("transformer.norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (5 32) float32 (0.098002128303051 -0.12536457180976868 0.16306571662425995 0.06177062913775444) 0.17543399322312325 (-0.0024593949783593416 -0.12003626674413681 -0.05853627994656563 -0.1113472506403923) -1.1054820457176247)
  ("head.bias" (5) float32 (0.05800080671906471 0.15446674823760986 0.05699044093489647 0.04545193910598755) 0.17606136202812195 (0.15446674823760986 0.05699044093489647 0.04545193910598755 -0.13884857296943665) 0.1635035605799348))
 (frozen)
 (evaluating))
(torch/scribblings/examples/06-gpt (gpt 5 4 #:n-embd 8 #:n-head 2 #:n-layer 1)
 (next-draw -0.366146057844162 0.9803890585899353)
 (hparams)
 (descendants
  "tok-emb"
  "pos-emb"
  "transformer"
  "transformer.layers"
  "transformer.layers.0"
  "transformer.layers.0.self-attn"
  "transformer.layers.0.self-attn.query"
  "transformer.layers.0.self-attn.key"
  "transformer.layers.0.self-attn.value"
  "transformer.layers.0.self-attn.out"
  "transformer.layers.0.linear1"
  "transformer.layers.0.dropout"
  "transformer.layers.0.linear2"
  "transformer.layers.0.norm1"
  "transformer.layers.0.norm2"
  "transformer.layers.0.dropout1"
  "transformer.layers.0.dropout2"
  "transformer.norm"
  "head")
 (parameters
  "tok-emb.weight"
  "pos-emb.weight"
  "transformer.layers.0.self-attn.query.weight"
  "transformer.layers.0.self-attn.query.bias"
  "transformer.layers.0.self-attn.key.weight"
  "transformer.layers.0.self-attn.key.bias"
  "transformer.layers.0.self-attn.value.weight"
  "transformer.layers.0.self-attn.value.bias"
  "transformer.layers.0.self-attn.out.weight"
  "transformer.layers.0.self-attn.out.bias"
  "transformer.layers.0.linear1.weight"
  "transformer.layers.0.linear1.bias"
  "transformer.layers.0.linear2.weight"
  "transformer.layers.0.linear2.bias"
  "transformer.layers.0.norm1.weight"
  "transformer.layers.0.norm1.bias"
  "transformer.layers.0.norm2.weight"
  "transformer.layers.0.norm2.bias"
  "transformer.norm.weight"
  "transformer.norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("tok-emb.weight" (5 8) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) -3.2200857615098357 (-0.5180748105049133 -0.30670419335365295 -1.580993890762329 1.7066433429718018) 3.806098380467926)
  ("pos-emb.weight" (4 8) float32 (0.20552566647529602 -0.4503297507762909 -0.5730770826339722 -0.5553584098815918) 2.798098850995302 (-0.7504268288612366 0.18540798127651215 0.621138334274292 0.6381815671920776) 0.4564406207934013)
  ("transformer.layers.0.self-attn.query.weight" (8 8) float32 (-0.08340485394001007 -0.08501888066530228 -0.38856393098831177 -0.3738795816898346) -1.126542475540191 (-0.031092992052435875 0.4283529222011566 0.15642023086547852 0.01225990615785122) -0.07598652167610798)
  ("transformer.layers.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.key.weight" (8 8) float32 (-0.3752531111240387 0.2145049124956131 -0.3084266185760498 -0.1229168251156807) -1.2373337627504952 (0.07051122188568115 0.3592379689216614 -0.145163431763649 0.12754623591899872) -0.47783130687562403)
  ("transformer.layers.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.value.weight" (8 8) float32 (-0.09901969879865646 -0.01925656944513321 -0.26372388005256653 0.14644528925418854) 2.4902040329761803 (-0.27140212059020996 0.12423125654459 -0.15179799497127533 0.3383373022079468) 2.4705853902292136)
  ("transformer.layers.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.self-attn.out.weight" (8 8) float32 (0.1359611302614212 -0.2094109058380127 0.1296095997095108 0.17879481613636017) -1.8075329498387873 (-0.17573241889476776 -0.2709321081638336 -0.33087366819381714 -0.29840195178985596) -0.6610293514561651)
  ("transformer.layers.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.linear1.weight" (32 8) float32 (-0.06361860036849976 0.1376427561044693 0.06279880553483963 0.1504257172346115) 0.546208537009079 (-0.1519148200750351 -0.16141639649868011 0.18523117899894714 -0.16355109214782715) 1.5621231158921676)
  ("transformer.layers.0.linear1.bias" (32) float32 (-0.17413286864757538 -0.030925840139389038 -0.03398338332772255 -0.2754104733467102) 0.029150446876883507 (-0.14064361155033112 -0.3304693400859833 -0.26634481549263 0.1532309353351593) 0.9179158947227906)
  ("transformer.layers.0.linear2.weight" (8 32) float32 (-0.10467184334993362 0.025361528620123863 0.056425608694553375 0.012516476213932037) 1.395962677866919 (0.04646371677517891 0.12437009811401367 -0.07572895288467407 0.0814971923828125) -0.6546013731678293)
  ("transformer.layers.0.linear2.bias" (8) float32 (-0.15671037137508392 -0.011224527843296528 0.0589640736579895 0.053014349192380905) 0.5451928814873099 (0.1479281634092331 0.1737108677625656 0.16082383692264557 0.1186864897608757) -0.043317344467642446)
  ("transformer.layers.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("transformer.layers.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.layers.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("transformer.layers.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("transformer.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("transformer.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (5 8) float32 (0.24856996536254883 -0.04561890661716461 -0.27437400817871094 -0.1312486082315445) 0.00261707603931427 (0.07898441702127457 -0.23158976435661316 -0.1404297947883606 0.06260328739881516) 0.9889150966809853)
  ("head.bias" (5) float32 (-0.13901013135910034 -0.05594024807214737 -0.3351065218448639 -0.33335602283477783) -0.7264593914151192 (-0.05594024807214737 -0.3351065218448639 -0.33335602283477783 0.13695353269577026) 0.21071990089040915))
 (frozen)
 (evaluating))
(torch/scribblings/examples/07-asr (asr 4 5)
 (next-draw 0.45770755410194397 0.2406749576330185)
 (hparams)
 (descendants
  "conv1"
  "conv2"
  "dilations"
  "dilations.0"
  "dilations.1"
  "dilations.2"
  "dilations.3"
  "encoder"
  "encoder.layers"
  "encoder.layers.0"
  "encoder.layers.0.self-attn"
  "encoder.layers.0.self-attn.query"
  "encoder.layers.0.self-attn.key"
  "encoder.layers.0.self-attn.value"
  "encoder.layers.0.self-attn.out"
  "encoder.layers.0.linear1"
  "encoder.layers.0.dropout"
  "encoder.layers.0.linear2"
  "encoder.layers.0.norm1"
  "encoder.layers.0.norm2"
  "encoder.layers.0.dropout1"
  "encoder.layers.0.dropout2"
  "encoder.layers.1"
  "encoder.layers.1.self-attn"
  "encoder.layers.1.self-attn.query"
  "encoder.layers.1.self-attn.key"
  "encoder.layers.1.self-attn.value"
  "encoder.layers.1.self-attn.out"
  "encoder.layers.1.linear1"
  "encoder.layers.1.dropout"
  "encoder.layers.1.linear2"
  "encoder.layers.1.norm1"
  "encoder.layers.1.norm2"
  "encoder.layers.1.dropout1"
  "encoder.layers.1.dropout2"
  "encoder.layers.2"
  "encoder.layers.2.self-attn"
  "encoder.layers.2.self-attn.query"
  "encoder.layers.2.self-attn.key"
  "encoder.layers.2.self-attn.value"
  "encoder.layers.2.self-attn.out"
  "encoder.layers.2.linear1"
  "encoder.layers.2.dropout"
  "encoder.layers.2.linear2"
  "encoder.layers.2.norm1"
  "encoder.layers.2.norm2"
  "encoder.layers.2.dropout1"
  "encoder.layers.2.dropout2"
  "encoder.layers.3"
  "encoder.layers.3.self-attn"
  "encoder.layers.3.self-attn.query"
  "encoder.layers.3.self-attn.key"
  "encoder.layers.3.self-attn.value"
  "encoder.layers.3.self-attn.out"
  "encoder.layers.3.linear1"
  "encoder.layers.3.dropout"
  "encoder.layers.3.linear2"
  "encoder.layers.3.norm1"
  "encoder.layers.3.norm2"
  "encoder.layers.3.dropout1"
  "encoder.layers.3.dropout2"
  "encoder.layers.4"
  "encoder.layers.4.self-attn"
  "encoder.layers.4.self-attn.query"
  "encoder.layers.4.self-attn.key"
  "encoder.layers.4.self-attn.value"
  "encoder.layers.4.self-attn.out"
  "encoder.layers.4.linear1"
  "encoder.layers.4.dropout"
  "encoder.layers.4.linear2"
  "encoder.layers.4.norm1"
  "encoder.layers.4.norm2"
  "encoder.layers.4.dropout1"
  "encoder.layers.4.dropout2"
  "encoder.layers.5"
  "encoder.layers.5.self-attn"
  "encoder.layers.5.self-attn.query"
  "encoder.layers.5.self-attn.key"
  "encoder.layers.5.self-attn.value"
  "encoder.layers.5.self-attn.out"
  "encoder.layers.5.linear1"
  "encoder.layers.5.dropout"
  "encoder.layers.5.linear2"
  "encoder.layers.5.norm1"
  "encoder.layers.5.norm2"
  "encoder.layers.5.dropout1"
  "encoder.layers.5.dropout2"
  "encoder.norm"
  "ctc-head"
  "tok-emb"
  "decoder"
  "decoder.layers"
  "decoder.layers.0"
  "decoder.layers.0.self-attn"
  "decoder.layers.0.self-attn.query"
  "decoder.layers.0.self-attn.key"
  "decoder.layers.0.self-attn.value"
  "decoder.layers.0.self-attn.out"
  "decoder.layers.0.multihead-attn"
  "decoder.layers.0.multihead-attn.query"
  "decoder.layers.0.multihead-attn.key"
  "decoder.layers.0.multihead-attn.value"
  "decoder.layers.0.multihead-attn.out"
  "decoder.layers.0.linear1"
  "decoder.layers.0.dropout"
  "decoder.layers.0.linear2"
  "decoder.layers.0.norm1"
  "decoder.layers.0.norm2"
  "decoder.layers.0.norm3"
  "decoder.layers.0.dropout1"
  "decoder.layers.0.dropout2"
  "decoder.layers.0.dropout3"
  "decoder.layers.1"
  "decoder.layers.1.self-attn"
  "decoder.layers.1.self-attn.query"
  "decoder.layers.1.self-attn.key"
  "decoder.layers.1.self-attn.value"
  "decoder.layers.1.self-attn.out"
  "decoder.layers.1.multihead-attn"
  "decoder.layers.1.multihead-attn.query"
  "decoder.layers.1.multihead-attn.key"
  "decoder.layers.1.multihead-attn.value"
  "decoder.layers.1.multihead-attn.out"
  "decoder.layers.1.linear1"
  "decoder.layers.1.dropout"
  "decoder.layers.1.linear2"
  "decoder.layers.1.norm1"
  "decoder.layers.1.norm2"
  "decoder.layers.1.norm3"
  "decoder.layers.1.dropout1"
  "decoder.layers.1.dropout2"
  "decoder.layers.1.dropout3"
  "decoder.layers.2"
  "decoder.layers.2.self-attn"
  "decoder.layers.2.self-attn.query"
  "decoder.layers.2.self-attn.key"
  "decoder.layers.2.self-attn.value"
  "decoder.layers.2.self-attn.out"
  "decoder.layers.2.multihead-attn"
  "decoder.layers.2.multihead-attn.query"
  "decoder.layers.2.multihead-attn.key"
  "decoder.layers.2.multihead-attn.value"
  "decoder.layers.2.multihead-attn.out"
  "decoder.layers.2.linear1"
  "decoder.layers.2.dropout"
  "decoder.layers.2.linear2"
  "decoder.layers.2.norm1"
  "decoder.layers.2.norm2"
  "decoder.layers.2.norm3"
  "decoder.layers.2.dropout1"
  "decoder.layers.2.dropout2"
  "decoder.layers.2.dropout3"
  "decoder.layers.3"
  "decoder.layers.3.self-attn"
  "decoder.layers.3.self-attn.query"
  "decoder.layers.3.self-attn.key"
  "decoder.layers.3.self-attn.value"
  "decoder.layers.3.self-attn.out"
  "decoder.layers.3.multihead-attn"
  "decoder.layers.3.multihead-attn.query"
  "decoder.layers.3.multihead-attn.key"
  "decoder.layers.3.multihead-attn.value"
  "decoder.layers.3.multihead-attn.out"
  "decoder.layers.3.linear1"
  "decoder.layers.3.dropout"
  "decoder.layers.3.linear2"
  "decoder.layers.3.norm1"
  "decoder.layers.3.norm2"
  "decoder.layers.3.norm3"
  "decoder.layers.3.dropout1"
  "decoder.layers.3.dropout2"
  "decoder.layers.3.dropout3"
  "decoder.layers.4"
  "decoder.layers.4.self-attn"
  "decoder.layers.4.self-attn.query"
  "decoder.layers.4.self-attn.key"
  "decoder.layers.4.self-attn.value"
  "decoder.layers.4.self-attn.out"
  "decoder.layers.4.multihead-attn"
  "decoder.layers.4.multihead-attn.query"
  "decoder.layers.4.multihead-attn.key"
  "decoder.layers.4.multihead-attn.value"
  "decoder.layers.4.multihead-attn.out"
  "decoder.layers.4.linear1"
  "decoder.layers.4.dropout"
  "decoder.layers.4.linear2"
  "decoder.layers.4.norm1"
  "decoder.layers.4.norm2"
  "decoder.layers.4.norm3"
  "decoder.layers.4.dropout1"
  "decoder.layers.4.dropout2"
  "decoder.layers.4.dropout3"
  "decoder.layers.5"
  "decoder.layers.5.self-attn"
  "decoder.layers.5.self-attn.query"
  "decoder.layers.5.self-attn.key"
  "decoder.layers.5.self-attn.value"
  "decoder.layers.5.self-attn.out"
  "decoder.layers.5.multihead-attn"
  "decoder.layers.5.multihead-attn.query"
  "decoder.layers.5.multihead-attn.key"
  "decoder.layers.5.multihead-attn.value"
  "decoder.layers.5.multihead-attn.out"
  "decoder.layers.5.linear1"
  "decoder.layers.5.dropout"
  "decoder.layers.5.linear2"
  "decoder.layers.5.norm1"
  "decoder.layers.5.norm2"
  "decoder.layers.5.norm3"
  "decoder.layers.5.dropout1"
  "decoder.layers.5.dropout2"
  "decoder.layers.5.dropout3"
  "decoder.norm"
  "hdrop"
  "head")
 (parameters
  "conv1.weight"
  "conv1.bias"
  "conv2.weight"
  "conv2.bias"
  "dilations.0.weight"
  "dilations.0.bias"
  "dilations.1.weight"
  "dilations.1.bias"
  "dilations.2.weight"
  "dilations.2.bias"
  "dilations.3.weight"
  "dilations.3.bias"
  "encoder.layers.0.self-attn.query.weight"
  "encoder.layers.0.self-attn.query.bias"
  "encoder.layers.0.self-attn.key.weight"
  "encoder.layers.0.self-attn.key.bias"
  "encoder.layers.0.self-attn.value.weight"
  "encoder.layers.0.self-attn.value.bias"
  "encoder.layers.0.self-attn.out.weight"
  "encoder.layers.0.self-attn.out.bias"
  "encoder.layers.0.linear1.weight"
  "encoder.layers.0.linear1.bias"
  "encoder.layers.0.linear2.weight"
  "encoder.layers.0.linear2.bias"
  "encoder.layers.0.norm1.weight"
  "encoder.layers.0.norm1.bias"
  "encoder.layers.0.norm2.weight"
  "encoder.layers.0.norm2.bias"
  "encoder.layers.1.self-attn.query.weight"
  "encoder.layers.1.self-attn.query.bias"
  "encoder.layers.1.self-attn.key.weight"
  "encoder.layers.1.self-attn.key.bias"
  "encoder.layers.1.self-attn.value.weight"
  "encoder.layers.1.self-attn.value.bias"
  "encoder.layers.1.self-attn.out.weight"
  "encoder.layers.1.self-attn.out.bias"
  "encoder.layers.1.linear1.weight"
  "encoder.layers.1.linear1.bias"
  "encoder.layers.1.linear2.weight"
  "encoder.layers.1.linear2.bias"
  "encoder.layers.1.norm1.weight"
  "encoder.layers.1.norm1.bias"
  "encoder.layers.1.norm2.weight"
  "encoder.layers.1.norm2.bias"
  "encoder.layers.2.self-attn.query.weight"
  "encoder.layers.2.self-attn.query.bias"
  "encoder.layers.2.self-attn.key.weight"
  "encoder.layers.2.self-attn.key.bias"
  "encoder.layers.2.self-attn.value.weight"
  "encoder.layers.2.self-attn.value.bias"
  "encoder.layers.2.self-attn.out.weight"
  "encoder.layers.2.self-attn.out.bias"
  "encoder.layers.2.linear1.weight"
  "encoder.layers.2.linear1.bias"
  "encoder.layers.2.linear2.weight"
  "encoder.layers.2.linear2.bias"
  "encoder.layers.2.norm1.weight"
  "encoder.layers.2.norm1.bias"
  "encoder.layers.2.norm2.weight"
  "encoder.layers.2.norm2.bias"
  "encoder.layers.3.self-attn.query.weight"
  "encoder.layers.3.self-attn.query.bias"
  "encoder.layers.3.self-attn.key.weight"
  "encoder.layers.3.self-attn.key.bias"
  "encoder.layers.3.self-attn.value.weight"
  "encoder.layers.3.self-attn.value.bias"
  "encoder.layers.3.self-attn.out.weight"
  "encoder.layers.3.self-attn.out.bias"
  "encoder.layers.3.linear1.weight"
  "encoder.layers.3.linear1.bias"
  "encoder.layers.3.linear2.weight"
  "encoder.layers.3.linear2.bias"
  "encoder.layers.3.norm1.weight"
  "encoder.layers.3.norm1.bias"
  "encoder.layers.3.norm2.weight"
  "encoder.layers.3.norm2.bias"
  "encoder.layers.4.self-attn.query.weight"
  "encoder.layers.4.self-attn.query.bias"
  "encoder.layers.4.self-attn.key.weight"
  "encoder.layers.4.self-attn.key.bias"
  "encoder.layers.4.self-attn.value.weight"
  "encoder.layers.4.self-attn.value.bias"
  "encoder.layers.4.self-attn.out.weight"
  "encoder.layers.4.self-attn.out.bias"
  "encoder.layers.4.linear1.weight"
  "encoder.layers.4.linear1.bias"
  "encoder.layers.4.linear2.weight"
  "encoder.layers.4.linear2.bias"
  "encoder.layers.4.norm1.weight"
  "encoder.layers.4.norm1.bias"
  "encoder.layers.4.norm2.weight"
  "encoder.layers.4.norm2.bias"
  "encoder.layers.5.self-attn.query.weight"
  "encoder.layers.5.self-attn.query.bias"
  "encoder.layers.5.self-attn.key.weight"
  "encoder.layers.5.self-attn.key.bias"
  "encoder.layers.5.self-attn.value.weight"
  "encoder.layers.5.self-attn.value.bias"
  "encoder.layers.5.self-attn.out.weight"
  "encoder.layers.5.self-attn.out.bias"
  "encoder.layers.5.linear1.weight"
  "encoder.layers.5.linear1.bias"
  "encoder.layers.5.linear2.weight"
  "encoder.layers.5.linear2.bias"
  "encoder.layers.5.norm1.weight"
  "encoder.layers.5.norm1.bias"
  "encoder.layers.5.norm2.weight"
  "encoder.layers.5.norm2.bias"
  "encoder.norm.weight"
  "encoder.norm.bias"
  "ctc-head.weight"
  "ctc-head.bias"
  "tok-emb.weight"
  "decoder.layers.0.self-attn.query.weight"
  "decoder.layers.0.self-attn.query.bias"
  "decoder.layers.0.self-attn.key.weight"
  "decoder.layers.0.self-attn.key.bias"
  "decoder.layers.0.self-attn.value.weight"
  "decoder.layers.0.self-attn.value.bias"
  "decoder.layers.0.self-attn.out.weight"
  "decoder.layers.0.self-attn.out.bias"
  "decoder.layers.0.multihead-attn.query.weight"
  "decoder.layers.0.multihead-attn.query.bias"
  "decoder.layers.0.multihead-attn.key.weight"
  "decoder.layers.0.multihead-attn.key.bias"
  "decoder.layers.0.multihead-attn.value.weight"
  "decoder.layers.0.multihead-attn.value.bias"
  "decoder.layers.0.multihead-attn.out.weight"
  "decoder.layers.0.multihead-attn.out.bias"
  "decoder.layers.0.linear1.weight"
  "decoder.layers.0.linear1.bias"
  "decoder.layers.0.linear2.weight"
  "decoder.layers.0.linear2.bias"
  "decoder.layers.0.norm1.weight"
  "decoder.layers.0.norm1.bias"
  "decoder.layers.0.norm2.weight"
  "decoder.layers.0.norm2.bias"
  "decoder.layers.0.norm3.weight"
  "decoder.layers.0.norm3.bias"
  "decoder.layers.1.self-attn.query.weight"
  "decoder.layers.1.self-attn.query.bias"
  "decoder.layers.1.self-attn.key.weight"
  "decoder.layers.1.self-attn.key.bias"
  "decoder.layers.1.self-attn.value.weight"
  "decoder.layers.1.self-attn.value.bias"
  "decoder.layers.1.self-attn.out.weight"
  "decoder.layers.1.self-attn.out.bias"
  "decoder.layers.1.multihead-attn.query.weight"
  "decoder.layers.1.multihead-attn.query.bias"
  "decoder.layers.1.multihead-attn.key.weight"
  "decoder.layers.1.multihead-attn.key.bias"
  "decoder.layers.1.multihead-attn.value.weight"
  "decoder.layers.1.multihead-attn.value.bias"
  "decoder.layers.1.multihead-attn.out.weight"
  "decoder.layers.1.multihead-attn.out.bias"
  "decoder.layers.1.linear1.weight"
  "decoder.layers.1.linear1.bias"
  "decoder.layers.1.linear2.weight"
  "decoder.layers.1.linear2.bias"
  "decoder.layers.1.norm1.weight"
  "decoder.layers.1.norm1.bias"
  "decoder.layers.1.norm2.weight"
  "decoder.layers.1.norm2.bias"
  "decoder.layers.1.norm3.weight"
  "decoder.layers.1.norm3.bias"
  "decoder.layers.2.self-attn.query.weight"
  "decoder.layers.2.self-attn.query.bias"
  "decoder.layers.2.self-attn.key.weight"
  "decoder.layers.2.self-attn.key.bias"
  "decoder.layers.2.self-attn.value.weight"
  "decoder.layers.2.self-attn.value.bias"
  "decoder.layers.2.self-attn.out.weight"
  "decoder.layers.2.self-attn.out.bias"
  "decoder.layers.2.multihead-attn.query.weight"
  "decoder.layers.2.multihead-attn.query.bias"
  "decoder.layers.2.multihead-attn.key.weight"
  "decoder.layers.2.multihead-attn.key.bias"
  "decoder.layers.2.multihead-attn.value.weight"
  "decoder.layers.2.multihead-attn.value.bias"
  "decoder.layers.2.multihead-attn.out.weight"
  "decoder.layers.2.multihead-attn.out.bias"
  "decoder.layers.2.linear1.weight"
  "decoder.layers.2.linear1.bias"
  "decoder.layers.2.linear2.weight"
  "decoder.layers.2.linear2.bias"
  "decoder.layers.2.norm1.weight"
  "decoder.layers.2.norm1.bias"
  "decoder.layers.2.norm2.weight"
  "decoder.layers.2.norm2.bias"
  "decoder.layers.2.norm3.weight"
  "decoder.layers.2.norm3.bias"
  "decoder.layers.3.self-attn.query.weight"
  "decoder.layers.3.self-attn.query.bias"
  "decoder.layers.3.self-attn.key.weight"
  "decoder.layers.3.self-attn.key.bias"
  "decoder.layers.3.self-attn.value.weight"
  "decoder.layers.3.self-attn.value.bias"
  "decoder.layers.3.self-attn.out.weight"
  "decoder.layers.3.self-attn.out.bias"
  "decoder.layers.3.multihead-attn.query.weight"
  "decoder.layers.3.multihead-attn.query.bias"
  "decoder.layers.3.multihead-attn.key.weight"
  "decoder.layers.3.multihead-attn.key.bias"
  "decoder.layers.3.multihead-attn.value.weight"
  "decoder.layers.3.multihead-attn.value.bias"
  "decoder.layers.3.multihead-attn.out.weight"
  "decoder.layers.3.multihead-attn.out.bias"
  "decoder.layers.3.linear1.weight"
  "decoder.layers.3.linear1.bias"
  "decoder.layers.3.linear2.weight"
  "decoder.layers.3.linear2.bias"
  "decoder.layers.3.norm1.weight"
  "decoder.layers.3.norm1.bias"
  "decoder.layers.3.norm2.weight"
  "decoder.layers.3.norm2.bias"
  "decoder.layers.3.norm3.weight"
  "decoder.layers.3.norm3.bias"
  "decoder.layers.4.self-attn.query.weight"
  "decoder.layers.4.self-attn.query.bias"
  "decoder.layers.4.self-attn.key.weight"
  "decoder.layers.4.self-attn.key.bias"
  "decoder.layers.4.self-attn.value.weight"
  "decoder.layers.4.self-attn.value.bias"
  "decoder.layers.4.self-attn.out.weight"
  "decoder.layers.4.self-attn.out.bias"
  "decoder.layers.4.multihead-attn.query.weight"
  "decoder.layers.4.multihead-attn.query.bias"
  "decoder.layers.4.multihead-attn.key.weight"
  "decoder.layers.4.multihead-attn.key.bias"
  "decoder.layers.4.multihead-attn.value.weight"
  "decoder.layers.4.multihead-attn.value.bias"
  "decoder.layers.4.multihead-attn.out.weight"
  "decoder.layers.4.multihead-attn.out.bias"
  "decoder.layers.4.linear1.weight"
  "decoder.layers.4.linear1.bias"
  "decoder.layers.4.linear2.weight"
  "decoder.layers.4.linear2.bias"
  "decoder.layers.4.norm1.weight"
  "decoder.layers.4.norm1.bias"
  "decoder.layers.4.norm2.weight"
  "decoder.layers.4.norm2.bias"
  "decoder.layers.4.norm3.weight"
  "decoder.layers.4.norm3.bias"
  "decoder.layers.5.self-attn.query.weight"
  "decoder.layers.5.self-attn.query.bias"
  "decoder.layers.5.self-attn.key.weight"
  "decoder.layers.5.self-attn.key.bias"
  "decoder.layers.5.self-attn.value.weight"
  "decoder.layers.5.self-attn.value.bias"
  "decoder.layers.5.self-attn.out.weight"
  "decoder.layers.5.self-attn.out.bias"
  "decoder.layers.5.multihead-attn.query.weight"
  "decoder.layers.5.multihead-attn.query.bias"
  "decoder.layers.5.multihead-attn.key.weight"
  "decoder.layers.5.multihead-attn.key.bias"
  "decoder.layers.5.multihead-attn.value.weight"
  "decoder.layers.5.multihead-attn.value.bias"
  "decoder.layers.5.multihead-attn.out.weight"
  "decoder.layers.5.multihead-attn.out.bias"
  "decoder.layers.5.linear1.weight"
  "decoder.layers.5.linear1.bias"
  "decoder.layers.5.linear2.weight"
  "decoder.layers.5.linear2.bias"
  "decoder.layers.5.norm1.weight"
  "decoder.layers.5.norm1.bias"
  "decoder.layers.5.norm2.weight"
  "decoder.layers.5.norm2.bias"
  "decoder.layers.5.norm3.weight"
  "decoder.layers.5.norm3.bias"
  "decoder.norm.weight"
  "decoder.norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("conv1.weight" (64 4 3) float32 (-0.0021612588316202164 0.15485791862010956 -0.2375926673412323 -0.21244730055332184) -0.550239356016391 (0.10384541749954224 -0.20224948227405548 -0.06218278408050537 0.2504487633705139) 2.678515178720631)
  ("conv1.bias" (64) float32 (-0.2214815765619278 -0.08437316119670868 0.09467975050210953 -0.2529039680957794) -0.0854820488311816 (0.06766167283058167 0.010877390392124653 0.1829882115125656 -0.05842938646674156) 0.34835151779856965)
  ("conv2.weight" (64 64 3) float32 (0.0072370972484350204 -0.026846088469028473 -0.060438014566898346 0.029204342514276505) 2.764599447688852 (-0.004024150315672159 -0.06724134832620621 -0.06952795386314392 -0.04896660894155502) 0.04937621511971102)
  ("conv2.bias" (64) float32 (0.038222815841436386 0.036128267645835876 0.025155415758490562 0.03889285773038864) 0.40192181209567934 (-0.030403301119804382 0.029042577371001244 0.03377380594611168 -0.00912767369300127) -0.1338923371028556)
  ("dilations.0.weight" (64 64 3) float32 (0.006496242247521877 0.04561339691281319 0.00599191477522254 -0.02130873128771782) 2.9992165696776283 (0.01895928755402565 0.03691926971077919 0.028730299323797226 -0.06905046850442886) 5.472395200376519)
  ("dilations.0.bias" (64) float32 (-0.05962786078453064 0.04937533661723137 -0.0693901777267456 0.03753843158483505) 0.3602235831785947 (-0.031071510165929794 0.04528538137674332 0.0430230088531971 -0.013318932615220547) -0.18533517594805438)
  ("dilations.1.weight" (64 64 3) float32 (0.06619545817375183 -0.0023451175075024366 0.05046156048774719 0.04148560389876366) 2.947137783204198 (-0.016463948413729668 -0.008787383325397968 0.06194263696670532 -0.062317896634340286) 6.202780965532499)
  ("dilations.1.bias" (64) float32 (-0.013637878932058811 0.012768552638590336 -0.038455549627542496 0.034996792674064636) -0.6388032756731263 (0.01479759719222784 0.037124887108802795 -0.039849936962127686 0.009478124789893627) 0.0143695771208662)
  ("dilations.2.weight" (64 64 3) float32 (-0.04344205558300018 -0.03508688509464264 -0.019849734380841255 -0.034291788935661316) -5.478570311937801 (0.033090170472860336 -0.02643464133143425 0.01438459288328886 -0.04314997419714928) -1.1476429886148571)
  ("dilations.2.bias" (64) float32 (0.06879106909036636 0.03919970244169235 -0.03906479477882385 0.04072052985429764) -0.23413783009164035 (0.035879041999578476 -0.023772651329636574 0.022034360095858574 0.035764724016189575) -0.013034680050251629)
  ("dilations.3.weight" (64 64 3) float32 (-0.03812461346387863 -0.015378553420305252 -0.030300820246338844 0.02288617007434368) 1.411671089454103 (0.037970442324876785 -0.06086154282093048 0.03161533549427986 -0.024942083284258842) -0.4010571906657926)
  ("dilations.3.bias" (64) float32 (-0.047376446425914764 -0.0717773288488388 0.056115034967660904 0.06367224454879761) -0.11080215265974402 (-0.05630457028746605 0.056414373219013214 0.026040641590952873 -0.060643114149570465) 0.11443573732602152)
  ("encoder.layers.0.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.0.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.0.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.0.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.0.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.0.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.0.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.0.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.0.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.0.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.0.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.1.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.1.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.1.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.1.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.1.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.1.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.1.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.2.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.2.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.2.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.2.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.2.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.2.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.2.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.2.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.2.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.2.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.3.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.3.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.3.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.3.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.3.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.3.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.3.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.3.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.3.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.3.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.4.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.4.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.4.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.4.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.4.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.4.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.4.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.4.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.4.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.4.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.query.weight" (64 64) float32 (0.0032117476221174 0.07591791450977325 -0.14999525249004364 -0.0717519000172615) -3.9437868160275684 (-0.0430234931409359 0.117347352206707 -0.11272264271974564 -0.13235285878181458) -6.738363768250018)
  ("encoder.layers.5.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.key.weight" (64 64) float32 (-0.04055127874016762 -0.03135222941637039 -0.10973542183637619 0.028369301930069923) 5.89762539998992 (-0.13022840023040771 0.13221512734889984 0.017139127478003502 0.015060839243233204) -1.107964067213625)
  ("encoder.layers.5.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.value.weight" (64 64) float32 (0.030747713521122932 0.09990382939577103 0.04624181240797043 -0.09882081300020218) -7.538036383612052 (-0.15007857978343964 -0.10153935104608536 -0.05604436993598938 0.03319370374083519) -3.0631213625832086)
  ("encoder.layers.5.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.out.weight" (64 64) float32 (-0.04002290964126587 -0.07276405394077301 -0.0014857649803161621 0.07177221775054932) -2.04758383333683 (-0.04225970804691315 -0.020771101117134094 -0.054996296763420105 -0.1050170511007309) -7.099087055450896)
  ("encoder.layers.5.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.linear1.weight" (256 64) float32 (0.10763445496559143 -0.06913316249847412 0.02716289460659027 0.028972774744033813) 13.248822167515755 (-0.09020453691482544 0.06375451385974884 -0.04116271436214447 0.030885368585586548) -7.514533936980183)
  ("encoder.layers.5.linear1.bias" (256) float32 (0.11001862585544586 0.004575997591018677 -0.029404371976852417 0.10000775754451752) -0.4507499039173126 (0.07575149834156036 -0.025076299905776978 0.12043872475624084 -0.02280469238758087) 0.03586499689223263)
  ("encoder.layers.5.linear2.weight" (64 256) float32 (0.04394623637199402 0.0469527468085289 -0.006963178515434265 0.028630249202251434) -0.46783968061208725 (-0.01110202819108963 0.008340142667293549 -0.016107209026813507 0.0010748207569122314) -4.741017514898461)
  ("encoder.layers.5.linear2.bias" (64) float32 (0.0016130954027175903 -0.010673686861991882 -0.012461833655834198 -0.061653442680835724) -0.10882683843374252 (0.010558143258094788 -0.024315133690834045 -0.04843439906835556 0.017082922160625458) -0.2372419726061702)
  ("encoder.layers.5.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.5.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.layers.5.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("encoder.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ctc-head.weight" (6 64) float32 (0.10815407335758209 -0.06077153980731964 0.06911027431488037 -0.11258460581302643) -0.414559006690979 (-0.011493727564811707 -0.014242857694625854 0.12238019704818726 -0.07695434987545013) -0.37003800505758533)
  ("ctc-head.bias" (6) float32 (0.10897782444953918 0.013552635908126831 0.023595169186592102 -0.07792973518371582) -0.15638050436973572 (0.023595169186592102 -0.07792973518371582 -0.10424990952014923 -0.12032648921012878) 0.21764135639542675)
  ("tok-emb.weight" (7 64) float32 (0.5305497050285339 -0.8179420232772827 0.5647176504135132 0.21900959312915802) 19.46816954726819 (-0.1759900003671646 -0.5073659420013428 0.8107966184616089 0.20461027324199677) 4.446792864607994)
  ("decoder.layers.0.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.0.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.0.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.0.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.0.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.0.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.0.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.0.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.0.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.0.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.0.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.0.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.0.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.0.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.0.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.0.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.1.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.1.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.1.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.1.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.1.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.1.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.1.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.1.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.1.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.1.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.1.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.1.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.2.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.2.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.2.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.2.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.2.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.2.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.2.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.2.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.2.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.2.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.2.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.2.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.2.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.2.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.2.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.3.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.3.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.3.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.3.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.3.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.3.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.3.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.3.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.3.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.3.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.3.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.3.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.3.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.3.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.3.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.4.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.4.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.4.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.4.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.4.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.4.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.4.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.4.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.4.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.4.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.4.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.4.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.4.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.4.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.4.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.query.weight" (64 64) float32 (-0.1382766216993332 0.12708699703216553 -0.1491755247116089 -0.06794749945402145) 6.670983594172867 (-0.014382172375917435 -0.01845189556479454 -0.09104390442371368 -0.126395583152771) 4.949681332884211)
  ("decoder.layers.5.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.key.weight" (64 64) float32 (-0.041705742478370667 0.09102647751569748 0.0953996479511261 0.10371184349060059) -1.9921566169250582 (-0.08050380647182465 -0.05811683461070061 0.06349239498376846 0.07825042307376862) 5.169316409846616)
  ("decoder.layers.5.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.value.weight" (64 64) float32 (-0.017111387103796005 0.15059807896614075 0.1177954450249672 -0.14303246140480042) 8.219754868003747 (0.0517437644302845 -0.09918800741434097 0.080929234623909 -0.014843115583062172) -7.706419384587321)
  ("decoder.layers.5.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.out.weight" (64 64) float32 (0.013573020696640015 -0.03124302625656128 0.08064000308513641 -0.035534992814064026) 1.8661587834358215 (-0.07473225891590118 -0.0857892781496048 -0.01758362352848053 0.008135616779327393) -3.915894750938708)
  ("decoder.layers.5.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.query.weight" (64 64) float32 (0.1210433840751648 0.10598248988389969 -0.0018965709023177624 -0.025522558018565178) -14.145278114739995 (-0.10418324172496796 -0.0997108519077301 0.08528289198875427 -0.07363785058259964) 2.183921812249981)
  ("decoder.layers.5.multihead-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.key.weight" (64 64) float32 (-0.13903596997261047 -0.0821208581328392 0.13104985654354095 0.07902853935956955) 2.797928598520116 (-0.04351213946938515 0.1530417650938034 -0.11912640929222107 0.14522762596607208) 3.406020220395585)
  ("decoder.layers.5.multihead-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.value.weight" (64 64) float32 (0.06716915220022202 -0.07430285215377808 -0.018063751980662346 -0.10466435551643372) -6.68040231872601 (-0.1284695565700531 0.04152946546673775 -0.05935695022344589 -0.11613587290048599) -8.882981190928536)
  ("decoder.layers.5.multihead-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.out.weight" (64 64) float32 (-0.04648023843765259 -0.035359665751457214 0.11167526245117188 -0.08982343971729279) 8.397086188197136 (0.07766318321228027 0.09661082923412323 0.06773434579372406 0.10024626553058624) 2.0510716100337723)
  ("decoder.layers.5.multihead-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.linear1.weight" (256 64) float32 (-2.8714537620544434e-5 -0.05377757549285889 -0.025447994470596313 -0.0991964042186737) 13.559980854392052 (0.04122185707092285 0.05040577054023743 -0.037346839904785156 -0.10775718092918396) -2.2977209148406748)
  ("decoder.layers.5.linear1.bias" (256) float32 (0.11527517437934875 -0.06491048634052277 -0.0826641172170639 0.07524563372135162) -1.3964924961328506 (0.0406063050031662 -0.0936337262392044 -0.12287662923336029 -0.015367016196250916) 1.0641620808073822)
  ("decoder.layers.5.linear2.weight" (64 256) float32 (-0.056234829127788544 0.057626307010650635 0.04697491228580475 -0.00913575291633606) 12.500399209558964 (0.04317987710237503 -0.016845613718032837 -0.03341449797153473 -0.048955924808979034) -0.1903501859719815)
  ("decoder.layers.5.linear2.bias" (64) float32 (-0.04453141987323761 0.03440364450216293 -0.056170299649238586 -0.020002000033855438) -0.2941192761063576 (0.046943023800849915 0.04692623019218445 -0.025898277759552002 0.015239499509334564) 0.02339393447544328)
  ("decoder.layers.5.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.5.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.5.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.norm3.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.layers.5.norm3.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("decoder.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (6 64) float32 (0.07650686800479889 0.025217801332473755 -0.042898669838905334 -0.028240859508514404) -0.4744611233472824 (-0.009589731693267822 0.012294173240661621 0.08683761954307556 0.0292767733335495) -1.1571773680065096)
  ("head.bias" (6) float32 (0.024431124329566956 0.06591856479644775 -0.03412359952926636 -0.11206561326980591) 0.02376730740070343 (-0.03412359952926636 -0.11206561326980591 0.0315835177898407 0.04802331328392029) 0.1781696542198872))
 (frozen)
 (evaluating))
(torch/scribblings/examples/07-asr (asr 4 5 #:n-embd 8 #:n-head 2 #:dropout 0.1)
 (next-draw 0.12766239047050476 1.06782066822052)
 (hparams)
 (descendants
  "conv1"
  "conv2"
  "dilations"
  "dilations.0"
  "dilations.1"
  "dilations.2"
  "dilations.3"
  "encoder"
  "encoder.layers"
  "encoder.layers.0"
  "encoder.layers.0.self-attn"
  "encoder.layers.0.self-attn.query"
  "encoder.layers.0.self-attn.key"
  "encoder.layers.0.self-attn.value"
  "encoder.layers.0.self-attn.out"
  "encoder.layers.0.linear1"
  "encoder.layers.0.dropout"
  "encoder.layers.0.linear2"
  "encoder.layers.0.norm1"
  "encoder.layers.0.norm2"
  "encoder.layers.0.dropout1"
  "encoder.layers.0.dropout2"
  "encoder.layers.1"
  "encoder.layers.1.self-attn"
  "encoder.layers.1.self-attn.query"
  "encoder.layers.1.self-attn.key"
  "encoder.layers.1.self-attn.value"
  "encoder.layers.1.self-attn.out"
  "encoder.layers.1.linear1"
  "encoder.layers.1.dropout"
  "encoder.layers.1.linear2"
  "encoder.layers.1.norm1"
  "encoder.layers.1.norm2"
  "encoder.layers.1.dropout1"
  "encoder.layers.1.dropout2"
  "encoder.layers.2"
  "encoder.layers.2.self-attn"
  "encoder.layers.2.self-attn.query"
  "encoder.layers.2.self-attn.key"
  "encoder.layers.2.self-attn.value"
  "encoder.layers.2.self-attn.out"
  "encoder.layers.2.linear1"
  "encoder.layers.2.dropout"
  "encoder.layers.2.linear2"
  "encoder.layers.2.norm1"
  "encoder.layers.2.norm2"
  "encoder.layers.2.dropout1"
  "encoder.layers.2.dropout2"
  "encoder.layers.3"
  "encoder.layers.3.self-attn"
  "encoder.layers.3.self-attn.query"
  "encoder.layers.3.self-attn.key"
  "encoder.layers.3.self-attn.value"
  "encoder.layers.3.self-attn.out"
  "encoder.layers.3.linear1"
  "encoder.layers.3.dropout"
  "encoder.layers.3.linear2"
  "encoder.layers.3.norm1"
  "encoder.layers.3.norm2"
  "encoder.layers.3.dropout1"
  "encoder.layers.3.dropout2"
  "encoder.layers.4"
  "encoder.layers.4.self-attn"
  "encoder.layers.4.self-attn.query"
  "encoder.layers.4.self-attn.key"
  "encoder.layers.4.self-attn.value"
  "encoder.layers.4.self-attn.out"
  "encoder.layers.4.linear1"
  "encoder.layers.4.dropout"
  "encoder.layers.4.linear2"
  "encoder.layers.4.norm1"
  "encoder.layers.4.norm2"
  "encoder.layers.4.dropout1"
  "encoder.layers.4.dropout2"
  "encoder.layers.5"
  "encoder.layers.5.self-attn"
  "encoder.layers.5.self-attn.query"
  "encoder.layers.5.self-attn.key"
  "encoder.layers.5.self-attn.value"
  "encoder.layers.5.self-attn.out"
  "encoder.layers.5.linear1"
  "encoder.layers.5.dropout"
  "encoder.layers.5.linear2"
  "encoder.layers.5.norm1"
  "encoder.layers.5.norm2"
  "encoder.layers.5.dropout1"
  "encoder.layers.5.dropout2"
  "encoder.norm"
  "ctc-head"
  "tok-emb"
  "decoder"
  "decoder.layers"
  "decoder.layers.0"
  "decoder.layers.0.self-attn"
  "decoder.layers.0.self-attn.query"
  "decoder.layers.0.self-attn.key"
  "decoder.layers.0.self-attn.value"
  "decoder.layers.0.self-attn.out"
  "decoder.layers.0.multihead-attn"
  "decoder.layers.0.multihead-attn.query"
  "decoder.layers.0.multihead-attn.key"
  "decoder.layers.0.multihead-attn.value"
  "decoder.layers.0.multihead-attn.out"
  "decoder.layers.0.linear1"
  "decoder.layers.0.dropout"
  "decoder.layers.0.linear2"
  "decoder.layers.0.norm1"
  "decoder.layers.0.norm2"
  "decoder.layers.0.norm3"
  "decoder.layers.0.dropout1"
  "decoder.layers.0.dropout2"
  "decoder.layers.0.dropout3"
  "decoder.layers.1"
  "decoder.layers.1.self-attn"
  "decoder.layers.1.self-attn.query"
  "decoder.layers.1.self-attn.key"
  "decoder.layers.1.self-attn.value"
  "decoder.layers.1.self-attn.out"
  "decoder.layers.1.multihead-attn"
  "decoder.layers.1.multihead-attn.query"
  "decoder.layers.1.multihead-attn.key"
  "decoder.layers.1.multihead-attn.value"
  "decoder.layers.1.multihead-attn.out"
  "decoder.layers.1.linear1"
  "decoder.layers.1.dropout"
  "decoder.layers.1.linear2"
  "decoder.layers.1.norm1"
  "decoder.layers.1.norm2"
  "decoder.layers.1.norm3"
  "decoder.layers.1.dropout1"
  "decoder.layers.1.dropout2"
  "decoder.layers.1.dropout3"
  "decoder.layers.2"
  "decoder.layers.2.self-attn"
  "decoder.layers.2.self-attn.query"
  "decoder.layers.2.self-attn.key"
  "decoder.layers.2.self-attn.value"
  "decoder.layers.2.self-attn.out"
  "decoder.layers.2.multihead-attn"
  "decoder.layers.2.multihead-attn.query"
  "decoder.layers.2.multihead-attn.key"
  "decoder.layers.2.multihead-attn.value"
  "decoder.layers.2.multihead-attn.out"
  "decoder.layers.2.linear1"
  "decoder.layers.2.dropout"
  "decoder.layers.2.linear2"
  "decoder.layers.2.norm1"
  "decoder.layers.2.norm2"
  "decoder.layers.2.norm3"
  "decoder.layers.2.dropout1"
  "decoder.layers.2.dropout2"
  "decoder.layers.2.dropout3"
  "decoder.layers.3"
  "decoder.layers.3.self-attn"
  "decoder.layers.3.self-attn.query"
  "decoder.layers.3.self-attn.key"
  "decoder.layers.3.self-attn.value"
  "decoder.layers.3.self-attn.out"
  "decoder.layers.3.multihead-attn"
  "decoder.layers.3.multihead-attn.query"
  "decoder.layers.3.multihead-attn.key"
  "decoder.layers.3.multihead-attn.value"
  "decoder.layers.3.multihead-attn.out"
  "decoder.layers.3.linear1"
  "decoder.layers.3.dropout"
  "decoder.layers.3.linear2"
  "decoder.layers.3.norm1"
  "decoder.layers.3.norm2"
  "decoder.layers.3.norm3"
  "decoder.layers.3.dropout1"
  "decoder.layers.3.dropout2"
  "decoder.layers.3.dropout3"
  "decoder.layers.4"
  "decoder.layers.4.self-attn"
  "decoder.layers.4.self-attn.query"
  "decoder.layers.4.self-attn.key"
  "decoder.layers.4.self-attn.value"
  "decoder.layers.4.self-attn.out"
  "decoder.layers.4.multihead-attn"
  "decoder.layers.4.multihead-attn.query"
  "decoder.layers.4.multihead-attn.key"
  "decoder.layers.4.multihead-attn.value"
  "decoder.layers.4.multihead-attn.out"
  "decoder.layers.4.linear1"
  "decoder.layers.4.dropout"
  "decoder.layers.4.linear2"
  "decoder.layers.4.norm1"
  "decoder.layers.4.norm2"
  "decoder.layers.4.norm3"
  "decoder.layers.4.dropout1"
  "decoder.layers.4.dropout2"
  "decoder.layers.4.dropout3"
  "decoder.layers.5"
  "decoder.layers.5.self-attn"
  "decoder.layers.5.self-attn.query"
  "decoder.layers.5.self-attn.key"
  "decoder.layers.5.self-attn.value"
  "decoder.layers.5.self-attn.out"
  "decoder.layers.5.multihead-attn"
  "decoder.layers.5.multihead-attn.query"
  "decoder.layers.5.multihead-attn.key"
  "decoder.layers.5.multihead-attn.value"
  "decoder.layers.5.multihead-attn.out"
  "decoder.layers.5.linear1"
  "decoder.layers.5.dropout"
  "decoder.layers.5.linear2"
  "decoder.layers.5.norm1"
  "decoder.layers.5.norm2"
  "decoder.layers.5.norm3"
  "decoder.layers.5.dropout1"
  "decoder.layers.5.dropout2"
  "decoder.layers.5.dropout3"
  "decoder.norm"
  "hdrop"
  "head")
 (parameters
  "conv1.weight"
  "conv1.bias"
  "conv2.weight"
  "conv2.bias"
  "dilations.0.weight"
  "dilations.0.bias"
  "dilations.1.weight"
  "dilations.1.bias"
  "dilations.2.weight"
  "dilations.2.bias"
  "dilations.3.weight"
  "dilations.3.bias"
  "encoder.layers.0.self-attn.query.weight"
  "encoder.layers.0.self-attn.query.bias"
  "encoder.layers.0.self-attn.key.weight"
  "encoder.layers.0.self-attn.key.bias"
  "encoder.layers.0.self-attn.value.weight"
  "encoder.layers.0.self-attn.value.bias"
  "encoder.layers.0.self-attn.out.weight"
  "encoder.layers.0.self-attn.out.bias"
  "encoder.layers.0.linear1.weight"
  "encoder.layers.0.linear1.bias"
  "encoder.layers.0.linear2.weight"
  "encoder.layers.0.linear2.bias"
  "encoder.layers.0.norm1.weight"
  "encoder.layers.0.norm1.bias"
  "encoder.layers.0.norm2.weight"
  "encoder.layers.0.norm2.bias"
  "encoder.layers.1.self-attn.query.weight"
  "encoder.layers.1.self-attn.query.bias"
  "encoder.layers.1.self-attn.key.weight"
  "encoder.layers.1.self-attn.key.bias"
  "encoder.layers.1.self-attn.value.weight"
  "encoder.layers.1.self-attn.value.bias"
  "encoder.layers.1.self-attn.out.weight"
  "encoder.layers.1.self-attn.out.bias"
  "encoder.layers.1.linear1.weight"
  "encoder.layers.1.linear1.bias"
  "encoder.layers.1.linear2.weight"
  "encoder.layers.1.linear2.bias"
  "encoder.layers.1.norm1.weight"
  "encoder.layers.1.norm1.bias"
  "encoder.layers.1.norm2.weight"
  "encoder.layers.1.norm2.bias"
  "encoder.layers.2.self-attn.query.weight"
  "encoder.layers.2.self-attn.query.bias"
  "encoder.layers.2.self-attn.key.weight"
  "encoder.layers.2.self-attn.key.bias"
  "encoder.layers.2.self-attn.value.weight"
  "encoder.layers.2.self-attn.value.bias"
  "encoder.layers.2.self-attn.out.weight"
  "encoder.layers.2.self-attn.out.bias"
  "encoder.layers.2.linear1.weight"
  "encoder.layers.2.linear1.bias"
  "encoder.layers.2.linear2.weight"
  "encoder.layers.2.linear2.bias"
  "encoder.layers.2.norm1.weight"
  "encoder.layers.2.norm1.bias"
  "encoder.layers.2.norm2.weight"
  "encoder.layers.2.norm2.bias"
  "encoder.layers.3.self-attn.query.weight"
  "encoder.layers.3.self-attn.query.bias"
  "encoder.layers.3.self-attn.key.weight"
  "encoder.layers.3.self-attn.key.bias"
  "encoder.layers.3.self-attn.value.weight"
  "encoder.layers.3.self-attn.value.bias"
  "encoder.layers.3.self-attn.out.weight"
  "encoder.layers.3.self-attn.out.bias"
  "encoder.layers.3.linear1.weight"
  "encoder.layers.3.linear1.bias"
  "encoder.layers.3.linear2.weight"
  "encoder.layers.3.linear2.bias"
  "encoder.layers.3.norm1.weight"
  "encoder.layers.3.norm1.bias"
  "encoder.layers.3.norm2.weight"
  "encoder.layers.3.norm2.bias"
  "encoder.layers.4.self-attn.query.weight"
  "encoder.layers.4.self-attn.query.bias"
  "encoder.layers.4.self-attn.key.weight"
  "encoder.layers.4.self-attn.key.bias"
  "encoder.layers.4.self-attn.value.weight"
  "encoder.layers.4.self-attn.value.bias"
  "encoder.layers.4.self-attn.out.weight"
  "encoder.layers.4.self-attn.out.bias"
  "encoder.layers.4.linear1.weight"
  "encoder.layers.4.linear1.bias"
  "encoder.layers.4.linear2.weight"
  "encoder.layers.4.linear2.bias"
  "encoder.layers.4.norm1.weight"
  "encoder.layers.4.norm1.bias"
  "encoder.layers.4.norm2.weight"
  "encoder.layers.4.norm2.bias"
  "encoder.layers.5.self-attn.query.weight"
  "encoder.layers.5.self-attn.query.bias"
  "encoder.layers.5.self-attn.key.weight"
  "encoder.layers.5.self-attn.key.bias"
  "encoder.layers.5.self-attn.value.weight"
  "encoder.layers.5.self-attn.value.bias"
  "encoder.layers.5.self-attn.out.weight"
  "encoder.layers.5.self-attn.out.bias"
  "encoder.layers.5.linear1.weight"
  "encoder.layers.5.linear1.bias"
  "encoder.layers.5.linear2.weight"
  "encoder.layers.5.linear2.bias"
  "encoder.layers.5.norm1.weight"
  "encoder.layers.5.norm1.bias"
  "encoder.layers.5.norm2.weight"
  "encoder.layers.5.norm2.bias"
  "encoder.norm.weight"
  "encoder.norm.bias"
  "ctc-head.weight"
  "ctc-head.bias"
  "tok-emb.weight"
  "decoder.layers.0.self-attn.query.weight"
  "decoder.layers.0.self-attn.query.bias"
  "decoder.layers.0.self-attn.key.weight"
  "decoder.layers.0.self-attn.key.bias"
  "decoder.layers.0.self-attn.value.weight"
  "decoder.layers.0.self-attn.value.bias"
  "decoder.layers.0.self-attn.out.weight"
  "decoder.layers.0.self-attn.out.bias"
  "decoder.layers.0.multihead-attn.query.weight"
  "decoder.layers.0.multihead-attn.query.bias"
  "decoder.layers.0.multihead-attn.key.weight"
  "decoder.layers.0.multihead-attn.key.bias"
  "decoder.layers.0.multihead-attn.value.weight"
  "decoder.layers.0.multihead-attn.value.bias"
  "decoder.layers.0.multihead-attn.out.weight"
  "decoder.layers.0.multihead-attn.out.bias"
  "decoder.layers.0.linear1.weight"
  "decoder.layers.0.linear1.bias"
  "decoder.layers.0.linear2.weight"
  "decoder.layers.0.linear2.bias"
  "decoder.layers.0.norm1.weight"
  "decoder.layers.0.norm1.bias"
  "decoder.layers.0.norm2.weight"
  "decoder.layers.0.norm2.bias"
  "decoder.layers.0.norm3.weight"
  "decoder.layers.0.norm3.bias"
  "decoder.layers.1.self-attn.query.weight"
  "decoder.layers.1.self-attn.query.bias"
  "decoder.layers.1.self-attn.key.weight"
  "decoder.layers.1.self-attn.key.bias"
  "decoder.layers.1.self-attn.value.weight"
  "decoder.layers.1.self-attn.value.bias"
  "decoder.layers.1.self-attn.out.weight"
  "decoder.layers.1.self-attn.out.bias"
  "decoder.layers.1.multihead-attn.query.weight"
  "decoder.layers.1.multihead-attn.query.bias"
  "decoder.layers.1.multihead-attn.key.weight"
  "decoder.layers.1.multihead-attn.key.bias"
  "decoder.layers.1.multihead-attn.value.weight"
  "decoder.layers.1.multihead-attn.value.bias"
  "decoder.layers.1.multihead-attn.out.weight"
  "decoder.layers.1.multihead-attn.out.bias"
  "decoder.layers.1.linear1.weight"
  "decoder.layers.1.linear1.bias"
  "decoder.layers.1.linear2.weight"
  "decoder.layers.1.linear2.bias"
  "decoder.layers.1.norm1.weight"
  "decoder.layers.1.norm1.bias"
  "decoder.layers.1.norm2.weight"
  "decoder.layers.1.norm2.bias"
  "decoder.layers.1.norm3.weight"
  "decoder.layers.1.norm3.bias"
  "decoder.layers.2.self-attn.query.weight"
  "decoder.layers.2.self-attn.query.bias"
  "decoder.layers.2.self-attn.key.weight"
  "decoder.layers.2.self-attn.key.bias"
  "decoder.layers.2.self-attn.value.weight"
  "decoder.layers.2.self-attn.value.bias"
  "decoder.layers.2.self-attn.out.weight"
  "decoder.layers.2.self-attn.out.bias"
  "decoder.layers.2.multihead-attn.query.weight"
  "decoder.layers.2.multihead-attn.query.bias"
  "decoder.layers.2.multihead-attn.key.weight"
  "decoder.layers.2.multihead-attn.key.bias"
  "decoder.layers.2.multihead-attn.value.weight"
  "decoder.layers.2.multihead-attn.value.bias"
  "decoder.layers.2.multihead-attn.out.weight"
  "decoder.layers.2.multihead-attn.out.bias"
  "decoder.layers.2.linear1.weight"
  "decoder.layers.2.linear1.bias"
  "decoder.layers.2.linear2.weight"
  "decoder.layers.2.linear2.bias"
  "decoder.layers.2.norm1.weight"
  "decoder.layers.2.norm1.bias"
  "decoder.layers.2.norm2.weight"
  "decoder.layers.2.norm2.bias"
  "decoder.layers.2.norm3.weight"
  "decoder.layers.2.norm3.bias"
  "decoder.layers.3.self-attn.query.weight"
  "decoder.layers.3.self-attn.query.bias"
  "decoder.layers.3.self-attn.key.weight"
  "decoder.layers.3.self-attn.key.bias"
  "decoder.layers.3.self-attn.value.weight"
  "decoder.layers.3.self-attn.value.bias"
  "decoder.layers.3.self-attn.out.weight"
  "decoder.layers.3.self-attn.out.bias"
  "decoder.layers.3.multihead-attn.query.weight"
  "decoder.layers.3.multihead-attn.query.bias"
  "decoder.layers.3.multihead-attn.key.weight"
  "decoder.layers.3.multihead-attn.key.bias"
  "decoder.layers.3.multihead-attn.value.weight"
  "decoder.layers.3.multihead-attn.value.bias"
  "decoder.layers.3.multihead-attn.out.weight"
  "decoder.layers.3.multihead-attn.out.bias"
  "decoder.layers.3.linear1.weight"
  "decoder.layers.3.linear1.bias"
  "decoder.layers.3.linear2.weight"
  "decoder.layers.3.linear2.bias"
  "decoder.layers.3.norm1.weight"
  "decoder.layers.3.norm1.bias"
  "decoder.layers.3.norm2.weight"
  "decoder.layers.3.norm2.bias"
  "decoder.layers.3.norm3.weight"
  "decoder.layers.3.norm3.bias"
  "decoder.layers.4.self-attn.query.weight"
  "decoder.layers.4.self-attn.query.bias"
  "decoder.layers.4.self-attn.key.weight"
  "decoder.layers.4.self-attn.key.bias"
  "decoder.layers.4.self-attn.value.weight"
  "decoder.layers.4.self-attn.value.bias"
  "decoder.layers.4.self-attn.out.weight"
  "decoder.layers.4.self-attn.out.bias"
  "decoder.layers.4.multihead-attn.query.weight"
  "decoder.layers.4.multihead-attn.query.bias"
  "decoder.layers.4.multihead-attn.key.weight"
  "decoder.layers.4.multihead-attn.key.bias"
  "decoder.layers.4.multihead-attn.value.weight"
  "decoder.layers.4.multihead-attn.value.bias"
  "decoder.layers.4.multihead-attn.out.weight"
  "decoder.layers.4.multihead-attn.out.bias"
  "decoder.layers.4.linear1.weight"
  "decoder.layers.4.linear1.bias"
  "decoder.layers.4.linear2.weight"
  "decoder.layers.4.linear2.bias"
  "decoder.layers.4.norm1.weight"
  "decoder.layers.4.norm1.bias"
  "decoder.layers.4.norm2.weight"
  "decoder.layers.4.norm2.bias"
  "decoder.layers.4.norm3.weight"
  "decoder.layers.4.norm3.bias"
  "decoder.layers.5.self-attn.query.weight"
  "decoder.layers.5.self-attn.query.bias"
  "decoder.layers.5.self-attn.key.weight"
  "decoder.layers.5.self-attn.key.bias"
  "decoder.layers.5.self-attn.value.weight"
  "decoder.layers.5.self-attn.value.bias"
  "decoder.layers.5.self-attn.out.weight"
  "decoder.layers.5.self-attn.out.bias"
  "decoder.layers.5.multihead-attn.query.weight"
  "decoder.layers.5.multihead-attn.query.bias"
  "decoder.layers.5.multihead-attn.key.weight"
  "decoder.layers.5.multihead-attn.key.bias"
  "decoder.layers.5.multihead-attn.value.weight"
  "decoder.layers.5.multihead-attn.value.bias"
  "decoder.layers.5.multihead-attn.out.weight"
  "decoder.layers.5.multihead-attn.out.bias"
  "decoder.layers.5.linear1.weight"
  "decoder.layers.5.linear1.bias"
  "decoder.layers.5.linear2.weight"
  "decoder.layers.5.linear2.bias"
  "decoder.layers.5.norm1.weight"
  "decoder.layers.5.norm1.bias"
  "decoder.layers.5.norm2.weight"
  "decoder.layers.5.norm2.bias"
  "decoder.layers.5.norm3.weight"
  "decoder.layers.5.norm3.bias"
  "decoder.norm.weight"
  "decoder.norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("conv1.weight" (8 4 3) float32 (-0.0021612588316202164 0.15485791862010956 -0.2375926673412323 -0.21244730055332184) -0.48174335714429617 (0.20665432512760162 0.10793884843587875 -0.28571194410324097 -0.1872626543045044) 0.5531291433615383)
  ("conv1.bias" (8) float32 (0.14413982629776 0.060420095920562744 -0.22519084811210632 -0.16622476279735565) 0.0807049423456192 (0.27157092094421387 0.1945144683122635 -0.12586961686611176 -0.07265514135360718) 0.1370933285596166)
  ("conv2.weight" (8 8 3) float32 (-0.19444827735424042 -0.003668955760076642 -0.1537175178527832 -0.1574525386095047) -2.635386457113782 (0.06453710049390793 -0.004210789687931538 -0.04590796306729317 -0.12582820653915405) -0.5735978801668371)
  ("conv2.bias" (8) float32 (0.1411609947681427 -0.15195493400096893 0.08362261950969696 -0.06863746792078018) -0.11662479490041733 (-0.0984833762049675 0.03666989505290985 -0.10603372007608414 0.04703119397163391) 0.10063207214237604)
  ("dilations.0.weight" (8 8 3) float32 (0.04008607566356659 -0.15156003832817078 0.033986374735832214 0.08694243431091309) 1.8897747537121177 (0.10118629038333893 -0.1430073231458664 0.17131687700748444 -0.022194435819983482) -2.8553469502597313)
  ("dilations.0.bias" (8) float32 (-0.17104493081569672 -0.11044297367334366 0.18061266839504242 0.18667708337306976) 0.26381776481866837 (-0.18907605111598969 0.14396841824054718 0.10229869186878204 0.12082485854625702) -0.13694677821768206)
  ("dilations.1.weight" (8 8 3) float32 (0.1727970689535141 -0.11001277714967728 0.06445746123790741 0.08353438228368759) 0.30931178922764957 (0.13137340545654297 0.19333721697330475 0.01771213300526142 -0.19066184759140015) -0.6210721297361458)
  ("dilations.1.bias" (8) float32 (0.143293097615242 -0.15134811401367188 0.04692244902253151 0.02966287173330784) -0.09201624058187008 (-0.09553755819797516 0.07107511907815933 -0.1825753152370453 0.04649120941758156) -0.0450180126431173)
  ("dilations.2.weight" (8 8 3) float32 (-0.1294046938419342 -0.022072695195674896 0.0262562558054924 0.17390243709087372) 1.0861843743405188 (0.053651683032512665 0.14361022412776947 -0.0874442607164383 0.09410485625267029) -1.036352369670053)
  ("dilations.2.bias" (8) float32 (-0.18095356225967407 -0.012960968539118767 0.06808584928512573 0.06121570244431496) 0.6295345481485128 (0.17081274092197418 0.2005840390920639 0.18570338189601898 0.13704736530780792) -0.05001856481884384)
  ("dilations.3.weight" (8 8 3) float32 (0.14351195096969604 -0.026338089257478714 -0.15840990841388702 -0.07577642798423767) -0.7502085348241962 (-0.08185308426618576 0.12676921486854553 -0.08094174414873123 -0.04754027724266052) 1.571698759561342)
  ("dilations.3.bias" (8) float32 (0.0043442100286483765 -0.18731768429279327 -0.002038173610344529 -0.020574845373630524) 0.0468383168336004 (-0.01833777129650116 -0.04080527648329735 0.16092684864997864 0.15064100921154022) 0.1928503834765105)
  ("encoder.layers.0.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.0.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.0.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.0.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.1.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.1.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.1.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.2.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.2.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.2.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.2.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.2.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.2.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.2.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.2.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.2.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.2.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.2.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.3.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.3.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.3.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.3.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.3.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.3.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.3.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.3.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.3.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.3.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.3.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.4.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.4.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.4.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.4.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.4.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.4.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.4.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.4.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.4.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.4.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.4.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.query.weight" (8 8) float32 (0.11787120997905731 0.012993878684937954 -0.10423725843429565 -0.26255732774734497) -0.5534120565280318 (0.17123833298683167 0.10102391242980957 0.2729407846927643 -0.3761177659034729) 0.9816094531316834)
  ("encoder.layers.5.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.key.weight" (8 8) float32 (-0.35974037647247314 0.1944786012172699 0.1559758335351944 -0.403033584356308) 1.876471446827054 (-0.059853214770555496 0.009349515661597252 0.22254562377929688 0.35045045614242554) 1.1690809181564075)
  ("encoder.layers.5.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.value.weight" (8 8) float32 (0.2932381331920624 0.19061046838760376 -0.19875013828277588 -0.30923500657081604) 1.3605821803212166 (0.14487069845199585 0.2284436821937561 0.20532265305519104 -0.16197702288627625) -0.19731086401775455)
  ("encoder.layers.5.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.self-attn.out.weight" (8 8) float32 (-0.23962336778640747 0.16423501074314117 -0.27732113003730774 -0.3009875416755676) -5.34147445729468 (0.14673876762390137 -0.25797930359840393 0.05700234696269035 -0.0040635461919009686) -1.2371955274472624)
  ("encoder.layers.5.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.linear1.weight" (32 8) float32 (-0.2794330418109894 0.28297874331474304 -0.20160873234272003 0.22603628039360046) -1.8116091783740558 (0.0005018846713937819 -0.305542528629303 -0.2500666081905365 0.3270151913166046) -1.629842842114454)
  ("encoder.layers.5.linear1.bias" (32) float32 (0.2643938362598419 0.19594036042690277 0.24492718279361725 0.13610494136810303) 1.0723053153196815 (-0.25318610668182373 -0.23287217319011688 0.16577047109603882 0.26883378624916077) 0.5833860695466029)
  ("encoder.layers.5.linear2.weight" (8 32) float32 (0.014390872791409492 -0.08879227936267853 0.08536093682050705 0.03083081915974617) 0.8755426968855318 (-0.16702087223529816 0.11984091252088547 -0.017872560769319534 -0.15281634032726288) -1.33020019142974)
  ("encoder.layers.5.linear2.bias" (8) float32 (0.13986104726791382 -0.095118947327137 0.0625867173075676 0.17531166970729828) 0.5455279210582376 (0.008183442987501621 0.05085929483175278 0.07023845613002777 0.13360624015331268) 0.06611028632095149)
  ("encoder.layers.5.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.5.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.layers.5.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.layers.5.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("encoder.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("encoder.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("ctc-head.weight" (6 8) float32 (-0.10847823321819305 -0.19895119965076447 -0.027667973190546036 0.2764967978000641) -0.37122341617941856 (-0.120916947722435 -0.16292618215084076 -0.2485564798116684 -0.1700362265110016) 0.1221765080821857)
  ("ctc-head.bias" (6) float32 (-0.27689066529273987 -0.20407605171203613 -0.322072297334671 -0.07125965505838394) -1.0005350038409233 (-0.322072297334671 -0.07125965505838394 0.14215503633022308 -0.26839137077331543) -0.3516287505757037)
  ("tok-emb.weight" (7 8) float32 (-0.7246384620666504 -0.6542842388153076 0.19871975481510162 -2.0766913890838623) -14.158740490674973 (-0.8003721833229065 -0.09728334099054337 -1.532461166381836 -0.3812311887741089) 10.589091689015904)
  ("decoder.layers.0.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.0.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.0.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.0.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.0.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.0.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.0.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.0.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.0.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.0.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.1.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.1.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.1.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.1.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.1.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.1.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.1.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.1.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.1.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.2.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.2.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.2.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.2.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.2.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.2.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.2.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.2.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.2.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.2.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.2.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.2.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.2.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.2.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.2.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.2.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.3.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.3.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.3.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.3.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.3.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.3.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.3.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.3.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.3.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.3.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.3.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.3.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.3.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.3.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.3.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.3.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.4.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.4.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.4.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.4.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.4.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.4.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.4.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.4.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.4.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.4.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.4.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.4.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.4.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.4.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.4.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.4.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.query.weight" (8 8) float32 (0.3127368688583374 -0.015247931703925133 -0.028835635632276535 0.16859811544418335) -0.06476976163685322 (-0.18036769330501556 -0.0707792267203331 0.15723054111003876 -0.055279653519392014) -0.4271791255685641)
  ("decoder.layers.5.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.key.weight" (8 8) float32 (0.2520136535167694 -0.3531154692173004 -0.21244975924491882 0.3301027715206146) -1.2117322199046612 (-0.378455251455307 -0.2981279194355011 -0.10986529290676117 0.25214630365371704) 1.2411451154021658)
  ("decoder.layers.5.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.value.weight" (8 8) float32 (-0.17865408957004547 -0.01681787520647049 -0.00611113803461194 -0.2830512523651123) 1.0295431450940669 (0.25072431564331055 -0.25571003556251526 0.3164742887020111 0.13492204248905182) 1.7456902190482428)
  ("decoder.layers.5.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.self-attn.out.weight" (8 8) float32 (0.23074105381965637 -0.14784465730190277 -0.18476806581020355 -0.10210119932889938) -0.5241287872195244 (0.046055082231760025 -0.12487470358610153 0.2628491222858429 0.22212687134742737) 0.9112983407277886)
  ("decoder.layers.5.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.query.weight" (8 8) float32 (-0.14599192142486572 -0.14135579764842987 0.20984752476215363 -0.08394117653369904) -2.16036932868883 (-0.038597073405981064 -0.27969425916671753 -0.3267080783843994 0.4168693721294403) -1.6989147736184862)
  ("decoder.layers.5.multihead-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.key.weight" (8 8) float32 (-0.11641798168420792 -0.0585298016667366 -0.2653762400150299 -0.2146703004837036) -0.9896590691059828 (0.08597776293754578 0.3668224513530731 -0.28675034642219543 0.23118895292282104) -0.561614346922674)
  ("decoder.layers.5.multihead-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.value.weight" (8 8) float32 (-0.0495910719037056 0.13823382556438446 0.3377803862094879 0.11757171899080276) -3.048465275671333 (0.12597954273223877 -0.01479001808911562 0.23808594048023224 0.28772836923599243) 0.3175224259168482)
  ("decoder.layers.5.multihead-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.multihead-attn.out.weight" (8 8) float32 (0.08874773234128952 0.28086721897125244 -0.3274948000907898 0.25890544056892395) 0.6107530649751425 (-0.30145183205604553 -0.1607174426317215 0.32469168305397034 -0.07767192274332047) 1.013490937621462)
  ("decoder.layers.5.multihead-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.linear1.weight" (32 8) float32 (0.09379970282316208 0.010682877153158188 -0.3043496012687683 0.14076878130435944) -1.9906331338570453 (-0.17400915920734406 -0.07104554772377014 -0.02993926592171192 -0.17683418095111847) -0.16591610387730782)
  ("decoder.layers.5.linear1.bias" (32) float32 (-0.08488257229328156 -0.0101908128708601 0.15859028697013855 0.3270944654941559) 0.016666467767208815 (0.15266111493110657 0.266974538564682 0.022761574015021324 0.1801193207502365) -0.5020753093805987)
  ("decoder.layers.5.linear2.weight" (8 32) float32 (-0.06692544370889664 0.03511302173137665 0.051653869450092316 -0.081650011241436) 2.00956498443702 (0.059902407228946686 -0.10158555954694748 -0.0166437067091465 -0.030552946031093597) -1.6414339661798034)
  ("decoder.layers.5.linear2.bias" (8) float32 (0.1612975299358368 -0.06375281512737274 0.17130906879901886 -0.10842247307300568) -0.036706991493701935 (-0.07284283638000488 -0.13296136260032654 0.13023144006729126 -0.12156554311513901) 0.20619241143287753)
  ("decoder.layers.5.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.5.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.5.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.layers.5.norm3.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.layers.5.norm3.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("decoder.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("decoder.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (6 8) float32 (0.14634746313095093 -0.12991765141487122 0.35231924057006836 0.0498710572719574) -1.237275634193793 (-0.21241867542266846 -0.039104435592889786 0.048340748995542526 -0.20575636625289917) -1.1738510914553593)
  ("head.bias" (6) float32 (0.19258922338485718 -0.2486850768327713 0.08683498203754425 0.037812843918800354) -0.1487087905406952 (0.08683498203754425 0.037812843918800354 0.12972261011600494 -0.3469833731651306) -0.19856485042969999))
 (frozen)
 (evaluating))
(torch/scribblings/examples/08-diffusion (DDPM (let () (local-require (only-in torch/vision/diffusion UNet)) (UNet #:base 32 #:mults (quote (1)) #:blocks 1 #:attention (quote ()) #:classes 2)))
 (next-draw -0.039282649755477905 -0.7694669365882874)
 (hparams)
 (descendants
  "net"
  "net.time"
  "net.time.fc1"
  "net.time.fc2"
  "net.classes"
  "net.in-conv"
  "net.downs"
  "net.downs.0"
  "net.downs.0.res"
  "net.downs.0.res.norm1"
  "net.downs.0.res.conv1"
  "net.downs.0.res.emb"
  "net.downs.0.res.norm2"
  "net.downs.0.res.drop"
  "net.downs.0.res.conv2"
  "net.mid1"
  "net.mid1.norm1"
  "net.mid1.conv1"
  "net.mid1.emb"
  "net.mid1.norm2"
  "net.mid1.drop"
  "net.mid1.conv2"
  "net.mid-attn"
  "net.mid-attn.norm"
  "net.mid-attn.q"
  "net.mid-attn.k"
  "net.mid-attn.v"
  "net.mid-attn.proj"
  "net.mid2"
  "net.mid2.norm1"
  "net.mid2.conv1"
  "net.mid2.emb"
  "net.mid2.norm2"
  "net.mid2.drop"
  "net.mid2.conv2"
  "net.ups"
  "net.ups.0"
  "net.ups.0.res"
  "net.ups.0.res.norm1"
  "net.ups.0.res.conv1"
  "net.ups.0.res.emb"
  "net.ups.0.res.norm2"
  "net.ups.0.res.drop"
  "net.ups.0.res.conv2"
  "net.ups.0.res.skip"
  "net.ups.1"
  "net.ups.1.res"
  "net.ups.1.res.norm1"
  "net.ups.1.res.conv1"
  "net.ups.1.res.emb"
  "net.ups.1.res.norm2"
  "net.ups.1.res.drop"
  "net.ups.1.res.conv2"
  "net.ups.1.res.skip"
  "net.out-norm"
  "net.out-conv")
 (parameters
  "net.time.fc1.weight"
  "net.time.fc1.bias"
  "net.time.fc2.weight"
  "net.time.fc2.bias"
  "net.classes.weight"
  "net.in-conv.weight"
  "net.in-conv.bias"
  "net.downs.0.res.norm1.weight"
  "net.downs.0.res.norm1.bias"
  "net.downs.0.res.conv1.weight"
  "net.downs.0.res.conv1.bias"
  "net.downs.0.res.emb.weight"
  "net.downs.0.res.emb.bias"
  "net.downs.0.res.norm2.weight"
  "net.downs.0.res.norm2.bias"
  "net.downs.0.res.conv2.weight"
  "net.downs.0.res.conv2.bias"
  "net.mid1.norm1.weight"
  "net.mid1.norm1.bias"
  "net.mid1.conv1.weight"
  "net.mid1.conv1.bias"
  "net.mid1.emb.weight"
  "net.mid1.emb.bias"
  "net.mid1.norm2.weight"
  "net.mid1.norm2.bias"
  "net.mid1.conv2.weight"
  "net.mid1.conv2.bias"
  "net.mid-attn.norm.weight"
  "net.mid-attn.norm.bias"
  "net.mid-attn.q.weight"
  "net.mid-attn.q.bias"
  "net.mid-attn.k.weight"
  "net.mid-attn.k.bias"
  "net.mid-attn.v.weight"
  "net.mid-attn.v.bias"
  "net.mid-attn.proj.weight"
  "net.mid-attn.proj.bias"
  "net.mid2.norm1.weight"
  "net.mid2.norm1.bias"
  "net.mid2.conv1.weight"
  "net.mid2.conv1.bias"
  "net.mid2.emb.weight"
  "net.mid2.emb.bias"
  "net.mid2.norm2.weight"
  "net.mid2.norm2.bias"
  "net.mid2.conv2.weight"
  "net.mid2.conv2.bias"
  "net.ups.0.res.norm1.weight"
  "net.ups.0.res.norm1.bias"
  "net.ups.0.res.conv1.weight"
  "net.ups.0.res.conv1.bias"
  "net.ups.0.res.emb.weight"
  "net.ups.0.res.emb.bias"
  "net.ups.0.res.norm2.weight"
  "net.ups.0.res.norm2.bias"
  "net.ups.0.res.conv2.weight"
  "net.ups.0.res.conv2.bias"
  "net.ups.0.res.skip.weight"
  "net.ups.0.res.skip.bias"
  "net.ups.1.res.norm1.weight"
  "net.ups.1.res.norm1.bias"
  "net.ups.1.res.conv1.weight"
  "net.ups.1.res.conv1.bias"
  "net.ups.1.res.emb.weight"
  "net.ups.1.res.emb.bias"
  "net.ups.1.res.norm2.weight"
  "net.ups.1.res.norm2.bias"
  "net.ups.1.res.conv2.weight"
  "net.ups.1.res.conv2.bias"
  "net.ups.1.res.skip.weight"
  "net.ups.1.res.skip.bias"
  "net.out-norm.weight"
  "net.out-norm.bias"
  "net.out-conv.weight"
  "net.out-conv.bias")
 (state
  ("net.time.fc1.weight" (128 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -6.865719798654027 (0.11191440373659134 0.07685237377882004 0.0421779528260231 -0.15429459512233734) 8.666314309004512)
  ("net.time.fc1.bias" (128) float32 (0.12859584391117096 -0.01870925910770893 -0.0741821825504303 0.09229685366153717) -0.4533325292286463 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.09698302308762763)
  ("net.time.fc2.weight" (128 128) float32 (0.03898748755455017 0.07031659036874771 0.08434776961803436 0.07609569281339645) 9.88813043792743 (0.054044924676418304 -0.05908402055501938 -0.03199472650885582 -0.05443010479211807) 3.12368719956673)
  ("net.time.fc2.bias" (128) float32 (0.06968477368354797 -0.07394431531429291 -0.001893689506687224 0.06866707652807236) 0.6116934397723526 (0.08616866916418076 0.008451759815216064 0.005755109712481499 -0.05023972690105438) -0.4346618794013456)
  ("net.classes.weight" (3 128) float32 (0.5679543614387512 -0.6024141907691956 -1.6467063426971436 1.193153977394104) -22.002911639690865 (0.8084176778793335 1.481040596961975 -0.7773662805557251 -0.16093645989894867) -20.077879936176082)
  ("net.in-conv.weight" (32 3 3 3) float32 (0.18103143572807312 0.16544197499752045 -0.022657038643956184 -0.07587654888629913) -3.631257092314627 (-0.07396572828292847 -0.08017551153898239 0.054253432899713516 -0.06540502607822418) -1.3104990157716072)
  ("net.in-conv.bias" (32) float32 (0.13688330352306366 0.00991761963814497 -0.183308407664299 -0.04815152287483215) -0.9331455705687404 (0.02797975204885006 0.15438437461853027 -0.17254385352134705 -0.14911234378814697) -0.38548954179689754)
  ("net.downs.0.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.downs.0.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.downs.0.res.conv1.weight" (32 32 3 3) float32 (0.05019005388021469 -0.02882893569767475 -0.021023403853178024 0.043418679386377335) 5.710489886575488 (0.039912622421979904 0.01380644366145134 -0.03431375324726105 0.048414893448352814) -3.636206171293068)
  ("net.downs.0.res.conv1.bias" (32) float32 (0.05446438491344452 -0.005272001959383488 -0.05716831609606743 0.057603202760219574) -0.06120099581312388 (-0.024008095264434814 -0.03983249515295029 0.011637194082140923 0.0029800771735608578) 0.15029255673064087)
  ("net.downs.0.res.emb.weight" (32 128) float32 (0.003973742015659809 0.01933329552412033 -0.003455936210229993 -0.03729056194424629) -2.500512747274115 (-0.047268468886613846 -0.0024922906886786222 0.04980352893471718 0.030466333031654358) -1.89567064439627)
  ("net.downs.0.res.emb.bias" (32) float32 (0.08426505327224731 -0.008397211320698261 -0.057881392538547516 0.0840386152267456) 0.10274875641334802 (-0.03801702708005905 0.06724619120359421 0.08116299659013748 -0.0693216398358345) -0.07726253668724029)
  ("net.downs.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.downs.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.downs.0.res.conv2.weight" (32 32 3 3) float32 (0.043900277465581894 0.02767237089574337 -0.01338618341833353 0.05752110481262207) 0.38492942491757276 (0.0014415837358683348 0.03282783553004265 -0.022581500932574272 0.024517446756362915) -1.0434558417203048)
  ("net.downs.0.res.conv2.bias" (32) float32 (0.05807404965162277 0.009958310052752495 0.004546570125967264 -0.05252457037568092) -0.030135466731735505 (-0.011766290292143822 0.051382966339588165 -0.024300657212734222 0.03007429838180542) 0.23225928909946486)
  ("net.mid1.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid1.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid1.conv1.weight" (32 32 3 3) float32 (-0.021852480247616768 -0.02908306010067463 -0.01800236664712429 -0.0367891825735569) -2.035666807317739 (0.028360649943351746 0.002274581231176853 -0.008212481625378132 -0.01733161322772503) 2.353365655467777)
  ("net.mid1.conv1.bias" (32) float32 (0.023774581030011177 -0.03059259243309498 -0.04768191650509834 0.002641869941726327) 0.09502837061882019 (0.03300468996167183 -0.058494776487350464 -0.05363200604915619 -0.014077847823500633) -0.0385800601900333)
  ("net.mid1.emb.weight" (32 128) float32 (0.06293568760156631 -0.002377893542870879 -0.04209053888916969 -0.009817834012210369) -2.997210480967624 (0.06531529873609543 -0.06316514313220978 0.08215165883302689 0.00912510883063078) 0.01857496443939377)
  ("net.mid1.emb.bias" (32) float32 (0.03459805250167847 0.059090755879879 -0.05966518446803093 0.039402950555086136) -0.46460460301022977 (-0.013862519524991512 0.06255783885717392 -0.07067231088876724 -0.06223204359412193) -0.17618212721502727)
  ("net.mid1.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid1.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid1.conv2.weight" (32 32 3 3) float32 (-0.04727765917778015 -0.005283781792968512 0.050746772438287735 -0.0015335482312366366) -0.8214329858064957 (-0.05219981446862221 0.04370221495628357 0.04418604075908661 0.01009309571236372) 2.4015313461458048)
  ("net.mid1.conv2.bias" (32) float32 (-0.010224762372672558 -0.05545685812830925 -0.019225621595978737 0.05329509824514389) 0.09589357901131734 (0.018140489235520363 -0.029426725581288338 -0.03822365775704384 0.005631261505186558) -0.09672760869669371)
  ("net.mid-attn.norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid-attn.norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid-attn.q.weight" (32 32) float32 (-0.06453298032283783 0.16213510930538177 -0.11587317287921906 -0.037397950887680054) -1.1950897313654423 (-0.1258358359336853 -0.1477944552898407 -0.17067237198352814 0.016774509102106094) 1.8007325234567002)
  ("net.mid-attn.q.bias" (32) float32 (0.15969720482826233 0.025368230417370796 -0.02948816865682602 -0.1306864619255066) 0.8301503059919924 (0.07358812540769577 -0.11870337277650833 -0.13257716596126556 0.11639231443405151) 0.7876369024322688)
  ("net.mid-attn.k.weight" (32 32) float32 (0.04912356287240982 0.1213265061378479 -0.09522930532693863 0.018947558477520943) -3.5038270839722827 (-0.09429901838302612 -0.047717418521642685 0.0037890016101300716 -0.09000246226787567) 0.4461430690077054)
  ("net.mid-attn.k.bias" (32) float32 (0.010589121840894222 -0.10373713076114655 -0.06802351772785187 0.1508243978023529) -0.5241572283266578 (-0.08635345101356506 -0.022125810384750366 -0.044334542006254196 -0.02005450241267681) -0.08168456207893993)
  ("net.mid-attn.v.weight" (32 32) float32 (-0.04306189715862274 0.05464897304773331 -0.1723487824201584 0.11307470500469208) -1.1093923681146407 (0.09033487737178802 0.03298298642039299 -0.04857226088643074 -0.03611365333199501) -1.2569928215262258)
  ("net.mid-attn.v.bias" (32) float32 (-0.03619430214166641 0.05263153091073036 0.1695759892463684 0.09136296808719635) 0.2603832249296829 (0.06019406393170357 -0.11776825785636902 -0.14225074648857117 0.011379269883036613) -0.04408598217150872)
  ("net.mid-attn.proj.weight" (32 32) float32 (0.07165899872779846 0.0961383730173111 -0.17068636417388916 0.05032304301857948) -3.291653538006358 (-0.04148145392537117 -0.10238230228424072 -0.033568911254405975 -0.08475349843502045) 3.740066988211639)
  ("net.mid-attn.proj.bias" (32) float32 (0.090100958943367 0.11188790947198868 -0.054135583341121674 0.05534675717353821) 0.27508358284831047 (-0.02278144657611847 0.15612800419330597 0.015380902215838432 0.08373811841011047) 0.16487130266992323)
  ("net.mid2.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid2.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid2.conv1.weight" (32 32 3 3) float32 (0.0500267930328846 0.05685102194547653 0.04803905636072159 -0.02978350594639778) 1.7919735429422872 (-0.009400341659784317 -0.05486294627189636 0.01964029110968113 -0.022544411942362785) -3.894115967757477)
  ("net.mid2.conv1.bias" (32) float32 (0.04939194768667221 -0.03773857653141022 -0.03339986130595207 -0.02428753674030304) -0.24130681494716555 (-0.057385630905628204 -0.05869312584400177 -0.03637729585170746 -0.0074009583331644535) 0.23618056978530974)
  ("net.mid2.emb.weight" (32 128) float32 (0.001620209077373147 -0.011674466542899609 -0.031693026423454285 -0.07600865513086319) 1.0872920515548685 (0.020915057510137558 0.04596196860074997 -0.0610230527818203 0.05898143723607063) -2.1847107443253444)
  ("net.mid2.emb.bias" (32) float32 (-0.00511835515499115 0.07442919164896011 -0.0009661111398600042 0.021382560953497887) -0.3016847776598297 (-0.02054300531744957 -0.0054432968609035015 0.05941956490278244 -0.0827626883983612) 0.11164813535785775)
  ("net.mid2.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid2.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid2.conv2.weight" (32 32 3 3) float32 (0.046207696199417114 -0.05580964311957359 -0.04297636076807976 -0.03873733803629875) 4.7814909280914435 (0.03523990884423256 0.009098696522414684 0.05532776191830635 0.05388074740767479) -0.9911705558919475)
  ("net.mid2.conv2.bias" (32) float32 (0.010521279647946358 0.011007716879248619 -0.04202079400420189 -0.055469200015068054) 0.14632655016612262 (-0.05827353894710541 -0.05845040827989578 0.02761487476527691 0.006626531481742859) 0.10079954042386319)
  ("net.ups.0.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.ups.0.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.0.res.conv1.weight" (32 64 3 3) float32 (-0.018162881955504417 -0.029118245467543602 0.04100167006254196 -0.013346712104976177) -1.024265503811307 (0.026613499969244003 0.040659308433532715 -0.018173938617110252 -0.013051420450210571) 4.259591599182798)
  ("net.ups.0.res.conv1.bias" (32) float32 (0.01981430873274803 0.00669559370726347 5.922218406340107e-5 0.021151190623641014) 0.01864186565944692 (-0.04025309532880783 0.030976122245192528 -0.01850983500480652 0.03471842035651207) 0.05762437988420724)
  ("net.ups.0.res.emb.weight" (32 128) float32 (0.020017897710204124 -0.043803587555885315 0.010487895458936691 0.01928192935883999) -0.007219762612294289 (-0.01901411823928356 0.0370781309902668 0.08272939175367355 -0.0384204238653183) -1.0616032216188098)
  ("net.ups.0.res.emb.bias" (32) float32 (-0.07879213988780975 0.012962421402335167 -0.06617490202188492 0.06898006051778793) -0.42648301331792027 (-0.07198823988437653 -0.002114328322932124 0.001005128608085215 -0.04957842081785202) -0.3257002155453326)
  ("net.ups.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.ups.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.0.res.conv2.weight" (32 32 3 3) float32 (0.05580023676156998 0.05648345127701759 0.03514843434095383 0.01045543234795332) 1.8210041046077095 (-0.01391651015728712 0.023854274302721024 -0.023181715980172157 0.008906647562980652) 4.86068666244702)
  ("net.ups.0.res.conv2.bias" (32) float32 (-0.007375754881650209 0.012864096090197563 -0.046587638556957245 0.013524221256375313) 0.06819476361124543 (0.04875783994793892 -0.02314876951277256 0.016860544681549072 -0.01980002038180828) -0.10271788132924764)
  ("net.ups.0.res.skip.weight" (32 64 1 1) float32 (-0.07154105603694916 0.017115384340286255 -0.034226253628730774 0.006593480706214905) 4.986636936664581 (-0.11175212264060974 -0.064359650015831 0.10816672444343567 -0.020411044359207153) -4.715310876921394)
  ("net.ups.0.res.skip.bias" (32) float32 (0.08012989163398743 -0.10977433621883392 0.011515215039253235 -0.08765795826911926) -0.4085035026073456 (-0.056908994913101196 -0.030057474970817566 -0.11362333595752716 0.054522693157196045) 0.5208782382807806)
  ("net.ups.1.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.ups.1.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.1.res.conv1.weight" (32 64 3 3) float32 (0.0017137875547632575 -0.029164722189307213 0.02960059605538845 -0.0011485815048217773) -1.451380475422411 (-0.007046799175441265 0.02061614952981472 0.01954481564462185 -0.01547172199934721) 0.4993743677598856)
  ("net.ups.1.res.conv1.bias" (32) float32 (0.032729193568229675 0.030844341963529587 0.021963026374578476 0.004177535884082317) 0.222609827760607 (-0.021673282608389854 0.023126622661948204 0.03514006361365318 0.030259644612669945) 0.11409084047230278)
  ("net.ups.1.res.emb.weight" (32 128) float32 (0.022247983142733574 -0.029502276331186295 0.027498362585902214 -0.06344570219516754) 5.580524316419542 (-0.06564754992723465 0.08497098833322525 0.028692109510302544 0.0542122907936573) -3.05491795606751)
  ("net.ups.1.res.emb.bias" (32) float32 (-0.0037978736218065023 -0.0019714294467121363 0.03567768633365631 0.057336971163749695) 0.00871548627037555 (-0.015358153730630875 0.07753539830446243 0.009637024253606796 -0.0005731339333578944) -0.184364746058018)
  ("net.ups.1.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.ups.1.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.1.res.conv2.weight" (32 32 3 3) float32 (-0.030518168583512306 -0.03879315406084061 -0.016433997079730034 0.010223062708973885) -0.19096976691798773 (-0.014993572607636452 -0.03276077285408974 -0.019736744463443756 0.007244572509080172) 0.08212221140920772)
  ("net.ups.1.res.conv2.bias" (32) float32 (-0.04604111239314079 0.002379786688834429 -0.03227926790714264 -0.04405546933412552) 0.12686339162974036 (0.017182104289531708 -0.002523247618228197 -0.032193057239055634 -0.003551321569830179) 0.1762297126018313)
  ("net.ups.1.res.skip.weight" (32 64 1 1) float32 (-0.0751747190952301 -0.07267780601978302 -0.05391944944858551 0.023857608437538147) 3.1633726209402084 (0.07592204213142395 0.07512427866458893 0.09620159864425659 -0.009379267692565918) -4.454359163593665)
  ("net.ups.1.res.skip.bias" (32) float32 (0.06962427496910095 -0.05553482472896576 0.005054637789726257 0.11689870059490204) 0.09631821513175964 (-0.11813654005527496 0.05405960977077484 -0.03868567943572998 0.012734979391098022) -0.1912881253044335)
  ("net.out-norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.out-norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.out-conv.weight" (3 32 3 3) float32 (-0.05626297369599342 0.011381552554666996 -0.05021192133426666 -0.003086617449298501) 0.9977529791322013 (-0.01032128557562828 0.003514738054946065 -0.012528881430625916 0.019641730934381485) -0.44954460865088164)
  ("net.out-conv.bias" (3) float32 (-0.04700000211596489 0.016769543290138245 0.05087151378393173) 0.020641054958105087 (-0.04700000211596489 0.016769543290138245 0.05087151378393173) -0.059109398739495146))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:lr" "lr")
  ("keyword" "#:average?" "average?"))
 (init-dropped
  "net")
 (hyper-parameters
  ("average?" #t)
  ("lr" 0.0002))
 (callbacks
  ("EMAWeightAveraging"
   "latest_update_step"))
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/loss"))
(torch/scribblings/examples/08-diffusion (DDPM (let () (local-require (only-in torch/vision/diffusion UNet)) (UNet #:base 32 #:mults (quote (1)) #:blocks 1 #:attention (quote ()))) #:lr 0.001 #:average? #f)
 (next-draw -0.6409315466880798 1.6647461652755737)
 (hparams)
 (descendants
  "net"
  "net.time"
  "net.time.fc1"
  "net.time.fc2"
  "net.in-conv"
  "net.downs"
  "net.downs.0"
  "net.downs.0.res"
  "net.downs.0.res.norm1"
  "net.downs.0.res.conv1"
  "net.downs.0.res.emb"
  "net.downs.0.res.norm2"
  "net.downs.0.res.drop"
  "net.downs.0.res.conv2"
  "net.mid1"
  "net.mid1.norm1"
  "net.mid1.conv1"
  "net.mid1.emb"
  "net.mid1.norm2"
  "net.mid1.drop"
  "net.mid1.conv2"
  "net.mid-attn"
  "net.mid-attn.norm"
  "net.mid-attn.q"
  "net.mid-attn.k"
  "net.mid-attn.v"
  "net.mid-attn.proj"
  "net.mid2"
  "net.mid2.norm1"
  "net.mid2.conv1"
  "net.mid2.emb"
  "net.mid2.norm2"
  "net.mid2.drop"
  "net.mid2.conv2"
  "net.ups"
  "net.ups.0"
  "net.ups.0.res"
  "net.ups.0.res.norm1"
  "net.ups.0.res.conv1"
  "net.ups.0.res.emb"
  "net.ups.0.res.norm2"
  "net.ups.0.res.drop"
  "net.ups.0.res.conv2"
  "net.ups.0.res.skip"
  "net.ups.1"
  "net.ups.1.res"
  "net.ups.1.res.norm1"
  "net.ups.1.res.conv1"
  "net.ups.1.res.emb"
  "net.ups.1.res.norm2"
  "net.ups.1.res.drop"
  "net.ups.1.res.conv2"
  "net.ups.1.res.skip"
  "net.out-norm"
  "net.out-conv")
 (parameters
  "net.time.fc1.weight"
  "net.time.fc1.bias"
  "net.time.fc2.weight"
  "net.time.fc2.bias"
  "net.in-conv.weight"
  "net.in-conv.bias"
  "net.downs.0.res.norm1.weight"
  "net.downs.0.res.norm1.bias"
  "net.downs.0.res.conv1.weight"
  "net.downs.0.res.conv1.bias"
  "net.downs.0.res.emb.weight"
  "net.downs.0.res.emb.bias"
  "net.downs.0.res.norm2.weight"
  "net.downs.0.res.norm2.bias"
  "net.downs.0.res.conv2.weight"
  "net.downs.0.res.conv2.bias"
  "net.mid1.norm1.weight"
  "net.mid1.norm1.bias"
  "net.mid1.conv1.weight"
  "net.mid1.conv1.bias"
  "net.mid1.emb.weight"
  "net.mid1.emb.bias"
  "net.mid1.norm2.weight"
  "net.mid1.norm2.bias"
  "net.mid1.conv2.weight"
  "net.mid1.conv2.bias"
  "net.mid-attn.norm.weight"
  "net.mid-attn.norm.bias"
  "net.mid-attn.q.weight"
  "net.mid-attn.q.bias"
  "net.mid-attn.k.weight"
  "net.mid-attn.k.bias"
  "net.mid-attn.v.weight"
  "net.mid-attn.v.bias"
  "net.mid-attn.proj.weight"
  "net.mid-attn.proj.bias"
  "net.mid2.norm1.weight"
  "net.mid2.norm1.bias"
  "net.mid2.conv1.weight"
  "net.mid2.conv1.bias"
  "net.mid2.emb.weight"
  "net.mid2.emb.bias"
  "net.mid2.norm2.weight"
  "net.mid2.norm2.bias"
  "net.mid2.conv2.weight"
  "net.mid2.conv2.bias"
  "net.ups.0.res.norm1.weight"
  "net.ups.0.res.norm1.bias"
  "net.ups.0.res.conv1.weight"
  "net.ups.0.res.conv1.bias"
  "net.ups.0.res.emb.weight"
  "net.ups.0.res.emb.bias"
  "net.ups.0.res.norm2.weight"
  "net.ups.0.res.norm2.bias"
  "net.ups.0.res.conv2.weight"
  "net.ups.0.res.conv2.bias"
  "net.ups.0.res.skip.weight"
  "net.ups.0.res.skip.bias"
  "net.ups.1.res.norm1.weight"
  "net.ups.1.res.norm1.bias"
  "net.ups.1.res.conv1.weight"
  "net.ups.1.res.conv1.bias"
  "net.ups.1.res.emb.weight"
  "net.ups.1.res.emb.bias"
  "net.ups.1.res.norm2.weight"
  "net.ups.1.res.norm2.bias"
  "net.ups.1.res.conv2.weight"
  "net.ups.1.res.conv2.bias"
  "net.ups.1.res.skip.weight"
  "net.ups.1.res.skip.bias"
  "net.out-norm.weight"
  "net.out-norm.bias"
  "net.out-conv.weight"
  "net.out-conv.bias")
 (state
  ("net.time.fc1.weight" (128 32) float32 (-0.0013234952930361032 0.094830721616745 -0.1454951912164688 -0.13009686768054962) -6.865719798654027 (0.11191440373659134 0.07685237377882004 0.0421779528260231 -0.15429459512233734) 8.666314309004512)
  ("net.time.fc1.bias" (128) float32 (0.12859584391117096 -0.01870925910770893 -0.0741821825504303 0.09229685366153717) -0.4533325292286463 (-0.09589040279388428 0.16181549429893494 -0.12151524424552917 -0.08988135308027267) 0.09698302308762763)
  ("net.time.fc2.weight" (128 128) float32 (0.03898748755455017 0.07031659036874771 0.08434776961803436 0.07609569281339645) 9.88813043792743 (0.054044924676418304 -0.05908402055501938 -0.03199472650885582 -0.05443010479211807) 3.12368719956673)
  ("net.time.fc2.bias" (128) float32 (0.06968477368354797 -0.07394431531429291 -0.001893689506687224 0.06866707652807236) 0.6116934397723526 (0.08616866916418076 0.008451759815216064 0.005755109712481499 -0.05023972690105438) -0.4346618794013456)
  ("net.in-conv.weight" (32 3 3 3) float32 (-0.13131456077098846 0.12749680876731873 0.09854749590158463 0.003784302156418562) -0.47585233061909094 (0.1314907819032669 0.06218571215867996 -0.15177375078201294 0.03466052934527397) -1.9203173863420004)
  ("net.in-conv.bias" (32) float32 (-0.09007646888494492 -0.10876806080341339 0.177957221865654 -0.10726509243249893) -1.2012112252414227 (0.08225851505994797 -0.049284644424915314 -0.08022935688495636 -0.16379506886005402) 0.15750580506040304)
  ("net.downs.0.res.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.downs.0.res.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.downs.0.res.conv1.weight" (32 32 3 3) float32 (0.0161554217338562 0.04065277799963951 0.00019322925072629005 0.002694307593628764) 5.260797336307405 (0.008953789249062538 0.05507465824484825 0.04025274142622948 0.031339243054389954) -3.9506580390483608)
  ("net.downs.0.res.conv1.bias" (32) float32 (0.032362744212150574 -0.04560868442058563 0.044521354138851166 0.013190924189984798) 0.1249861977994442 (0.022802406921982765 -0.019593022763729095 0.021159157156944275 0.0048757861368358135) -0.15420133689227894)
  ("net.downs.0.res.emb.weight" (32 128) float32 (-0.018933281302452087 0.00813071709126234 0.03899532929062843 0.060882627964019775) -2.5425101954388083 (0.05248260498046875 -0.05965200439095497 -0.0680500790476799 -0.053218014538288116) -4.155683597851546)
  ("net.downs.0.res.emb.bias" (32) float32 (-0.05386083573102951 0.0783323273062706 -0.02301199920475483 -0.03084852173924446) -0.011336352676153183 (0.034265220165252686 -0.04296262189745903 0.02232830412685871 0.03254830464720726) -0.10304824310220614)
  ("net.downs.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.downs.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.downs.0.res.conv2.weight" (32 32 3 3) float32 (-0.05758078023791313 0.00976723711937666 0.056914087384939194 -0.05694933608174324) 0.042535445443718345 (0.05369296297430992 0.0015185860684141517 -0.050151608884334564 0.03994442895054817) -3.5792844663045273)
  ("net.downs.0.res.conv2.bias" (32) float32 (-0.04117709770798683 -0.033182572573423386 -0.0016976399347186089 -0.032904867082834244) 0.2973064836114645 (-0.04006895422935486 -0.02559058926999569 0.04926673695445061 0.054413169622421265) 0.24152730363172653)
  ("net.mid1.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid1.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid1.conv1.weight" (32 32 3 3) float32 (0.005153133533895016 0.02234588749706745 0.0019194588530808687 0.011122616939246655) -3.071825245056516 (-0.009668339975178242 0.012258593924343586 -0.015466867946088314 0.017471794039011) 2.18071114997578)
  ("net.mid1.conv1.bias" (32) float32 (0.025499854236841202 -0.03311285376548767 -0.027651851996779442 -0.025615857914090157) 0.020399834495037794 (-0.054848916828632355 0.031103558838367462 -0.03195207566022873 -0.02816512994468212) -0.052526070923733875)
  ("net.mid1.emb.weight" (32 128) float32 (-0.014894927851855755 -0.0470123328268528 0.047027938067913055 0.04891359806060791) 0.1621438941838278 (-0.03393565118312836 -0.0717783123254776 -0.029649727046489716 0.0373493991792202) 0.7972752352295985)
  ("net.mid1.emb.bias" (32) float32 (0.016999414190649986 0.05450369417667389 -0.014709534123539925 0.00913248397409916) -0.1843689475208521 (-0.07610149681568146 0.051095928996801376 -0.023192251101136208 -0.028285149484872818) -0.13455339604358701)
  ("net.mid1.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid1.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid1.conv2.weight" (32 32 3 3) float32 (0.03406854718923569 -0.03598279505968094 0.015537470579147339 -0.040712933987379074) -2.5739441386331237 (0.05173708125948906 0.014824261888861656 -0.019490718841552734 0.01995907537639141) 4.09237936897403)
  ("net.mid1.conv2.bias" (32) float32 (-0.04640015959739685 0.0168733149766922 -0.021633436903357506 -0.022183073684573174) -0.15337293222546577 (-0.014271196909248829 -0.04702427238225937 -0.015494460240006447 -0.012982100248336792) -0.23818454558970012)
  ("net.mid-attn.norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid-attn.norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid-attn.q.weight" (32 32) float32 (-0.026935165748000145 0.10544876009225845 -0.06772876530885696 -0.10195716470479965) 2.770062954892637 (0.10297635942697525 0.026108160614967346 0.17570875585079193 0.07135775685310364) 3.3648755484104145)
  ("net.mid-attn.q.bias" (32) float32 (-0.06868075579404831 -0.11347103118896484 -0.03988383710384369 -0.14009858667850494) -1.0741203052457422 (-0.1585848331451416 -0.14051878452301025 -0.1310061365365982 -0.0038271655794233084) 0.3541328261272488)
  ("net.mid-attn.k.weight" (32 32) float32 (0.12070146948099136 0.1263078898191452 -0.005190953146666288 0.05680859833955765) -0.9978519642609172 (0.05816804617643356 -0.038073692470788956 0.0023393186274915934 -0.06067078933119774) 0.9068591285858851)
  ("net.mid-attn.k.bias" (32) float32 (0.12452838569879532 0.05876969173550606 -0.038069434463977814 0.00133525428827852) -0.5233457415597513 (-0.04639088734984398 -0.1385546177625656 0.0706433430314064 -0.07559487968683243) 0.24989674781309876)
  ("net.mid-attn.v.weight" (32 32) float32 (-0.01711471751332283 0.007752638775855303 -0.07670062780380249 -0.13173004984855652) -5.219982065871591 (-0.09292162209749222 -0.11039690673351288 -0.16730718314647675 -0.00653354125097394) 6.8112996636724965)
  ("net.mid-attn.v.bias" (32) float32 (-0.1129927709698677 -0.16297543048858643 -0.10568279772996902 -0.07834930717945099) -0.618840822018683 (-0.14893220365047455 0.019810998812317848 0.0024546533823013306 -0.03420509770512581) 0.2778097176572852)
  ("net.mid-attn.proj.weight" (32 32) float32 (0.034810177981853485 -0.10419651120901108 -0.05439550057053566 -0.03873065486550331) 0.9714875394165574 (0.07303939014673233 0.012495718896389008 0.06368104368448257 -0.15889820456504822) -2.0334821869064177)
  ("net.mid-attn.proj.bias" (32) float32 (-0.006098901852965355 -0.14909116923809052 0.1331949084997177 -0.1532711684703827) 0.2851925431750715 (0.1719348132610321 0.14158236980438232 0.008443467319011688 0.06804751604795456) -0.5080828737308405)
  ("net.mid2.norm1.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid2.norm1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid2.conv1.weight" (32 32 3 3) float32 (-0.018622620031237602 -0.010573000647127628 0.01904415152966976 0.02856343984603882) 0.01691962564655114 (-0.02200411818921566 -0.013954084366559982 0.006558632478117943 0.022288145497441292) -2.379696700104703)
  ("net.mid2.conv1.bias" (32) float32 (-0.05030227079987526 0.047101717442274094 -0.0015756599605083466 0.028977567330002785) 0.2997656984371133 (-0.05604267865419388 0.01671929657459259 0.0060761356726288795 0.04032184183597565) 0.16440014641303696)
  ("net.mid2.emb.weight" (32 128) float32 (-0.05328239127993584 0.06897348165512085 0.0059153311885893345 0.04883476346731186) 1.8679196141174543 (-0.06337586045265198 0.047347232699394226 -0.06033473089337349 -0.07105483114719391) -2.144232586693548)
  ("net.mid2.emb.bias" (32) float32 (0.026266220957040787 -0.08002454787492752 0.08705993741750717 0.055357176810503006) -0.18379261408699676 (0.06054963544011116 0.021065521985292435 -0.0041624014265835285 -0.08000499755144119) -0.5656676866446673)
  ("net.mid2.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.mid2.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.mid2.conv2.weight" (32 32 3 3) float32 (-0.048168282955884933 0.0035346103832125664 -0.040781740099191666 0.052049897611141205) 5.304303568298565 (0.006333371624350548 -0.0019003452034667134 -0.03906766325235367 -0.03608423471450806) 0.9097021414524156)
  ("net.mid2.conv2.bias" (32) float32 (0.03752627596259117 0.009130391292273998 0.03766675665974617 0.005149319302290678) 0.22342454781755805 (0.016822008416056633 0.020350120961666107 0.031165817752480507 -0.0069053396582603455) -0.0653533775380283)
  ("net.ups.0.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.ups.0.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.0.res.conv1.weight" (32 64 3 3) float32 (0.026231085881590843 0.010423243045806885 0.013618245720863342 0.0059679001569747925) -1.3364417061224003 (-0.022964537143707275 0.031201016157865524 -0.03523487597703934 0.020656179636716843) 3.714415333373426)
  ("net.ups.0.res.conv1.bias" (32) float32 (0.02210405096411705 -0.0014077028026804328 -0.01690220832824707 0.023141955956816673) 0.013273149146698415 (-0.034995727241039276 0.021698594093322754 -0.03906123340129852 0.026520123705267906) 0.044594526836700454)
  ("net.ups.0.res.emb.weight" (32 128) float32 (0.03684154897928238 -0.043191131204366684 -0.0642806887626648 -0.026692809537053108) -0.48649884329825 (0.08694227784872055 -0.06281677633523941 -0.005703374743461609 0.02258623205125332) 1.8947662002360348)
  ("net.ups.0.res.emb.bias" (32) float32 (-0.035189371556043625 -0.06252294033765793 0.08200932294130325 0.03944225236773491) 0.007915621623396873 (-0.034435901790857315 -0.07253149151802063 0.026414619758725166 -0.08379661291837692) -0.466991585998357)
  ("net.ups.0.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.ups.0.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.0.res.conv2.weight" (32 32 3 3) float32 (0.03602851182222366 -0.02570912055671215 0.01904227025806904 0.05138763040304184) 1.3694190202113532 (0.05148684233427048 0.04981803148984909 0.036534637212753296 -0.036437783390283585) 2.5586882981960635)
  ("net.ups.0.res.conv2.bias" (32) float32 (-0.0030658601317554712 0.007804282940924168 0.00654179509729147 0.04213637486100197) -0.15577945235418156 (-0.0322272852063179 0.047843072563409805 0.019144805148243904 0.0026773293502628803) 0.11373692567823131)
  ("net.ups.0.res.skip.weight" (32 64 1 1) float32 (-0.022003382444381714 -0.050350725650787354 0.124193474650383 -0.027004048228263855) 6.334342420101166 (0.030999213457107544 -0.09118124842643738 -0.009113013744354248 0.028210699558258057) -0.4635673934818767)
  ("net.ups.0.res.skip.bias" (32) float32 (-0.09233705699443817 0.008338093757629395 0.010606437921524048 0.0036757439374923706) -0.01911941170692444 (0.0883844643831253 0.10360896587371826 -0.10726720094680786 0.03601822257041931) -0.28167788470611044)
  ("net.ups.1.res.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.ups.1.res.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.1.res.conv1.weight" (32 64 3 3) float32 (-0.0017018517246469855 -0.0009593020076863468 0.01391657255589962 -0.03224601596593857) -1.8314693632062244 (-0.009993727318942547 -0.017200371250510216 -0.0038663744926452637 -0.016011720523238182) 2.020927928665623)
  ("net.ups.1.res.conv1.bias" (32) float32 (-0.020089467987418175 0.02541394531726837 0.00432277237996459 -0.04114292562007904) -0.18214294919744134 (-0.03341519087553024 -0.028902461752295494 -0.03825248405337334 -0.027776628732681274) 0.1322310266592464)
  ("net.ups.1.res.emb.weight" (32 128) float32 (0.022249458357691765 0.010072211734950542 0.03836121782660484 -0.06409482657909393) 5.9209448648089165 (0.06611019372940063 -0.06257011741399765 -0.005471472162753344 0.036749448627233505) -0.42268203847608965)
  ("net.ups.1.res.emb.bias" (32) float32 (0.05288591608405113 -0.03839768469333649 -0.015587884932756424 0.009805685840547085) 0.11160482955165207 (0.02752668596804142 0.01517073716968298 0.047915980219841 -0.05006901174783707) -0.03229810895359721)
  ("net.ups.1.res.norm2.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.ups.1.res.norm2.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.ups.1.res.conv2.weight" (32 32 3 3) float32 (0.008856148459017277 0.01013360545039177 -0.003029592800885439 0.011446332558989525) 0.6661344027597806 (-0.008357003331184387 0.03750450536608696 0.024651067331433296 0.0585254430770874) -2.215748578339137)
  ("net.ups.1.res.conv2.bias" (32) float32 (-0.031958676874637604 0.02213696576654911 0.03218964859843254 -0.039431601762771606) -0.032211370998993516 (0.030777208507061005 -0.029078109189867973 -0.025277389213442802 0.007075788453221321) -0.193077084685871)
  ("net.ups.1.res.skip.weight" (32 64 1 1) float32 (-0.06858007609844208 0.12287059426307678 0.11361163854598999 -0.04413090646266937) 2.9835202395915985 (0.07582122087478638 0.04430636763572693 -0.1103949248790741 -0.0812063217163086) -0.918481905757726)
  ("net.ups.1.res.skip.bias" (32) float32 (0.09444914758205414 -0.028910323977470398 -0.0015198439359664917 0.034351885318756104) -0.4489867687225342 (0.020479917526245117 0.012823045253753662 -0.11046625673770905 -0.11914405226707458) 0.34394781720026113)
  ("net.out-norm.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.out-norm.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.out-conv.weight" (3 32 3 3) float32 (0.04488511383533478 -0.017988739535212517 0.033038318157196045 -0.045081183314323425) 0.7290294203867234 (0.048750389367341995 0.028121817857027054 -0.051670826971530914 -0.021743804216384888) -0.4592228676437259)
  ("net.out-conv.bias" (3) float32 (-0.0015357679221779108 0.01191408559679985 -0.05738813802599907) -0.04700982035137713 (-0.0015357679221779108 0.01191408559679985 -0.05738813802599907) 0.02878333209293372))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:lr" "lr")
  ("keyword" "#:average?" "average?"))
 (init-dropped
  "net")
 (hyper-parameters
  ("average?" #f)
  ("lr" 0.001))
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/loss"))
(torch/scribblings/examples/09-resnet (CifarResNet (Sequential (Flatten) (Linear 784 2)) #:max-lr 0.1)
 (next-draw -0.5344532132148743 3.657576560974121)
 (hparams)
 (descendants
  "net"
  "net.0"
  "net.1")
 (parameters
  "net.1.weight"
  "net.1.bias")
 (state
  ("net.1.weight" (2 784) float32 (-0.00026738643646240234 0.019158700481057167 -0.029394470155239105 -0.026283537968993187) -0.44408743363965186 (0.019346600398421288 -0.02026461809873581 -0.005962418857961893 -0.02994578331708908) 0.5739457234832979)
  ("net.1.bias" (2) float32 (-0.02014850825071335 0.014898569323122501) -0.005249938927590847 (-0.02014850825071335 0.014898569323122501) -0.012098776891293931))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:max-lr" "max-lr")
  ("keyword" "#:one-cycle?" "one-cycle?")
  ("keyword" "#:augment" "augment"))
 (init-dropped
  "net"
  "augment")
 (hyper-parameters
  ("max-lr" 0.1)
  ("one-cycle?" #t))
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/acc"))
(torch/scribblings/examples/09-resnet (CifarResNet (Sequential (Flatten) (Linear 784 2)) #:max-lr 0.1 #:one-cycle? #f #:augment (Sequential (Linear 28 28)))
 (next-draw -1.3714290857315063 -1.92256498336792)
 (hparams)
 (descendants
  "net"
  "net.0"
  "net.1"
  "augment"
  "augment.0")
 (parameters
  "net.1.weight"
  "net.1.bias"
  "augment.0.weight"
  "augment.0.bias")
 (state
  ("net.1.weight" (2 784) float32 (-0.00026738643646240234 0.019158700481057167 -0.029394470155239105 -0.026283537968993187) -0.44408743363965186 (0.019346600398421288 -0.02026461809873581 -0.005962418857961893 -0.02994578331708908) 0.5739457234832979)
  ("net.1.bias" (2) float32 (-0.02014850825071335 0.014898569323122501) -0.005249938927590847 (-0.02014850825071335 0.014898569323122501) -0.012098776891293931)
  ("augment.0.weight" (28 28) float32 (-0.17607983946800232 -0.10776516795158386 0.14168569445610046 -0.09691929817199707) 1.481807161551842 (0.006252835504710674 0.0424782931804657 0.0848216861486435 -0.17436625063419342) -0.21637505111588395)
  ("augment.0.bias" (28) float32 (0.009270654991269112 -0.04893122613430023 0.12252971529960632 0.0635819211602211) 0.49962338525801897 (0.15738189220428467 0.10642057657241821 0.16426053643226624 0.08269849419593811) 0.5052022300599819))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:max-lr" "max-lr")
  ("keyword" "#:one-cycle?" "one-cycle?")
  ("keyword" "#:augment" "augment"))
 (init-dropped
  "net"
  "augment")
 (hyper-parameters
  ("max-lr" 0.1)
  ("one-cycle?" #f))
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/acc"))
(torch/scribblings/examples/10-dcgan (generator)
 (next-draw -1.3242144584655762 -0.3772737979888916)
 (hparams)
 (descendants
  "fc"
  "bn0"
  "up1"
  "bn1"
  "up2")
 (parameters
  "fc.weight"
  "bn0.weight"
  "bn0.bias"
  "up1.weight"
  "bn1.weight"
  "bn1.bias"
  "up2.weight"
  "up2.bias")
 (state
  ("fc.weight" (6272 100) float32 (-0.0007486820104531944 0.05364435911178589 -0.08230451494455338 -0.07359390705823898) 49.02970864674766 (-0.021650517359375954 -0.04390416294336319 0.06865506619215012 0.004099512007087469) 28.421009584613568)
  ("bn0.weight" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("bn0.bias" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("up1.weight" (128 64 4 4) float32 (-0.029245074838399887 0.025026835501194 0.011366531252861023 0.031179897487163544) -0.5301637090742588 (-0.020789679139852524 -0.027329739183187485 0.009985797107219696 -0.026340287178754807) 6.51094044688247)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("up2.weight" (64 1 4 4) float32 (0.23483657836914063 -0.19712671637535095 0.21987426280975342 -0.060642749071121216) 6.537284225225449 (0.09613960981369019 0.007723301649093628 -0.0924234688282013 0.211958646774292) 2.566417487698199)
  ("up2.bias" (1) float32 (0.21813777089118958) 0.21813777089118958 (0.21813777089118958) 0.21813777089118958)
  ("bn0.running-mean" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn0.running-var" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("bn0.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/10-dcgan (generator #:latent 4)
 (next-draw -1.1428624391555786 2.302196979522705)
 (hparams)
 (descendants
  "fc"
  "bn0"
  "up1"
  "bn1"
  "up2")
 (parameters
  "fc.weight"
  "bn0.weight"
  "bn0.bias"
  "up1.weight"
  "bn1.weight"
  "bn1.bias"
  "up2.weight"
  "up2.bias")
 (state
  ("fc.weight" (6272 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) 43.96831828355789 (0.14517980813980103 -0.25661808252334595 0.09027856588363647 0.023501455783843994) -13.09405075574442)
  ("bn0.weight" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("bn0.bias" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("up1.weight" (128 64 4 4) float32 (0.020067263394594193 0.0011099129915237427 0.014305878430604935 0.019223850220441818) 2.700543012470007 (-0.007839135825634003 -0.012649830430746078 -0.006035633385181427 0.004846531897783279) -6.177238996896227)
  ("bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("up2.weight" (64 1 4 4) float32 (0.23988577723503113 -0.12723132967948914 0.09220197796821594 -0.12899065017700195) 0.9524359703063965 (0.180331289768219 -0.23833781480789185 -0.04361453652381897 -0.12711122632026672) -2.258400919712445)
  ("up2.bias" (1) float32 (-0.18485808372497559) -0.18485808372497559 (-0.18485808372497559) -0.18485808372497559)
  ("bn0.running-mean" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn0.running-var" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("bn0.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/10-dcgan (discriminator)
 (next-draw 1.4571484327316284 -0.8203744888305664)
 (hparams)
 (descendants
  "conv1"
  "conv2"
  "bn"
  "fc")
 (parameters
  "conv1.weight"
  "conv1.bias"
  "conv2.weight"
  "bn.weight"
  "bn.bias"
  "fc.weight"
  "fc.bias")
 (state
  ("conv1.weight" (64 1 4 4) float32 (-0.0018717050552368164 0.13411089777946472 -0.20576128363609314 -0.18398475646972656) -0.10628849267959595 (0.1423693299293518 -0.15618747472763062 -0.14507335424423218 0.1104995608329773) 2.9154333420858762)
  ("conv1.bias" (64) float32 (-0.017516493797302246 -0.2361246645450592 -0.14414626359939575 0.10138320922851563) 0.6772118806838989 (0.10020589828491211 0.176560640335083 0.10867005586624146 -0.021266043186187744) -0.2937698479764661)
  ("conv2.weight" (128 64 4 4) float32 (-0.0019249729812145233 -0.01959938183426857 -0.011303190141916275 0.02030744031071663) 7.80999581515789 (0.0033659636974334717 0.01531236246228218 0.018531475216150284 -0.014060534536838531) 8.392554740987968)
  ("bn.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("bn.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("fc.weight" (1 6272) float32 (-0.0022360573057085276 0.0021270625293254852 -0.0018740386003628373 0.00496703339740634) -1.4865249478143596 (0.005440942943096161 0.003912320360541344 -0.0007740148575976491 0.011239130049943924) 0.5957701241236093)
  ("fc.bias" (1) float32 (0.007195799145847559) 0.007195799145847559 (0.007195799145847559) 0.007195799145847559)
  ("bn.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("bn.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("bn.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/10-dcgan (DCGAN)
 (next-draw 1.2571238279342651 -1.3371195793151855)
 (hparams)
 (descendants
  "gen"
  "gen.fc"
  "gen.bn0"
  "gen.up1"
  "gen.bn1"
  "gen.up2"
  "disc"
  "disc.conv1"
  "disc.conv2"
  "disc.bn"
  "disc.fc")
 (parameters
  "gen.fc.weight"
  "gen.bn0.weight"
  "gen.bn0.bias"
  "gen.up1.weight"
  "gen.bn1.weight"
  "gen.bn1.bias"
  "gen.up2.weight"
  "gen.up2.bias"
  "disc.conv1.weight"
  "disc.conv1.bias"
  "disc.conv2.weight"
  "disc.bn.weight"
  "disc.bn.bias"
  "disc.fc.weight"
  "disc.fc.bias")
 (state
  ("gen.fc.weight" (6272 100) float32 (-0.0007486820104531944 0.05364435911178589 -0.08230451494455338 -0.07359390705823898) 49.02970864674766 (-0.021650517359375954 -0.04390416294336319 0.06865506619215012 0.004099512007087469) 28.421009584613568)
  ("gen.bn0.weight" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("gen.bn0.bias" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("gen.up1.weight" (128 64 4 4) float32 (-0.029245074838399887 0.025026835501194 0.011366531252861023 0.031179897487163544) -0.5301637090742588 (-0.020789679139852524 -0.027329739183187485 0.009985797107219696 -0.026340287178754807) 6.51094044688247)
  ("gen.bn1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("gen.bn1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("gen.up2.weight" (64 1 4 4) float32 (0.23483657836914063 -0.19712671637535095 0.21987426280975342 -0.060642749071121216) 6.537284225225449 (0.09613960981369019 0.007723301649093628 -0.0924234688282013 0.211958646774292) 2.566417487698199)
  ("gen.up2.bias" (1) float32 (0.21813777089118958) 0.21813777089118958 (0.21813777089118958) 0.21813777089118958)
  ("disc.conv1.weight" (64 1 4 4) float32 (-0.15348917245864868 -0.21124106645584106 0.10077881813049316 0.12453895807266235) 1.186780422925949 (0.05418848991394043 -0.19985798001289368 0.23088759183883667 -0.21586963534355164) -4.97605929963015)
  ("disc.conv1.bias" (64) float32 (-0.056381553411483765 0.08392944931983948 -0.008459329605102539 -0.01880025863647461) -1.8904357850551605 (-0.22717410326004028 0.22211667895317078 0.15561780333518982 0.17253923416137695) 1.0944861544570328)
  ("disc.conv2.weight" (128 64 4 4) float32 (-0.005633953958749771 0.025233883410692215 0.01651385799050331 -0.021898895502090454) -2.864458855241537 (0.027653630822896957 -0.029339872300624847 -0.02217285707592964 -0.017969779670238495) -5.858417134037852)
  ("disc.bn.weight" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("disc.bn.bias" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("disc.fc.weight" (1 6272) float32 (-0.0019210879690945148 0.001330696395598352 -0.00781259872019291 0.009987939149141312) -0.7353808576929168 (0.00529603473842144 0.01066881138831377 -0.0015279361978173256 -0.0004930775030516088) 0.26356745824150063)
  ("disc.fc.bias" (1) float32 (-0.004666196648031473) -0.004666196648031473 (-0.004666196648031473) -0.004666196648031473)
  ("gen.bn0.running-mean" (6272) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("gen.bn0.running-var" (6272) float32 (1.0 1.0 1.0 1.0) 6272.0 (1.0 1.0 1.0 1.0) 1.3045211920578943)
  ("gen.bn0.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("gen.bn1.running-mean" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("gen.bn1.running-var" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("gen.bn1.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("disc.bn.running-mean" (128) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("disc.bn.running-var" (128) float32 (1.0 1.0 1.0 1.0) 128.0 (1.0 1.0 1.0 1.0) 1.5063732489426216)
  ("disc.bn.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating)
 (init-formals)
 (init-dropped)
 (hyper-parameters)
 (callbacks)
 (metrics
  "train/d"
  "train/d-epoch"
  "train/d-step"
  "train/g"
  "train/g-epoch"
  "train/g-step"))
(torch/scribblings/examples/11-vae (vae)
 (next-draw -0.22041650116443634 0.3376881182193756)
 (hparams)
 (descendants
  "enc"
  "mu-head"
  "logvar-head"
  "dec1"
  "dec2")
 (parameters
  "enc.weight"
  "enc.bias"
  "mu-head.weight"
  "mu-head.bias"
  "logvar-head.weight"
  "logvar-head.bias"
  "dec1.weight"
  "dec1.bias"
  "dec2.weight"
  "dec2.bias")
 (state
  ("enc.weight" (400 784) float32 (-0.00026738643646240234 0.019158700481057167 -0.029394470155239105 -0.026283537968993187) 3.2865338944154487 (-0.0015503296162933111 0.031981535255908966 0.02570284716784954 -0.015069199725985527) 11.407771732693014)
  ("enc.bias" (400) float32 (-0.015387501567602158 0.02215520851314068 -0.024207912385463715 -0.009837768040597439) -0.40420899043238023 (-0.020825114101171494 0.022517027333378792 -0.030145548284053802 0.003944622818380594) -0.21129584368725712)
  ("mu-head.weight" (20 400) float32 (-0.004375964403152466 -0.0010348617797717452 0.018835240975022316 -0.03765047341585159) 0.01077213848111569 (-0.03301837667822838 -0.029065227136015892 -0.0031597495544701815 0.03294289857149124) -0.918765919143938)
  ("mu-head.bias" (20) float32 (-0.003019016934558749 0.011215931735932827 0.024895668029785156 -0.02720477059483528) -0.13615479390136898 (-0.01994626596570015 0.030859678983688354 0.0027519166469573975 -0.0354638397693634) 0.040127476404621484)
  ("logvar-head.weight" (20 400) float32 (0.008245724253356457 0.040659189224243164 0.03330979496240616 -0.03271627426147461) 1.173295925811999 (-0.022510631009936333 -0.024569857865571976 -0.026136089116334915 0.04210137203335762) -3.998344683434463)
  ("logvar-head.bias" (20) float32 (-0.0028501928318291903 -0.01984364353120327 -0.02932002581655979 -0.014956086874008179) -0.00036713131703436375 (0.021193593740463257 -0.012839925475418568 -0.03669271990656853 -0.011457282118499279) -0.07734387335866248)
  ("dec1.weight" (400 20) float32 (0.0334155447781086 -0.09321856498718262 -0.10094211250543594 -0.2157314121723175) 23.304486609540618 (0.06274008750915527 -0.10486550629138947 -0.0673084706068039 -0.14454078674316406) 3.016875295207621)
  ("dec1.bias" (400) float32 (0.02380640059709549 0.08800505101680756 0.08614546805620193 -0.05764321610331535) -1.9436466766055673 (-0.15778005123138428 -0.029549144208431244 0.0803898274898529 0.20668961107730865) -0.5854202485983981)
  ("dec2.weight" (784 400) float32 (0.019582921639084816 -0.04560007527470589 -0.0053331912495195866 0.03586564585566521) 16.139676385805505 (-0.014807283878326416 -0.022060126066207886 0.03441883996129036 0.020854920148849487) -5.68522110176896)
  ("dec2.bias" (784) float32 (-0.03589407354593277 -0.04541743919253349 0.048554446548223495 0.006736892741173506) 0.43541823342093267 (0.04473534971475601 0.027063775807619095 -0.04942675307393074 -0.01090770959854126) -0.2541355357347588))
 (frozen)
 (evaluating))
(torch/scribblings/examples/11-vae (vae #:latent 2 #:hidden 4)
 (next-draw 0.06959476321935654 0.6052395701408386)
 (hparams)
 (descendants
  "enc"
  "mu-head"
  "logvar-head"
  "dec1"
  "dec2")
 (parameters
  "enc.weight"
  "enc.bias"
  "mu-head.weight"
  "mu-head.bias"
  "logvar-head.weight"
  "logvar-head.bias"
  "dec1.weight"
  "dec1.bias"
  "dec2.weight"
  "dec2.bias")
 (state
  ("enc.weight" (4 784) float32 (-0.00026738643646240234 0.019158700481057167 -0.029394470155239105 -0.026283537968993187) -0.3584885593099898 (0.004342117812484503 -0.034543152898550034 0.007167522795498371 0.03407485410571098) 1.0640487185552527)
  ("enc.bias" (4) float32 (0.010277722962200642 -0.00018993021512869745 -0.007403650786727667 0.009490719996392727) 0.012174861956737004 (0.010277722962200642 -0.00018993021512869745 -0.007403650786727667 0.009490719996392727) 0.00386036749904445)
  ("mu-head.weight" (2 4) float32 (-0.2227577567100525 0.4923827052116394 0.43222910165786743 0.23358339071273804) 0.47803163528442383 (-0.1862393021583557 -0.46947741508483887 -0.2878364324569702 0.48614734411239624) -0.2891420921392205)
  ("mu-head.bias" (2) float32 (-0.45893925428390503 -0.47740638256073) -0.936345636844635 (-0.45893925428390503 -0.47740638256073) -0.7168830236176347)
  ("logvar-head.weight" (2 4) float32 (-0.03603684902191162 0.15907514095306396 -0.4976460933685303 -0.4642108082771301) -0.5119218230247498 (0.0027183890342712402 -0.16771703958511353 0.3483399748802185 0.14355546236038208) 1.109911521541768)
  ("logvar-head.bias" (2) float32 (-0.4340112805366516 -0.45065462589263916) -0.8846659064292908 (-0.4340112805366516 -0.45065462589263916) -0.6775010140565885)
  ("dec1.weight" (4 2) float32 (0.4856067895889282 -0.12538492679595947 -0.30932894349098206 0.22272510826587677) 0.3459754139184952 (-0.13897131383419037 0.33817198872566223 0.17931528389453888 -0.30615857243537903) 0.454214987565837)
  ("dec1.bias" (4) float32 (-0.5667386054992676 0.38278669118881226 -0.4248373508453369 -0.07820887118577957) -0.6869981363415718 (-0.5667386054992676 0.38278669118881226 -0.4248373508453369 -0.07820887118577957) -0.10569715835144881)
  ("dec2.weight" (784 4) float32 (0.06836414337158203 -0.2909834384918213 0.27236229181289673 -0.3516938090324402) -11.132027506828308 (-0.3699665665626526 0.01121532917022705 -0.07003915309906006 0.022592246532440186) 9.886147893008085)
  ("dec2.bias" (784) float32 (-0.14345073699951172 0.39697784185409546 -0.026134371757507324 0.2066006064414978) 6.341990530490875 (-0.2979881763458252 0.28441286087036133 0.008262395858764648 -0.25830304622650146) -2.9468160002932846))
 (frozen)
 (evaluating))
(torch/scribblings/examples/12-char-rnn (char-rnn 5)
 (next-draw -0.9442052841186523 -0.19881652295589447)
 (hparams)
 (descendants
  "embed"
  "lstm"
  "head")
 (parameters
  "embed.weight"
  "lstm.weight_ih_l0"
  "lstm.weight_hh_l0"
  "lstm.bias_ih_l0"
  "lstm.bias_hh_l0"
  "head.weight"
  "head.bias")
 (state
  ("embed.weight" (5 32) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 3.5614208414335735 (-0.704293966293335 0.3147209584712982 0.15739288926124573 0.3853627145290375) 2.572283181346526)
  ("lstm.weight_ih_l0" (256 32) float32 (-0.024076908826828003 -0.02454283833503723 -0.11216874420642853 -0.10792973637580872) -0.9538702219724655 (0.05050361156463623 -0.10561911761760712 0.04135425388813019 -0.0374295711517334) -5.720837090013289)
  ("lstm.weight_hh_l0" (256 64) float32 (-0.020240142941474915 -0.00986674427986145 0.10547672212123871 0.11195623874664307) 13.80106596648693 (-0.08735616505146027 0.03305898606777191 -0.07804912328720093 -0.11299039423465729) 5.018276159023941)
  ("lstm.bias_ih_l0" (256) float32 (-0.0542973130941391 0.026450276374816895 0.05629907548427582 -0.1036636084318161) -0.40916965901851654 (0.05212321877479553 -0.017506152391433716 0.08093732595443726 -0.052385374903678894) 0.011929689395128007)
  ("lstm.bias_hh_l0" (256) float32 (0.015307039022445679 0.020501405000686646 0.10539929568767548 -0.005227580666542053) -1.7613186985254288 (-0.04367643594741821 -0.021174252033233643 0.01622454822063446 -0.08612482249736786) -0.6786424557500785)
  ("head.weight" (5 64) float32 (0.11599734425544739 -0.011911317706108093 0.09434685111045837 -0.03731667995452881) 1.5383484065532684 (-0.01330411434173584 -0.022769972681999207 0.103147491812706 -0.0957409143447876) 0.7587731968090021)
  ("head.bias" (5) float32 (0.09167075157165527 0.12428253889083862 -0.04357750713825226 -0.06677122414112091) 0.16030418872833252 (0.12428253889083862 -0.04357750713825226 -0.06677122414112091 0.05469962954521179) 0.2073044826264221))
 (frozen)
 (evaluating))
(torch/scribblings/examples/12-char-rnn (char-rnn 5 #:n-embd 4 #:hidden 3 #:num-layers 2 #:dropout 0.1)
 (next-draw -0.1682109385728836 -0.47275879979133606)
 (hparams)
 (descendants
  "embed"
  "lstm"
  "head")
 (parameters
  "embed.weight"
  "lstm.weight_ih_l0"
  "lstm.weight_hh_l0"
  "lstm.bias_ih_l0"
  "lstm.bias_hh_l0"
  "lstm.weight_ih_l1"
  "lstm.weight_hh_l1"
  "lstm.bias_ih_l1"
  "lstm.bias_hh_l1"
  "head.weight"
  "head.bias")
 (state
  ("embed.weight" (5 4) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 6.940701507031918 (0.9318265914916992 1.2590092420578003 2.0049805641174316 0.05373690277338028) 1.4079631292917847)
  ("lstm.weight_ih_l0" (12 4) float32 (-0.33702272176742554 0.4962891638278961 0.2576242983341217 0.2798258066177368) 1.8014901373535395 (-0.5380639433860779 0.5129713416099548 0.438993901014328 -0.5759230256080627) 1.131939984945066)
  ("lstm.weight_hh_l0" (12 3) float32 (0.10806383192539215 -0.09726043045520782 -0.09500942379236221 -0.2642860412597656) -1.2147834859788418 (-0.14369343221187592 0.026051558554172516 0.0842360258102417 0.1369326263666153) -0.11507580687990981)
  ("lstm.bias_ih_l0" (12) float32 (0.2265685647726059 0.03458337485790253 -0.2817057967185974 0.2731958031654358) -1.7437269762158394 (-0.20197638869285583 -0.47320878505706787 -0.12281114608049393 0.12341234087944031) 0.5702975376288911)
  ("lstm.bias_hh_l0" (12) float32 (-0.37612393498420715 -0.029629245400428772 0.4132966697216034 -0.05935174971818924) 1.8183089792728424 (0.5468928217887878 0.36664968729019165 0.5481441617012024 -0.04175492376089096) -1.0147891070343127)
  ("lstm.weight_ih_l1" (12 3) float32 (-0.5186461806297302 -0.27370861172676086 0.39312079548835754 -0.003742662724107504) -4.0626770867966115 (-0.0666230320930481 -0.2577331066131592 0.46168002486228943 -0.4665539860725403) -3.011675427837385)
  ("lstm.weight_hh_l1" (12 3) float32 (0.06195253133773804 -0.12087907642126083 0.41229310631752014 0.16116416454315186) -0.09035161649808288 (0.07243803143501282 -0.13183486461639404 -0.004056713543832302 0.07366587221622467) -1.3139458171964253)
  ("lstm.bias_ih_l1" (12) float32 (-0.4516063332557678 -0.3026074171066284 0.4662061333656311 -0.46854668855667114) -0.7914230395108461 (-0.5003374814987183 0.2860065698623657 -0.4112354815006256 -0.1638891100883484) 0.21296767736633554)
  ("lstm.bias_hh_l1" (12) float32 (-0.19371044635772705 -0.08549828827381134 0.006315222475677729 0.4762028455734253) 0.556610553059727 (0.25894394516944885 -0.4081266224384308 -0.24469555914402008 0.16981181502342224) -0.010219393509948271)
  ("head.weight" (5 3) float32 (0.19063648581504822 0.43314436078071594 -0.18585820496082306 0.0009242578526027501) -0.23436746996594593 (0.07630898058414459 0.47742173075675964 -0.16877076029777527 -0.34276944398880005) 0.735894156481466)
  ("head.bias" (5) float32 (-0.21352654695510864 -0.5722397565841675 0.260612428188324 -0.27728039026260376) -1.1877233386039734 (-0.5722397565841675 0.260612428188324 -0.27728039026260376 -0.3852890729904175) -0.10481479393933574))
 (frozen)
 (evaluating))
(torch/scribblings/examples/13-translation (encoder 5 4 0.1)
 (next-draw -0.5787979960441589 0.0177221167832613)
 (hparams)
 (descendants
  "embed"
  "dropout"
  "gru")
 (parameters
  "embed.weight"
  "gru.weight_ih_l0"
  "gru.weight_hh_l0"
  "gru.bias_ih_l0"
  "gru.bias_hh_l0")
 (state
  ("embed.weight" (5 4) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 6.940701507031918 (0.9318265914916992 1.2590092420578003 2.0049805641174316 0.05373690277338028) 1.4079631292917847)
  ("gru.weight_ih_l0" (12 4) float32 (-0.29187023639678955 0.42979902029037476 0.2231091856956482 0.24233627319335938) 1.5601362586021423 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 0.9802887389349091)
  ("gru.weight_hh_l0" (12 4) float32 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -2.5621452927589417 (-0.17491668462753296 -0.4098108410835266 -0.10635757446289063 0.10687822103500366) -0.19468217176588815)
  ("gru.bias_ih_l0" (12) float32 (-0.32573288679122925 -0.025659680366516113 0.3579254150390625 -0.05140012502670288) 1.5747017860412598 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -0.8788331569930992)
  ("gru.bias_hh_l0" (12) float32 (-0.44916075468063354 -0.23703861236572266 0.3404526114463806 -0.003241240978240967) -1.9097079634666443 (-0.1014183759689331 0.27420300245285034 0.2703205347061157 -0.482215940952301) -1.8934131768809976))
 (frozen)
 (evaluating))
(torch/scribblings/examples/13-translation (attention 4)
 (next-draw 0.8511652946472168 -0.35018303990364075)
 (hparams)
 (descendants
  "wa"
  "ua"
  "va")
 (parameters
  "wa.weight"
  "wa.bias"
  "ua.weight"
  "ua.bias"
  "va.weight"
  "va.bias")
 (state
  ("wa.weight" (4 4) float32 (-0.003743410110473633 0.26822179555892944 -0.4115225672721863 -0.3679695129394531) -1.3448340892791748 (-0.4776742458343506 -0.33114105463027954 -0.20611155033111572 0.018521785736083984) 0.39642479918992934)
  ("wa.bias" (4) float32 (0.19766759872436523 0.30001139640808105 -0.3389705419540405 -0.21773141622543335) -0.05902296304702759 (0.19766759872436523 0.30001139640808105 -0.3389705419540405 -0.21773141622543335) 0.7163784350445839)
  ("ua.weight" (4 4) float32 (0.18160855770111084 0.41519397497177124 -0.10290008783340454 0.3741558790206909) -0.7468315362930298 (-0.32408982515335083 -0.23016643524169922 -0.3493202328681946 -0.46828049421310425) 0.3832668682733875)
  ("ua.bias" (4) float32 (-0.29187023639678955 0.42979902029037476 0.2231091856956482 0.24233627319335938) 0.6033742427825928 (-0.29187023639678955 0.42979902029037476 0.2231091856956482 0.24233627319335938) -0.39240610862142705)
  ("va.weight" (1 4) float32 (0.026295781135559082 -0.25634175539016724 0.08459234237670898 -0.46684736013412476) -0.6123009920120239 (0.026295781135559082 -0.25634175539016724 0.08459234237670898 -0.46684736013412476) 0.31476628752229424)
  ("va.bias" (1) float32 (-0.3612831234931946) -0.3612831234931946 (-0.3612831234931946) -0.3612831234931946))
 (frozen)
 (evaluating))
(torch/scribblings/examples/13-translation (decoder 5 4 0.1)
 (next-draw 0.03940623253583908 -1.1895349025726318)
 (hparams)
 (descendants
  "embed"
  "dropout"
  "attend"
  "attend.wa"
  "attend.ua"
  "attend.va"
  "gru"
  "head")
 (parameters
  "embed.weight"
  "attend.wa.weight"
  "attend.wa.bias"
  "attend.ua.weight"
  "attend.ua.bias"
  "attend.va.weight"
  "attend.va.bias"
  "gru.weight_ih_l0"
  "gru.weight_hh_l0"
  "gru.bias_ih_l0"
  "gru.bias_hh_l0"
  "head.weight"
  "head.bias")
 (state
  ("embed.weight" (5 4) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 6.940701507031918 (0.9318265914916992 1.2590092420578003 2.0049805641174316 0.05373690277338028) 1.4079631292917847)
  ("attend.wa.weight" (4 4) float32 (-0.29187023639678955 0.42979902029037476 0.2231091856956482 0.24233627319335938) 0.5577129125595093 (-0.2217475175857544 -0.01804119348526001 0.3197803497314453 0.49706655740737915) -1.266405781949799)
  ("attend.wa.bias" (4) float32 (0.19844108819961548 0.06754642724990845 0.3352431654930115 -0.2944011688232422) 0.3068295121192932 (0.19844108819961548 0.06754642724990845 0.3352431654930115 -0.2944011688232422) 0.3868811439273394)
  ("attend.ua.weight" (4 4) float32 (0.09317201375961304 -0.38765275478363037 -0.3465430736541748 -0.2582917809486389) -0.04906243085861206 (0.31018829345703125 0.48009705543518066 -0.3853117823600769 -0.18323487043380737) 0.8082905407072734)
  ("attend.ua.bias" (4) float32 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) 1.4870616793632507 (0.19650495052337646 0.4142746925354004 0.4351036548614502 0.4411783814430237) -0.19749177466854692)
  ("attend.va.weight" (1 4) float32 (0.09950727224349976 -0.43479132652282715 0.045996248722076416 -0.31280267238616943) -0.6020904779434204 (0.09950727224349976 -0.43479132652282715 0.045996248722076416 -0.31280267238616943) 0.1551196211318964)
  ("attend.va.bias" (1) float32 (-0.4659770727157593) -0.4659770727157593 (-0.4659770727157593) -0.4659770727157593)
  ("gru.weight_ih_l0" (12 8) float32 (0.44424623250961304 0.38017988204956055 -0.4987639784812927 0.0935860276222229) -3.952738583087921 (0.18107688426971436 -0.4512304663658142 0.316348671913147 -0.05769723653793335) -2.8815435134131113)
  ("gru.weight_hh_l0" (12 4) float32 (-0.22320342063903809 0.39982664585113525 -0.4040476083755493 0.05365246534347534) -0.7406800985336304 (0.49461936950683594 0.1806185245513916 0.014156520366668701 -0.43330496549606323) 2.138277662937388)
  ("gru.bias_ih_l0" (12) float32 (0.24768894910812378 -0.3561403751373291 -0.14193212985992432 -0.16775816679000854) 0.649954617023468 (0.4478464126586914 0.30585622787475586 -0.31610697507858276 0.22425204515457153) 0.6957872695717714)
  ("gru.bias_hh_l0" (12) float32 (-0.3534480333328247 -0.21191257238388062 0.14706134796142578 0.16509604454040527) -0.3094606399536133 (-0.48354607820510864 0.36149030923843384 -0.41346120834350586 0.0068912506103515625) -0.7006593054023043)
  ("head.weight" (5 4) float32 (-0.08500838279724121 -0.2633364796638489 0.06608551740646362 0.4134593605995178) -0.25904035568237305 (-0.1669798493385315 -0.13972407579421997 0.14771497249603271 0.41101735830307007) 0.36053749880109587)
  ("head.bias" (5) float32 (0.1359460949897766 -0.23657268285751343 -0.23503869771957397 -0.4727345108985901) -0.7003757953643799 (-0.23657268285751343 -0.23503869771957397 -0.4727345108985901 0.108024001121521) 0.5033303588990505))
 (frozen)
 (evaluating))
(torch/scribblings/examples/13-translation (seq2seq 5 6)
 (next-draw 0.28176507353782654 -1.1606872081756592)
 (hparams)
 (descendants
  "enc"
  "enc.embed"
  "enc.dropout"
  "enc.gru"
  "dec"
  "dec.embed"
  "dec.dropout"
  "dec.attend"
  "dec.attend.wa"
  "dec.attend.ua"
  "dec.attend.va"
  "dec.gru"
  "dec.head")
 (parameters
  "enc.embed.weight"
  "enc.gru.weight_ih_l0"
  "enc.gru.weight_hh_l0"
  "enc.gru.bias_ih_l0"
  "enc.gru.bias_hh_l0"
  "dec.embed.weight"
  "dec.attend.wa.weight"
  "dec.attend.wa.bias"
  "dec.attend.ua.weight"
  "dec.attend.ua.bias"
  "dec.attend.va.weight"
  "dec.attend.va.bias"
  "dec.gru.weight_ih_l0"
  "dec.gru.weight_hh_l0"
  "dec.gru.bias_ih_l0"
  "dec.gru.bias_hh_l0"
  "dec.head.weight"
  "dec.head.bias")
 (state
  ("enc.embed.weight" (5 128) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 38.63160308386432 (0.2854461669921875 0.22903010249137878 1.2832690477371216 -1.3792051076889038) -14.394443192170431)
  ("enc.gru.weight_ih_l0" (384 128) float32 (-0.05233592167496681 0.012680764310061932 0.028212804347276688 0.006258238106966019) 4.197455096842532 (0.07406560331583023 -0.0855262279510498 0.05097746476531029 -0.02619856409728527) -10.5992948803642)
  ("enc.gru.weight_hh_l0" (384 128) float32 (-0.01062954030930996 0.02834136411547661 -0.008433331735432148 -0.0076819793321192265) 3.308638375939836 (-0.08018562197685242 -0.05462798476219177 0.06012432277202606 -0.04200669005513191) -14.738385501397426)
  ("enc.gru.bias_ih_l0" (384) float32 (-0.018852612003684044 0.06885717064142227 0.054645948112010956 -0.039249517023563385) -1.2647880436998094 (-0.04388778656721115 -0.0817807987332344 -0.032916370779275894 0.004210807383060455) -0.8168656254485125)
  ("enc.gru.bias_hh_l0" (384) float32 (-0.05500641092658043 0.04448525980114937 0.07795549184083939 0.0006678483914583921) -1.204802024003584 (0.0008556231623515487 -0.043576184660196304 -0.05298131704330444 -0.04292330890893936) 0.20087028025884457)
  ("dec.embed.weight" (6 128) float32 (-0.06335222721099854 0.3357290029525757 1.7624045610427856 0.17233999073505402) 27.29525885125622 (-0.11511669307947159 -0.6686327457427979 -0.9088411927223206 -0.3031306564807892) -4.384250018164044)
  ("dec.attend.wa.weight" (128 128) float32 (-0.0824611485004425 -0.03394821286201477 0.071324422955513 0.05163266882300377) 2.4825274191516655 (-0.06254573166370392 -0.053902361541986465 -0.012107187882065773 -0.06707718223333359) -8.809482853733616)
  ("dec.attend.wa.bias" (128) float32 (0.05463474988937378 -0.03032112680375576 0.06586845219135284 0.06416107714176178) -0.6715387114782061 (-0.07327921688556671 -0.08668716996908188 0.006357925944030285 0.007645764853805304) 0.4988557800138107)
  ("dec.attend.ua.weight" (128 128) float32 (-0.02034270204603672 0.002945864573121071 0.05737987905740738 0.07590686529874802) 14.063051818922531 (-0.005462969187647104 0.038844864815473557 0.04016115143895149 -0.016202891245484352) 2.4436784914846124)
  ("dec.attend.ua.bias" (128) float32 (0.03909270837903023 0.006078144535422325 -0.08047068119049072 0.0641755610704422) -0.251547545296944 (-0.05744084343314171 0.02134953811764717 -0.06587225943803787 0.03292542323470116) -0.08216026162528114)
  ("dec.attend.va.weight" (1 128) float32 (0.07056789100170135 0.07868845760822296 0.05491616204380989 0.06831417232751846) 0.958457768370863 (0.08667151629924774 0.0752100721001625 0.020728377625346184 0.005111432634294033) 0.002190491984468662)
  ("dec.attend.va.bias" (1) float32 (0.05210525169968605) 0.05210525169968605 (0.05210525169968605) 0.05210525169968605)
  ("dec.gru.weight_ih_l0" (384 256) float32 (0.007249405141919851 -0.0791417732834816 0.006474535446614027 0.02295992709696293) 5.9519267010621775 (-0.03078376315534115 0.0462912954390049 -0.0780392587184906 -0.04002641886472702) -10.233500079499633)
  ("dec.gru.weight_hh_l0" (384 128) float32 (-0.0797535702586174 -0.07089055329561234 -0.07930977642536163 0.038773857057094574) -28.01259962185307 (0.05796939507126808 0.07570058852434158 0.03217048943042755 0.06267222762107849) 8.724817743636077)
  ("dec.gru.bias_ih_l0" (384) float32 (0.07114258408546448 -0.04255927726626396 0.052815649658441544 0.026360830292105675) 0.5389447073539486 (0.08809737116098404 0.013539147563278675 -0.019745344296097755 -0.03298293426632881) 0.6925302106128135)
  ("dec.gru.bias_hh_l0" (384) float32 (-0.015857603400945663 -0.0061849867925047874 -0.03628549724817276 -0.01700490526854992) 0.2914250623434782 (0.023326225578784943 0.05180586129426956 0.04007115587592125 -0.06211461126804352) 0.27949012066164747)
  ("dec.head.weight" (6 128) float32 (0.05446980521082878 -0.007420806214213371 0.07649911195039749 -0.01963815465569496) 1.473307970125461 (0.08051491528749466 0.07456386089324951 -0.05525746941566467 0.01594446785748005) 1.789292697175009)
  ("dec.head.bias" (6) float32 (0.018553515896201134 -0.022589972242712975 -0.05739550292491913 -0.011928706429898739) -0.040540462359786034 (-0.05739550292491913 -0.011928706429898739 -0.008254955522716045 0.04107515886425972) 0.059089656987573944))
 (frozen)
 (evaluating))
(torch/scribblings/examples/13-translation (seq2seq 5 6 #:hidden 4 #:dropout 0.0)
 (next-draw -0.332461416721344 0.36069002747535706)
 (hparams)
 (descendants
  "enc"
  "enc.embed"
  "enc.dropout"
  "enc.gru"
  "dec"
  "dec.embed"
  "dec.dropout"
  "dec.attend"
  "dec.attend.wa"
  "dec.attend.ua"
  "dec.attend.va"
  "dec.gru"
  "dec.head")
 (parameters
  "enc.embed.weight"
  "enc.gru.weight_ih_l0"
  "enc.gru.weight_hh_l0"
  "enc.gru.bias_ih_l0"
  "enc.gru.bias_hh_l0"
  "dec.embed.weight"
  "dec.attend.wa.weight"
  "dec.attend.wa.bias"
  "dec.attend.ua.weight"
  "dec.attend.ua.bias"
  "dec.attend.va.weight"
  "dec.attend.va.bias"
  "dec.gru.weight_ih_l0"
  "dec.gru.weight_hh_l0"
  "dec.gru.bias_ih_l0"
  "dec.gru.bias_hh_l0"
  "dec.head.weight"
  "dec.head.bias")
 (state
  ("enc.embed.weight" (5 4) float32 (-1.1258398294448853 -1.152360200881958 -0.2505785822868347 -0.4338788092136383) 6.940701507031918 (0.9318265914916992 1.2590092420578003 2.0049805641174316 0.05373690277338028) 1.4079631292917847)
  ("enc.gru.weight_ih_l0" (12 4) float32 (-0.29187023639678955 0.42979902029037476 0.2231091856956482 0.24233627319335938) 1.5601362586021423 (-0.4659770727157593 0.44424623250961304 0.38017988204956055 -0.4987639784812927) 0.9802887389349091)
  ("enc.gru.weight_hh_l0" (12 4) float32 (0.0935860276222229 -0.08423000574111938 -0.08228057622909546 -0.2288784384727478) -2.5621452927589417 (-0.17491668462753296 -0.4098108410835266 -0.10635757446289063 0.10687822103500366) -0.19468217176588815)
  ("enc.gru.bias_ih_l0" (12) float32 (-0.32573288679122925 -0.025659680366516113 0.3579254150390625 -0.05140012502670288) 1.5747017860412598 (0.4736230969429016 0.3175279498100281 0.474706768989563 -0.036160826683044434) -0.8788331569930992)
  ("enc.gru.bias_hh_l0" (12) float32 (-0.44916075468063354 -0.23703861236572266 0.3404526114463806 -0.003241240978240967) -1.9097079634666443 (-0.1014183759689331 0.27420300245285034 0.2703205347061157 -0.482215940952301) -1.8934131768809976)
  ("dec.embed.weight" (6 4) float32 (-1.6115024089813232 -0.47944778203964233 -0.14335104823112488 -0.3172946274280548) 1.591441348195076 (1.311892032623291 -0.20983894169330597 0.7817313075065613 0.9896925687789917) -7.34369372263284)
  ("dec.attend.wa.weight" (4 4) float32 (-0.2913527488708496 0.1708725094795227 -0.29795658588409424 -0.01090860366821289) -0.364014208316803 (0.18080377578735352 0.06331300735473633 -0.0037220120429992676 -0.09884077310562134) -0.4475883591984206)
  ("dec.attend.wa.bias" (4) float32 (0.06273317337036133 -0.11417233943939209 -0.0035132169723510742 0.0637965202331543) 0.008844137191772461 (0.06273317337036133 -0.11417233943939209 -0.0035132169723510742 0.0637965202331543) -0.0606504671059958)
  ("dec.attend.ua.weight" (4 4) float32 (-0.39110255241394043 -0.26206570863723755 0.4037463665008545 -0.4057733416557312) -0.509321391582489 (-0.16775816679000854 -0.07404369115829468 0.005469143390655518 0.41240376234054565) -0.3368689844142766)
  ("dec.attend.ua.bias" (4) float32 (0.06241941452026367 0.4478464126586914 0.30585622787475586 -0.31610697507858276) 0.5000150799751282 (0.06241941452026367 0.4478464126586914 0.30585622787475586 -0.31610697507858276) 0.4900542957370685)
  ("dec.attend.va.weight" (1 4) float32 (0.22425204515457153 -0.3534480333328247 -0.21191257238388062 0.14706134796142578) -0.194047212600708 (0.22425204515457153 -0.3534480333328247 -0.21191257238388062 0.14706134796142578) -0.024119626659352245)
  ("dec.attend.va.bias" (1) float32 (0.16509604454040527) 0.16509604454040527 (0.16509604454040527) 0.16509604454040527)
  ("dec.gru.weight_ih_l0" (12 8) float32 (0.3751140236854553 -0.160957932472229 0.0008004307746887207 0.25741177797317505) -0.949976921081543 (0.3173946738243103 -0.34561687707901 0.1956213116645813 0.3775838017463684) -2.2850011903796226)
  ("dec.gru.weight_hh_l0" (12 4) float32 (0.4998074173927307 0.4371974468231201 0.38737690448760986 -0.11462962627410889) 3.4559622406959534 (-0.12803149223327637 0.22000104188919067 0.44546520709991455 0.1654093861579895) -2.3328117813568356)
  ("dec.gru.bias_ih_l0" (12) float32 (0.4998381733894348 0.25933146476745605 0.3108241558074951 -0.17499607801437378) 0.8169332146644592 (-0.2805582880973816 -0.38474041223526 0.33566516637802124 0.3554655909538269) 0.3274833509531219)
  ("dec.gru.bias_hh_l0" (12) float32 (-0.05690634250640869 -0.289342999458313 0.38645273447036743 0.3197444677352905) 1.1214516758918762 (-0.37957268953323364 0.47854143381118774 0.3796868920326233 -0.1822454333305359) -0.8866670952452087)
  ("dec.head.weight" (6 4) float32 (0.2810772657394409 -0.28409451246261597 -0.07835716009140015 0.4245505928993225) -0.3433920741081238 (0.1801466941833496 -0.35506510734558105 0.1858634352684021 0.4243890643119812) -1.5850817569348141)
  ("dec.head.bias" (6) float32 (0.032794177532196045 -0.33324384689331055 -0.17914247512817383 0.10918205976486206) -0.5031639337539673 (-0.17914247512817383 0.10918205976486206 -0.3811590075492859 0.24840515851974487) 0.13880721698993692))
 (frozen)
 (evaluating))
(torch/scribblings/examples/16-style-transfer (frozen-vgg (quote cpu) #:pretrained? #f)
 (next-draw 0.33359572291374207 -1.1973744630813599)
 (hparams)
 (descendants
  "features"
  "features.0"
  "features.1"
  "features.2"
  "features.3"
  "features.4"
  "features.5"
  "features.6"
  "features.7"
  "features.8"
  "features.9"
  "features.10"
  "features.11"
  "features.12"
  "features.13"
  "features.14"
  "features.15"
  "features.16"
  "features.17"
  "features.18"
  "features.19"
  "features.20"
  "features.21"
  "features.22"
  "features.23"
  "features.24"
  "features.25"
  "features.26"
  "features.27"
  "features.28"
  "features.29"
  "features.30")
 (parameters
  "features.0.weight"
  "features.0.bias"
  "features.2.weight"
  "features.2.bias"
  "features.5.weight"
  "features.5.bias"
  "features.7.weight"
  "features.7.bias"
  "features.10.weight"
  "features.10.bias"
  "features.12.weight"
  "features.12.bias"
  "features.14.weight"
  "features.14.bias"
  "features.17.weight"
  "features.17.bias"
  "features.19.weight"
  "features.19.bias"
  "features.21.weight"
  "features.21.bias"
  "features.24.weight"
  "features.24.bias"
  "features.26.weight"
  "features.26.bias"
  "features.28.weight"
  "features.28.bias")
 (state
  ("features.0.weight" (64 3 3 3) float32 (-0.0014408392598852515 0.10323861986398697 -0.15839511156082153 -0.14163152873516083) -1.9938678685066407 (-0.03609051927924156 0.038067735731601715 0.17149166762828827 -0.11498607695102692) 2.633845021493885)
  ("features.0.bias" (64) float32 (0.059464603662490845 -0.15467296540737152 0.03021763637661934 0.15854258835315704) 0.22076681395992637 (-0.18501058220863342 0.1075703352689743 0.013074507936835289 0.15341633558273315) 0.41214937610597996)
  ("features.2.weight" (64 64 3 3) float32 (0.03315545246005058 0.021864717826247215 0.016674762591719627 -0.010813221335411072) 5.1516076588598025 (0.03322456777095795 -0.031792640686035156 -0.006472249981015921 -0.03294512256979942) 4.980967572272156)
  ("features.2.bias" (64) float32 (-0.001543243764899671 0.02725972793996334 -0.04004177078604698 -0.013079151511192322) 0.0412821777863428 (-0.014065861701965332 -0.014174814336001873 0.0027111023664474487 0.022047236561775208) 0.029189099780342703)
  ("features.5.weight" (128 64 3 3) float32 (-0.002972255228087306 -0.02805263362824917 -0.03464486449956894 0.033104315400123596) -0.7119680220232567 (-0.027602016925811768 0.01775588095188141 -0.033439427614212036 0.023939620703458786) 3.2992068162869526)
  ("features.5.bias" (128) float32 (-0.018375784158706665 -0.041318707168102264 -0.025635238736867905 0.013872827403247356) -0.0940409714312409 (-0.04025309532880783 0.030976122245192528 -0.01850983500480652 0.03471842035651207) -0.06582637856037249)
  ("features.7.weight" (128 128 3 3) float32 (0.0066726328805089 -0.01460119616240263 0.003495965152978897 0.006427309941500425) 0.4160949226150308 (-0.003203536383807659 0.007831488735973835 -0.015909163281321526 -0.022895442321896553) 8.385799874072793)
  ("features.7.bias" (128) float32 (-0.014831743203103542 0.023939121514558792 -0.0003824615851044655 0.0004800245224032551) -0.14433989729513996 (-0.02477107010781765 -0.02871635928750038 -1.960882218554616e-5 -0.0175376795232296) -0.20088366440990407)
  ("features.10.weight" (256 128 3 3) float32 (-0.024911826476454735 -0.0046412707306444645 -0.0228276364505291 -0.011661934666335583) 10.021867931390359 (0.016235394403338432 -0.00938919372856617 -0.011057615280151367 0.020887522026896477) 1.7747757961929262)
  ("features.10.bias" (256) float32 (-0.008938598446547985 -0.004803079646080732 0.02264556847512722 -0.01972726173698902) -0.027212711262109224 (-0.021568987518548965 -0.021174201741814613 0.014108001254498959 -0.01703282631933689) -0.0024808371998398526)
  ("features.12.weight" (256 256 3 3) float32 (-0.0006313647027127445 -0.004533290863037109 0.019859379157423973 -0.00937794428318739) -4.516189411485648 (-0.002259972272440791 0.0053037479519844055 -0.01981278881430626 -0.0025311908684670925) 1.1982534528923463)
  ("features.12.bias" (256) float32 (0.00042308372212573886 -0.008496875874698162 0.005097044166177511 0.00016817203140817583) 0.04930938800316653 (-0.018047623336315155 -0.00689832866191864 0.006306770257651806 0.014781534671783447) 0.021642611879959694)
  ("features.14.weight" (256 256 3 3) float32 (-0.006947286427021027 -0.015637479722499847 0.011211889795958996 -0.01622055098414421) -6.435395693186582 (-0.0019738897681236267 0.01889762654900551 0.012348970398306847 -0.01098892092704773) -10.10122197398682)
  ("features.14.bias" (256) float32 (0.0162079818546772 -0.007417959626764059 -0.00044443458318710327 0.0019227266311645508) 0.1332029904860974 (-0.009818000718951225 -0.006837166845798492 -0.00817900151014328 -0.020310554653406143) 0.14887319737826707)
  ("features.17.weight" (512 256 3 3) float32 (0.00456536840647459 -0.0038619365077465773 -0.01133749634027481 -0.004851554986089468) 21.817345806516276 (-0.020188724622130394 0.005178526043891907 0.016399046406149864 -9.845694148680195e-5) -2.5652851275158994)
  ("features.17.bias" (512) float32 (0.0020307551603764296 0.012485861778259277 -0.013696469366550446 -0.006978360470384359) 0.353006061832275 (-0.0030459314584732056 0.009843702428042889 -0.009693513624370098 0.012116065248847008) 0.016165873077345086)
  ("features.19.weight" (512 512 3 3) float32 (-0.00797800999134779 -0.01150208618491888 -0.004633847624063492 -0.012530164793133736) 3.8785567041977558 (0.0040947929956018925 -0.0043177916668355465 0.007411191239953041 0.00028419794398359954) 0.9131850409779538)
  ("features.19.bias" (512) float32 (0.002379056066274643 0.005399127025157213 0.008656472899019718 0.005947678815573454) 0.2366698480091145 (0.013250192627310753 0.0037371786311268806 0.014178389683365822 0.005578915122896433) -0.08676492481963055)
  ("features.21.weight" (512 512 3 3) float32 (0.0028376139234751463 0.013399668969213963 -0.0030755556654185057 -0.010547212325036526) -18.638116909269055 (-0.004333121236413717 -0.005352253094315529 -0.0071706646122038364 -0.0002223878400400281) 7.6638969468196585)
  ("features.21.bias" (512) float32 (0.005626186262816191 0.0055749425664544106 -0.0029035666957497597 -0.0006521996692754328) -0.1864395425945986 (-0.006992311682552099 -0.010285901837050915 0.009460872039198875 0.0017485041171312332) 0.11946804305164749)
  ("features.24.weight" (512 512 3 3) float32 (0.004687200300395489 0.009831174276769161 -0.012388987466692924 0.004659479949623346) -6.409983112592352 (-0.008063648827373981 0.002536847023293376 0.0049032061360776424 0.00641840323805809) -9.65967100008178)
  ("features.24.bias" (512) float32 (-0.004616132006049156 -0.006650772877037525 0.014023939147591591 -0.014533326029777527) 0.14636436558066634 (-0.00044302307651378214 -0.005338068585842848 0.00423415657132864 -0.00035574575304053724) 0.08580578804489875)
  ("features.26.weight" (512 512 3 3) float32 (0.0023620673455297947 -0.0054870788007974625 0.011724952608346939 -0.008755280636250973) 8.179497155892552 (-0.00202201958745718 -0.0072278594598174095 0.0033491028007119894 0.002228186232969165) 12.728018041504601)
  ("features.26.bias" (512) float32 (0.010800865478813648 0.012690393254160881 0.008930242620408535 -0.005536594428122044) -0.4143650081321084 (-3.5004715755349025e-5 0.0023952792398631573 0.006160597782582045 -0.0049085975624620914) 0.1707705468631952)
  ("features.28.weight" (512 512 3 3) float32 (-0.004909031558781862 -0.007269671186804771 0.012646790593862534 -0.004160499665886164) 14.21247647559958 (0.007776904851198196 -0.01119526568800211 -0.008733916096389294 -0.0073587046936154366) 0.11910878069928321)
  ("features.28.bias" (512) float32 (-0.0007953356252983212 -0.0025002616457641125 -0.0014630049699917436 -0.0015743867261335254) 0.11447657395001443 (-0.006919715087860823 -0.004244712647050619 -0.0104457912966609 0.003991986159235239) 0.17053372657115057))
 (frozen
  "features.0.weight"
  "features.0.bias"
  "features.2.weight"
  "features.2.bias"
  "features.5.weight"
  "features.5.bias"
  "features.7.weight"
  "features.7.bias"
  "features.10.weight"
  "features.10.bias"
  "features.12.weight"
  "features.12.bias"
  "features.14.weight"
  "features.14.bias"
  "features.17.weight"
  "features.17.bias"
  "features.19.weight"
  "features.19.bias"
  "features.21.weight"
  "features.21.bias"
  "features.24.weight"
  "features.24.bias"
  "features.26.weight"
  "features.26.bias"
  "features.28.weight"
  "features.28.bias")
 (evaluating))
(torch/scribblings/examples/18-vit (cifar-vit)
 (next-draw 1.5199732780456543 -0.19659417867660522)
 (hparams)
 (descendants
  "patch-embed"
  "patch-embed.proj"
  "blocks"
  "blocks.0"
  "blocks.0.self-attn"
  "blocks.0.self-attn.query"
  "blocks.0.self-attn.key"
  "blocks.0.self-attn.value"
  "blocks.0.self-attn.out"
  "blocks.0.linear1"
  "blocks.0.dropout"
  "blocks.0.linear2"
  "blocks.0.norm1"
  "blocks.0.norm2"
  "blocks.0.dropout1"
  "blocks.0.dropout2"
  "blocks.1"
  "blocks.1.self-attn"
  "blocks.1.self-attn.query"
  "blocks.1.self-attn.key"
  "blocks.1.self-attn.value"
  "blocks.1.self-attn.out"
  "blocks.1.linear1"
  "blocks.1.dropout"
  "blocks.1.linear2"
  "blocks.1.norm1"
  "blocks.1.norm2"
  "blocks.1.dropout1"
  "blocks.1.dropout2"
  "blocks.2"
  "blocks.2.self-attn"
  "blocks.2.self-attn.query"
  "blocks.2.self-attn.key"
  "blocks.2.self-attn.value"
  "blocks.2.self-attn.out"
  "blocks.2.linear1"
  "blocks.2.dropout"
  "blocks.2.linear2"
  "blocks.2.norm1"
  "blocks.2.norm2"
  "blocks.2.dropout1"
  "blocks.2.dropout2"
  "blocks.3"
  "blocks.3.self-attn"
  "blocks.3.self-attn.query"
  "blocks.3.self-attn.key"
  "blocks.3.self-attn.value"
  "blocks.3.self-attn.out"
  "blocks.3.linear1"
  "blocks.3.dropout"
  "blocks.3.linear2"
  "blocks.3.norm1"
  "blocks.3.norm2"
  "blocks.3.dropout1"
  "blocks.3.dropout2"
  "blocks.4"
  "blocks.4.self-attn"
  "blocks.4.self-attn.query"
  "blocks.4.self-attn.key"
  "blocks.4.self-attn.value"
  "blocks.4.self-attn.out"
  "blocks.4.linear1"
  "blocks.4.dropout"
  "blocks.4.linear2"
  "blocks.4.norm1"
  "blocks.4.norm2"
  "blocks.4.dropout1"
  "blocks.4.dropout2"
  "blocks.5"
  "blocks.5.self-attn"
  "blocks.5.self-attn.query"
  "blocks.5.self-attn.key"
  "blocks.5.self-attn.value"
  "blocks.5.self-attn.out"
  "blocks.5.linear1"
  "blocks.5.dropout"
  "blocks.5.linear2"
  "blocks.5.norm1"
  "blocks.5.norm2"
  "blocks.5.dropout1"
  "blocks.5.dropout2"
  "norm"
  "head")
 (parameters
  "cls-token"
  "pos-embed"
  "patch-embed.proj.weight"
  "patch-embed.proj.bias"
  "blocks.0.self-attn.query.weight"
  "blocks.0.self-attn.query.bias"
  "blocks.0.self-attn.key.weight"
  "blocks.0.self-attn.key.bias"
  "blocks.0.self-attn.value.weight"
  "blocks.0.self-attn.value.bias"
  "blocks.0.self-attn.out.weight"
  "blocks.0.self-attn.out.bias"
  "blocks.0.linear1.weight"
  "blocks.0.linear1.bias"
  "blocks.0.linear2.weight"
  "blocks.0.linear2.bias"
  "blocks.0.norm1.weight"
  "blocks.0.norm1.bias"
  "blocks.0.norm2.weight"
  "blocks.0.norm2.bias"
  "blocks.1.self-attn.query.weight"
  "blocks.1.self-attn.query.bias"
  "blocks.1.self-attn.key.weight"
  "blocks.1.self-attn.key.bias"
  "blocks.1.self-attn.value.weight"
  "blocks.1.self-attn.value.bias"
  "blocks.1.self-attn.out.weight"
  "blocks.1.self-attn.out.bias"
  "blocks.1.linear1.weight"
  "blocks.1.linear1.bias"
  "blocks.1.linear2.weight"
  "blocks.1.linear2.bias"
  "blocks.1.norm1.weight"
  "blocks.1.norm1.bias"
  "blocks.1.norm2.weight"
  "blocks.1.norm2.bias"
  "blocks.2.self-attn.query.weight"
  "blocks.2.self-attn.query.bias"
  "blocks.2.self-attn.key.weight"
  "blocks.2.self-attn.key.bias"
  "blocks.2.self-attn.value.weight"
  "blocks.2.self-attn.value.bias"
  "blocks.2.self-attn.out.weight"
  "blocks.2.self-attn.out.bias"
  "blocks.2.linear1.weight"
  "blocks.2.linear1.bias"
  "blocks.2.linear2.weight"
  "blocks.2.linear2.bias"
  "blocks.2.norm1.weight"
  "blocks.2.norm1.bias"
  "blocks.2.norm2.weight"
  "blocks.2.norm2.bias"
  "blocks.3.self-attn.query.weight"
  "blocks.3.self-attn.query.bias"
  "blocks.3.self-attn.key.weight"
  "blocks.3.self-attn.key.bias"
  "blocks.3.self-attn.value.weight"
  "blocks.3.self-attn.value.bias"
  "blocks.3.self-attn.out.weight"
  "blocks.3.self-attn.out.bias"
  "blocks.3.linear1.weight"
  "blocks.3.linear1.bias"
  "blocks.3.linear2.weight"
  "blocks.3.linear2.bias"
  "blocks.3.norm1.weight"
  "blocks.3.norm1.bias"
  "blocks.3.norm2.weight"
  "blocks.3.norm2.bias"
  "blocks.4.self-attn.query.weight"
  "blocks.4.self-attn.query.bias"
  "blocks.4.self-attn.key.weight"
  "blocks.4.self-attn.key.bias"
  "blocks.4.self-attn.value.weight"
  "blocks.4.self-attn.value.bias"
  "blocks.4.self-attn.out.weight"
  "blocks.4.self-attn.out.bias"
  "blocks.4.linear1.weight"
  "blocks.4.linear1.bias"
  "blocks.4.linear2.weight"
  "blocks.4.linear2.bias"
  "blocks.4.norm1.weight"
  "blocks.4.norm1.bias"
  "blocks.4.norm2.weight"
  "blocks.4.norm2.bias"
  "blocks.5.self-attn.query.weight"
  "blocks.5.self-attn.query.bias"
  "blocks.5.self-attn.key.weight"
  "blocks.5.self-attn.key.bias"
  "blocks.5.self-attn.value.weight"
  "blocks.5.self-attn.value.bias"
  "blocks.5.self-attn.out.weight"
  "blocks.5.self-attn.out.bias"
  "blocks.5.linear1.weight"
  "blocks.5.linear1.bias"
  "blocks.5.linear2.weight"
  "blocks.5.linear2.bias"
  "blocks.5.norm1.weight"
  "blocks.5.norm1.bias"
  "blocks.5.norm2.weight"
  "blocks.5.norm2.bias"
  "norm.weight"
  "norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("cls-token" (1 1 256) float32 (0.0161536056548357 0.016210321336984634 0.007051709108054638 -0.027758676558732986) -0.40876573073182954 (0.008861488662660122 -0.012422717176377773 -0.005503573454916477 -0.0241243876516819) 0.08898566114722439)
  ("pos-embed" (1 65 256) float32 (0.022242818027734756 0.0034297225065529346 0.03661604970693588 0.002864154288545251) -0.2269909499378855 (0.036089200526475906 0.025339951738715172 0.005272164009511471 -0.017457889392971992) -2.4753851773152826)
  ("patch-embed.proj.weight" (256 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) 5.44768876719354 (-0.11156037449836731 -0.042835917323827744 0.08787235617637634 0.06176489219069481) 0.4145658635739693)
  ("patch-embed.proj.bias" (256) float32 (0.014920201152563095 0.018022166565060616 -0.002966465661302209 -0.11108613759279251) 0.3971955561428331 (-0.03295415639877319 -0.08061695843935013 0.06500498950481415 -0.13819341361522675) 1.1645961654061332)
  ("blocks.0.self-attn.query.weight" (256 256) float32 (-0.016629256308078766 0.007598774041980505 -0.03240377455949783 0.02126035839319229) -5.4519884595658965 (-0.0035452814772725105 -0.006924658082425594 -0.009497923776507378 -0.026101112365722656) 2.5088403765390273)
  ("blocks.0.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.key.weight" (256 256) float32 (-0.03701271116733551 0.013033445924520493 -0.016734657809138298 -0.004512932151556015) 3.1416646238362773 (-0.008612019009888172 -0.0008159501012414694 0.020687663927674294 0.013466481119394302) 8.069158208286991)
  ("blocks.0.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.value.weight" (256 256) float32 (-0.015628449618816376 -0.003131868550553918 0.006796990521252155 -0.010045545175671577) 11.541774527117937 (-0.006401399150490761 0.013720386661589146 0.011565456166863441 0.02099780924618244) -0.5919501862558878)
  ("blocks.0.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.out.weight" (256 256) float32 (0.005526125896722078 0.032211605459451675 0.008511465974152088 0.0017198208952322602) -8.685652202727681 (0.008678383193910122 -0.013451182283461094 0.007583686616271734 -0.0050579095259308815) -3.3376976842760495)
  ("blocks.0.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear1.weight" (1024 256) float32 (0.033507488667964935 -0.0033602251205593348 -0.010137856006622314 0.0028322055004537106) -1.524031867799188 (-0.004347660578787327 0.03631921857595444 -0.008613377809524536 -0.007604708895087242) 13.267030148698579)
  ("blocks.0.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear2.weight" (256 1024) float32 (-0.011538634076714516 0.008803129196166992 -0.021486060693860054 -0.0012835338711738586) -0.5081951288439974 (0.0009407558827660978 -0.031117765232920647 -0.022842109203338623 0.018545152619481087) -10.848220729254358)
  ("blocks.0.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.0.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.0.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.query.weight" (256 256) float32 (0.015322938561439514 -0.02539691887795925 -0.03998902067542076 -0.007941610179841518) 4.939508848232748 (-0.010408087633550167 -0.004534660838544369 -0.009843278676271439 0.004666103981435299) 0.06567192928947652)
  ("blocks.1.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.key.weight" (256 256) float32 (0.026062089949846268 0.0008338822517544031 0.014115963131189346 0.023476405069231987) 5.750569304179027 (-0.02615240588784218 -0.017230181023478508 -0.037456244230270386 -0.009716375730931759) 2.0302881456261628)
  ("blocks.1.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.value.weight" (256 256) float32 (-0.03342853859066963 -0.012299072928726673 -0.017285874113440514 -0.017962830141186714) 0.7460244530300315 (0.007694019004702568 -0.024559084326028824 0.016767291352152824 0.004490145482122898) 1.9393495852703275)
  ("blocks.1.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.out.weight" (256 256) float32 (-0.005738559644669294 0.04087778180837631 -0.03150412067770958 0.020272791385650635) -0.1763040951582937 (0.049804165959358215 0.008851061575114727 0.022623909637331963 -0.006540002766996622) 3.3422103368087974)
  ("blocks.1.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear1.weight" (1024 256) float32 (0.005391558166593313 0.01883493922650814 -0.0217349324375391 0.0017342325299978256) 19.02502448013771 (0.014272685162723064 -0.010080541484057903 -0.01911306008696556 -0.03407314419746399) 9.17195395765552)
  ("blocks.1.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear2.weight" (256 1024) float32 (-0.005670149344950914 0.03468751907348633 0.0213246438652277 0.014112678356468678) 1.4701925208976547 (0.020366771146655083 0.014981657266616821 -0.00984526053071022 -0.02869580127298832) 2.680856476224976)
  ("blocks.1.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.1.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.1.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.query.weight" (256 256) float32 (-0.0357646569609642 -0.005089341662824154 -0.004414793569594622 -0.0024008525069803) -8.42119115352898 (0.004361865576356649 -0.024972032755613327 -0.033036697655916214 -0.02057620696723461) -2.7437928651771397)
  ("blocks.2.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.key.weight" (256 256) float32 (0.006192869506776333 0.028805788606405258 0.012921052053570747 0.018544556573033333) 1.5816981298220156 (-0.0005552762886509299 -0.00024497846607118845 0.04623428359627724 -0.022668680176138878) -2.1873481039798)
  ("blocks.2.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.value.weight" (256 256) float32 (-0.013570147566497326 -0.0008121600840240717 0.006720123812556267 0.006068476941436529) -5.954648872693895 (-0.0002960725105367601 0.015830231830477715 0.01696212776005268 0.006358217913657427) 1.4744226595731256)
  ("blocks.2.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.self-attn.out.weight" (256 256) float32 (-0.006932700052857399 0.01764754392206669 0.006063281558454037 0.03436395153403282) -0.5480558104343984 (0.020412590354681015 0.008969451300799847 3.390873098396696e-5 -0.030944811180233955) -0.6702614586839255)
  ("blocks.2.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.linear1.weight" (1024 256) float32 (-0.027204908430576324 -0.01553342305123806 -0.009308874607086182 -0.036347318440675735) 5.9815898953868185 (-0.0142804691568017 -0.018896451219916344 -0.0013269752962514758 -0.02839968539774418) -13.677582112780172)
  ("blocks.2.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.linear2.weight" (256 1024) float32 (0.0067003099247813225 0.0242969561368227 0.03299292176961899 0.010237323120236397) 5.477767323236648 (-0.005117944907397032 -0.027415871620178223 0.03002508543431759 -0.020708812400698662) 12.362092821156805)
  ("blocks.2.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.2.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.2.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.2.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.query.weight" (256 256) float32 (-0.01651245355606079 0.00833135936409235 -0.00381791521795094 0.02478276938199997) -9.470669377519755 (-0.039673566818237305 0.013554365374147892 0.019209634512662888 -0.012213797308504581) 0.6444631168690222)
  ("blocks.3.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.key.weight" (256 256) float32 (-0.00039240389014594257 -0.011181028559803963 0.006753481458872557 -0.01879679597914219) -1.1992722643740876 (-0.01401302870362997 -0.005419855006039143 0.011355157941579819 0.008758324198424816) 2.493962112594242)
  ("blocks.3.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.value.weight" (256 256) float32 (0.009205746464431286 -0.019316865131258965 0.0047252727672457695 0.013146878220140934) 4.178533460179153 (0.012571362778544426 0.0014182634185999632 -0.02012174017727375 -0.0029575200751423836) -6.07163473931649)
  ("blocks.3.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.self-attn.out.weight" (256 256) float32 (-0.021999593824148178 -0.01989159546792507 0.012398920021951199 0.010302960872650146) 0.02376554611869608 (0.04611968249082565 -0.015208755619823933 -0.04035745933651924 -0.025746222585439682) 3.238310112353594)
  ("blocks.3.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.linear1.weight" (1024 256) float32 (-0.0022774392273277044 0.025691630318760872 -0.004905438981950283 -0.00915659498423338) 0.4958286945699584 (-0.0069019850343465805 0.018642548471689224 -0.022705886512994766 -0.007890032604336739) -13.767852148892135)
  ("blocks.3.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.linear2.weight" (256 1024) float32 (0.014227166771888733 0.005494455341249704 -0.017788052558898926 0.003445565002039075) -10.082555651026773 (-0.005791437346488237 0.022450558841228485 -0.0030213401187211275 0.008513023145496845) -9.808843644600657)
  ("blocks.3.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.3.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.3.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.3.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.query.weight" (256 256) float32 (0.007005090359598398 -0.007083174306899309 0.0023633050732314587 -0.020020360127091408) 6.2100954716762455 (-0.017756668850779533 0.0042391386814415455 -0.0119882021099329 -0.029005682095885277) 4.675599249073027)
  ("blocks.4.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.key.weight" (256 256) float32 (-0.03437254950404167 -0.003814536612480879 0.026697229593992233 0.007559972815215588) -5.050470817594298 (-0.0012782011181116104 -0.03040076233446598 -0.016255829483270645 0.003056115237995982) 1.7185427199881147)
  ("blocks.4.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.value.weight" (256 256) float32 (-0.012918982654809952 0.013026592321693897 -0.033020004630088806 0.027622820809483528) -3.6025468476989033 (0.011032934300601482 -0.004643958527594805 0.013989489525556564 0.030902542173862457) 6.712133225630753)
  ("blocks.4.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.self-attn.out.weight" (256 256) float32 (-0.03324372321367264 0.0062660155817866325 0.013978716917335987 -0.0047767991200089455) -2.6604774455617672 (-0.018538707867264748 -0.027292637154459953 0.002458247821778059 -0.014775284565985203) 0.48428232977756946)
  ("blocks.4.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.linear1.weight" (1024 256) float32 (-0.006019186228513718 -0.006673030089586973 0.002784768817946315 0.013524502515792847) 16.446546377977818 (0.01917824149131775 -0.023254815489053726 -0.003733497578650713 0.007304609287530184) -1.0991785411498112)
  ("blocks.4.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.linear2.weight" (256 1024) float32 (0.02173522487282753 -0.012715533375740051 -0.013503354042768478 0.04492609575390816) 9.53986537134125 (0.040456656366586685 -0.015883678570389748 -0.006643217522650957 0.004082171246409416) -3.883853767695883)
  ("blocks.4.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.4.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.4.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.4.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.query.weight" (256 256) float32 (-0.015482470393180847 0.027655936777591705 -0.017419038340449333 0.0042018587701022625) 4.352572900144594 (-0.005350588820874691 0.007520356681197882 -0.0032629480119794607 0.011073436588048935) -1.9795690729387938)
  ("blocks.5.self-attn.query.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.key.weight" (256 256) float32 (0.0013303817249834538 0.009405920282006264 8.979121048469096e-5 -0.009499636478722095) 3.32619008803249 (0.0169247817248106 0.016826948150992393 0.030656272545456886 0.0033854057546705008) -0.21747002932257575)
  ("blocks.5.self-attn.key.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.value.weight" (256 256) float32 (0.014925217255949974 0.016367167234420776 0.025278180837631226 0.040440190583467484) 7.242339585681037 (-0.01485166884958744 -0.005774209275841713 0.03575846552848816 -0.000996934249997139) -1.1746803439191011)
  ("blocks.5.self-attn.value.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.self-attn.out.weight" (256 256) float32 (0.00787125900387764 0.02075326442718506 -0.017904385924339294 -0.026194509118795395) -8.432588313565951 (-0.016630468890070915 -0.013016692362725735 0.02625260129570961 0.008306494913995266) -3.1147109950080916)
  ("blocks.5.self-attn.out.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.linear1.weight" (1024 256) float32 (0.002975598443299532 0.005948423407971859 0.005159378983080387 -0.02584543637931347) -6.2701099878132425 (-0.020819630473852158 -0.021496333181858063 -0.030615519732236862 -0.05097338557243347) 4.95707676712282)
  ("blocks.5.linear1.bias" (1024) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.linear2.weight" (256 1024) float32 (0.0243863295763731 0.035084325820207596 -0.014981363900005817 0.022863710299134254) 9.786329163943492 (-0.036804962903261185 -0.03981681168079376 -0.005960650276392698 -0.015307043679058552) -1.4460385774869624)
  ("blocks.5.linear2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.norm1.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.5.norm1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.5.norm2.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("blocks.5.norm2.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (256) float32 (1.0 1.0 1.0 1.0) 256.0 (1.0 1.0 1.0 1.0) -0.39462363896912855)
  ("norm.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (10 256) float32 (-0.018764497712254524 0.038076940923929214 0.02076074481010437 -0.0003907416539732367) 1.045084589815815 (0.00821962021291256 -0.004550187848508358 -0.01684306375682354 -0.006815176922827959) -0.8513911846725661)
  ("head.bias" (10) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/18-vit (small-vit)
 (next-draw 1.2013787031173706 -0.4782501459121704)
 (hparams)
 (descendants
  "patch-embed"
  "patch-embed.proj"
  "blocks"
  "blocks.0"
  "blocks.0.self-attn"
  "blocks.0.self-attn.query"
  "blocks.0.self-attn.key"
  "blocks.0.self-attn.value"
  "blocks.0.self-attn.out"
  "blocks.0.linear1"
  "blocks.0.dropout"
  "blocks.0.linear2"
  "blocks.0.norm1"
  "blocks.0.norm2"
  "blocks.0.dropout1"
  "blocks.0.dropout2"
  "blocks.1"
  "blocks.1.self-attn"
  "blocks.1.self-attn.query"
  "blocks.1.self-attn.key"
  "blocks.1.self-attn.value"
  "blocks.1.self-attn.out"
  "blocks.1.linear1"
  "blocks.1.dropout"
  "blocks.1.linear2"
  "blocks.1.norm1"
  "blocks.1.norm2"
  "blocks.1.dropout1"
  "blocks.1.dropout2"
  "norm"
  "head")
 (parameters
  "cls-token"
  "pos-embed"
  "patch-embed.proj.weight"
  "patch-embed.proj.bias"
  "blocks.0.self-attn.query.weight"
  "blocks.0.self-attn.query.bias"
  "blocks.0.self-attn.key.weight"
  "blocks.0.self-attn.key.bias"
  "blocks.0.self-attn.value.weight"
  "blocks.0.self-attn.value.bias"
  "blocks.0.self-attn.out.weight"
  "blocks.0.self-attn.out.bias"
  "blocks.0.linear1.weight"
  "blocks.0.linear1.bias"
  "blocks.0.linear2.weight"
  "blocks.0.linear2.bias"
  "blocks.0.norm1.weight"
  "blocks.0.norm1.bias"
  "blocks.0.norm2.weight"
  "blocks.0.norm2.bias"
  "blocks.1.self-attn.query.weight"
  "blocks.1.self-attn.query.bias"
  "blocks.1.self-attn.key.weight"
  "blocks.1.self-attn.key.bias"
  "blocks.1.self-attn.value.weight"
  "blocks.1.self-attn.value.bias"
  "blocks.1.self-attn.out.weight"
  "blocks.1.self-attn.out.bias"
  "blocks.1.linear1.weight"
  "blocks.1.linear1.bias"
  "blocks.1.linear2.weight"
  "blocks.1.linear2.bias"
  "blocks.1.norm1.weight"
  "blocks.1.norm1.bias"
  "blocks.1.norm2.weight"
  "blocks.1.norm2.bias"
  "norm.weight"
  "norm.bias"
  "head.weight"
  "head.bias")
 (state
  ("cls-token" (1 1 64) float32 (-0.01276124082505703 0.026344720274209976 0.02489875815808773 0.009620151482522488) 0.2934219875460258 (0.03343196585774422 -0.0002340345090487972 0.012603905983269215 -0.003436054103076458) 0.03607844596576218)
  ("pos-embed" (1 65 64) float32 (-0.02518390864133835 -0.01431327871978283 -0.03011852689087391 -0.0068977889604866505) 1.279469506543137 (-0.00037613912718370557 -0.011318125762045383 0.009612332098186016 0.028387611731886864) -1.8309257823041234)
  ("patch-embed.proj.weight" (64 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -1.7278694175911369 (0.05409583821892738 0.04426020756363869 0.05635871738195419 0.07945264130830765) 3.818883819418091)
  ("patch-embed.proj.bias" (64) float32 (0.1347522884607315 0.10955227166414261 -0.12629686295986176 -0.05658426135778427) 0.2790553728118539 (0.0175484586507082 -0.13960447907447815 0.028967196121811867 0.13771186769008636) 0.6593736270646862)
  ("blocks.0.self-attn.query.weight" (64 64) float32 (-0.022835640236735344 0.04113854467868805 -0.0021667529363185167 -0.007118819281458855) -0.006321603672404308 (0.018381770700216293 0.005185736808925867 -0.00583070982247591 -0.039634328335523605) 0.19318892864022685)
  ("blocks.0.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.key.weight" (64 64) float32 (0.011283841915428638 0.01361675001680851 -0.017611723393201828 -0.003990823868662119) -0.45046929513796385 (-0.024058083072304726 0.013767808675765991 -0.029132649302482605 -0.004322784952819347) 0.4020890711178611)
  ("blocks.0.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.value.weight" (64 64) float32 (-0.004101467784494162 -0.03789935261011124 -0.02085728384554386 -0.001777081866748631) -0.6191507613038176 (0.019003111869096756 -0.022126898169517517 0.01202054601162672 0.0020239742007106543) 1.3186076680294865)
  ("blocks.0.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.self-attn.out.weight" (64 64) float32 (0.017246173694729805 -0.020566584542393684 -0.01675421930849552 0.00938909687101841) 0.8378056545470827 (-0.00568247539922595 -0.047344956547021866 0.002427851315587759 0.019036732614040375) 0.20316786863108283)
  ("blocks.0.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear1.weight" (256 64) float32 (0.013055788353085518 0.0023032904136925936 -0.014637620188295841 -0.01686246693134308) -1.2503506873123627 (-0.0003225205291528255 0.004135728348046541 -0.004228736273944378 0.024824973195791245) 1.4188204129597484)
  ("blocks.0.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.linear2.weight" (64 256) float32 (-0.0009258826030418277 -0.025646526366472244 -0.007235579192638397 -0.029615772888064384) 4.444237875557974 (-0.006766376551240683 0.00857352651655674 0.001355518470518291 0.0005953476065769792) 1.7014237304473636)
  ("blocks.0.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("blocks.0.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.0.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("blocks.0.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.query.weight" (64 64) float32 (0.015180704183876514 -0.027759777382016182 0.001145626767538488 0.005492629949003458) 1.4562624827290165 (0.010247200727462769 0.0026781216729432344 0.0020267735235393047 -0.0077876197174191475) 0.028977965659782556)
  ("blocks.1.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.key.weight" (64 64) float32 (-0.030764639377593994 -0.0228066835552454 -0.005242484621703625 -0.011175224557518959) 1.2340314482559904 (-0.029023198410868645 -0.01765790767967701 0.031781043857336044 0.0262784231454134) 0.28529625125564456)
  ("blocks.1.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.value.weight" (64 64) float32 (0.025687789544463158 0.006601906847208738 0.005727937910705805 0.020043615251779556) -1.176520125688512 (-0.0028911817353218794 0.014142467640340328 -0.04272577539086342 -0.006824885029345751) 0.49936349636511773)
  ("blocks.1.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.self-attn.out.weight" (64 64) float32 (0.010936475358903408 0.0087479492649436 -0.01256504189223051 -0.0023380497004836798) -1.1117772528898513 (-0.015073003247380257 0.009963307529687881 0.009255336597561836 0.010476703755557537) 0.9280033016053183)
  ("blocks.1.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear1.weight" (256 64) float32 (4.380188329378143e-5 -0.001033241394907236 -0.0035126085858792067 -0.010840505361557007) 1.2560860791815003 (0.026863407343626022 0.021435348317027092 0.025261225178837776 -0.011582350358366966) -4.02894218854318)
  ("blocks.1.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.linear2.weight" (64 256) float32 (0.01195486355572939 0.007013965863734484 0.0023975088261067867 0.033781498670578) 0.2849408451839963 (0.02528364770114422 0.005177571438252926 -0.007012491580098867 0.006561412010341883) 3.173743086585237)
  ("blocks.1.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("blocks.1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("blocks.1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("blocks.1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.weight" (10 64) float32 (-0.015016932971775532 0.004145510960370302 0.026434525847434998 -0.01811819337308407) -0.25149490593867085 (-0.01906248927116394 0.05621432140469551 -0.021803174167871475 -0.02665061131119728) 0.23435759895980093)
  ("head.bias" (10) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/18-vit (CifarViT (small-vit) #:total-steps 2)
 (next-draw 1.2013787031173706 -0.4782501459121704)
 (hparams)
 (descendants
  "net"
  "net.patch-embed"
  "net.patch-embed.proj"
  "net.blocks"
  "net.blocks.0"
  "net.blocks.0.self-attn"
  "net.blocks.0.self-attn.query"
  "net.blocks.0.self-attn.key"
  "net.blocks.0.self-attn.value"
  "net.blocks.0.self-attn.out"
  "net.blocks.0.linear1"
  "net.blocks.0.dropout"
  "net.blocks.0.linear2"
  "net.blocks.0.norm1"
  "net.blocks.0.norm2"
  "net.blocks.0.dropout1"
  "net.blocks.0.dropout2"
  "net.blocks.1"
  "net.blocks.1.self-attn"
  "net.blocks.1.self-attn.query"
  "net.blocks.1.self-attn.key"
  "net.blocks.1.self-attn.value"
  "net.blocks.1.self-attn.out"
  "net.blocks.1.linear1"
  "net.blocks.1.dropout"
  "net.blocks.1.linear2"
  "net.blocks.1.norm1"
  "net.blocks.1.norm2"
  "net.blocks.1.dropout1"
  "net.blocks.1.dropout2"
  "net.norm"
  "net.head")
 (parameters
  "net.cls-token"
  "net.pos-embed"
  "net.patch-embed.proj.weight"
  "net.patch-embed.proj.bias"
  "net.blocks.0.self-attn.query.weight"
  "net.blocks.0.self-attn.query.bias"
  "net.blocks.0.self-attn.key.weight"
  "net.blocks.0.self-attn.key.bias"
  "net.blocks.0.self-attn.value.weight"
  "net.blocks.0.self-attn.value.bias"
  "net.blocks.0.self-attn.out.weight"
  "net.blocks.0.self-attn.out.bias"
  "net.blocks.0.linear1.weight"
  "net.blocks.0.linear1.bias"
  "net.blocks.0.linear2.weight"
  "net.blocks.0.linear2.bias"
  "net.blocks.0.norm1.weight"
  "net.blocks.0.norm1.bias"
  "net.blocks.0.norm2.weight"
  "net.blocks.0.norm2.bias"
  "net.blocks.1.self-attn.query.weight"
  "net.blocks.1.self-attn.query.bias"
  "net.blocks.1.self-attn.key.weight"
  "net.blocks.1.self-attn.key.bias"
  "net.blocks.1.self-attn.value.weight"
  "net.blocks.1.self-attn.value.bias"
  "net.blocks.1.self-attn.out.weight"
  "net.blocks.1.self-attn.out.bias"
  "net.blocks.1.linear1.weight"
  "net.blocks.1.linear1.bias"
  "net.blocks.1.linear2.weight"
  "net.blocks.1.linear2.bias"
  "net.blocks.1.norm1.weight"
  "net.blocks.1.norm1.bias"
  "net.blocks.1.norm2.weight"
  "net.blocks.1.norm2.bias"
  "net.norm.weight"
  "net.norm.bias"
  "net.head.weight"
  "net.head.bias")
 (state
  ("net.cls-token" (1 1 64) float32 (-0.01276124082505703 0.026344720274209976 0.02489875815808773 0.009620151482522488) 0.2934219875460258 (0.03343196585774422 -0.0002340345090487972 0.012603905983269215 -0.003436054103076458) 0.03607844596576218)
  ("net.pos-embed" (1 65 64) float32 (-0.02518390864133835 -0.01431327871978283 -0.03011852689087391 -0.0068977889604866505) 1.279469506543137 (-0.00037613912718370557 -0.011318125762045383 0.009612332098186016 0.028387611731886864) -1.8309257823041234)
  ("net.patch-embed.proj.weight" (64 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -1.7278694175911369 (0.05409583821892738 0.04426020756363869 0.05635871738195419 0.07945264130830765) 3.818883819418091)
  ("net.patch-embed.proj.bias" (64) float32 (0.1347522884607315 0.10955227166414261 -0.12629686295986176 -0.05658426135778427) 0.2790553728118539 (0.0175484586507082 -0.13960447907447815 0.028967196121811867 0.13771186769008636) 0.6593736270646862)
  ("net.blocks.0.self-attn.query.weight" (64 64) float32 (-0.022835640236735344 0.04113854467868805 -0.0021667529363185167 -0.007118819281458855) -0.006321603672404308 (0.018381770700216293 0.005185736808925867 -0.00583070982247591 -0.039634328335523605) 0.19318892864022685)
  ("net.blocks.0.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.key.weight" (64 64) float32 (0.011283841915428638 0.01361675001680851 -0.017611723393201828 -0.003990823868662119) -0.45046929513796385 (-0.024058083072304726 0.013767808675765991 -0.029132649302482605 -0.004322784952819347) 0.4020890711178611)
  ("net.blocks.0.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.value.weight" (64 64) float32 (-0.004101467784494162 -0.03789935261011124 -0.02085728384554386 -0.001777081866748631) -0.6191507613038176 (0.019003111869096756 -0.022126898169517517 0.01202054601162672 0.0020239742007106543) 1.3186076680294865)
  ("net.blocks.0.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.out.weight" (64 64) float32 (0.017246173694729805 -0.020566584542393684 -0.01675421930849552 0.00938909687101841) 0.8378056545470827 (-0.00568247539922595 -0.047344956547021866 0.002427851315587759 0.019036732614040375) 0.20316786863108283)
  ("net.blocks.0.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.linear1.weight" (256 64) float32 (0.013055788353085518 0.0023032904136925936 -0.014637620188295841 -0.01686246693134308) -1.2503506873123627 (-0.0003225205291528255 0.004135728348046541 -0.004228736273944378 0.024824973195791245) 1.4188204129597484)
  ("net.blocks.0.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.linear2.weight" (64 256) float32 (-0.0009258826030418277 -0.025646526366472244 -0.007235579192638397 -0.029615772888064384) 4.444237875557974 (-0.006766376551240683 0.00857352651655674 0.001355518470518291 0.0005953476065769792) 1.7014237304473636)
  ("net.blocks.0.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.0.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.0.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.query.weight" (64 64) float32 (0.015180704183876514 -0.027759777382016182 0.001145626767538488 0.005492629949003458) 1.4562624827290165 (0.010247200727462769 0.0026781216729432344 0.0020267735235393047 -0.0077876197174191475) 0.028977965659782556)
  ("net.blocks.1.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.key.weight" (64 64) float32 (-0.030764639377593994 -0.0228066835552454 -0.005242484621703625 -0.011175224557518959) 1.2340314482559904 (-0.029023198410868645 -0.01765790767967701 0.031781043857336044 0.0262784231454134) 0.28529625125564456)
  ("net.blocks.1.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.value.weight" (64 64) float32 (0.025687789544463158 0.006601906847208738 0.005727937910705805 0.020043615251779556) -1.176520125688512 (-0.0028911817353218794 0.014142467640340328 -0.04272577539086342 -0.006824885029345751) 0.49936349636511773)
  ("net.blocks.1.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.out.weight" (64 64) float32 (0.010936475358903408 0.0087479492649436 -0.01256504189223051 -0.0023380497004836798) -1.1117772528898513 (-0.015073003247380257 0.009963307529687881 0.009255336597561836 0.010476703755557537) 0.9280033016053183)
  ("net.blocks.1.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.linear1.weight" (256 64) float32 (4.380188329378143e-5 -0.001033241394907236 -0.0035126085858792067 -0.010840505361557007) 1.2560860791815003 (0.026863407343626022 0.021435348317027092 0.025261225178837776 -0.011582350358366966) -4.02894218854318)
  ("net.blocks.1.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.linear2.weight" (64 256) float32 (0.01195486355572939 0.007013965863734484 0.0023975088261067867 0.033781498670578) 0.2849408451839963 (0.02528364770114422 0.005177571438252926 -0.007012491580098867 0.006561412010341883) 3.173743086585237)
  ("net.blocks.1.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.head.weight" (10 64) float32 (-0.015016932971775532 0.004145510960370302 0.026434525847434998 -0.01811819337308407) -0.25149490593867085 (-0.01906248927116394 0.05621432140469551 -0.021803174167871475 -0.02665061131119728) 0.23435759895980093)
  ("net.head.bias" (10) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:total-steps" "total-steps")
  ("keyword" "#:max-lr" "max-lr")
  ("keyword" "#:augment" "augment"))
 (init-dropped
  "net"
  "augment")
 (hyper-parameters
  ("max-lr" 0.001)
  ("total-steps" 2))
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/acc"))
(torch/scribblings/examples/18-vit (CifarViT (small-vit) #:total-steps 2 #:augment (Sequential (Linear 32 32)))
 (next-draw 0.6743230819702148 0.5045015215873718)
 (hparams)
 (descendants
  "net"
  "net.patch-embed"
  "net.patch-embed.proj"
  "net.blocks"
  "net.blocks.0"
  "net.blocks.0.self-attn"
  "net.blocks.0.self-attn.query"
  "net.blocks.0.self-attn.key"
  "net.blocks.0.self-attn.value"
  "net.blocks.0.self-attn.out"
  "net.blocks.0.linear1"
  "net.blocks.0.dropout"
  "net.blocks.0.linear2"
  "net.blocks.0.norm1"
  "net.blocks.0.norm2"
  "net.blocks.0.dropout1"
  "net.blocks.0.dropout2"
  "net.blocks.1"
  "net.blocks.1.self-attn"
  "net.blocks.1.self-attn.query"
  "net.blocks.1.self-attn.key"
  "net.blocks.1.self-attn.value"
  "net.blocks.1.self-attn.out"
  "net.blocks.1.linear1"
  "net.blocks.1.dropout"
  "net.blocks.1.linear2"
  "net.blocks.1.norm1"
  "net.blocks.1.norm2"
  "net.blocks.1.dropout1"
  "net.blocks.1.dropout2"
  "net.norm"
  "net.head"
  "augment"
  "augment.0")
 (parameters
  "net.cls-token"
  "net.pos-embed"
  "net.patch-embed.proj.weight"
  "net.patch-embed.proj.bias"
  "net.blocks.0.self-attn.query.weight"
  "net.blocks.0.self-attn.query.bias"
  "net.blocks.0.self-attn.key.weight"
  "net.blocks.0.self-attn.key.bias"
  "net.blocks.0.self-attn.value.weight"
  "net.blocks.0.self-attn.value.bias"
  "net.blocks.0.self-attn.out.weight"
  "net.blocks.0.self-attn.out.bias"
  "net.blocks.0.linear1.weight"
  "net.blocks.0.linear1.bias"
  "net.blocks.0.linear2.weight"
  "net.blocks.0.linear2.bias"
  "net.blocks.0.norm1.weight"
  "net.blocks.0.norm1.bias"
  "net.blocks.0.norm2.weight"
  "net.blocks.0.norm2.bias"
  "net.blocks.1.self-attn.query.weight"
  "net.blocks.1.self-attn.query.bias"
  "net.blocks.1.self-attn.key.weight"
  "net.blocks.1.self-attn.key.bias"
  "net.blocks.1.self-attn.value.weight"
  "net.blocks.1.self-attn.value.bias"
  "net.blocks.1.self-attn.out.weight"
  "net.blocks.1.self-attn.out.bias"
  "net.blocks.1.linear1.weight"
  "net.blocks.1.linear1.bias"
  "net.blocks.1.linear2.weight"
  "net.blocks.1.linear2.bias"
  "net.blocks.1.norm1.weight"
  "net.blocks.1.norm1.bias"
  "net.blocks.1.norm2.weight"
  "net.blocks.1.norm2.bias"
  "net.norm.weight"
  "net.norm.bias"
  "net.head.weight"
  "net.head.bias"
  "augment.0.weight"
  "augment.0.bias")
 (state
  ("net.cls-token" (1 1 64) float32 (-0.01276124082505703 0.026344720274209976 0.02489875815808773 0.009620151482522488) 0.2934219875460258 (0.03343196585774422 -0.0002340345090487972 0.012603905983269215 -0.003436054103076458) 0.03607844596576218)
  ("net.pos-embed" (1 65 64) float32 (-0.02518390864133835 -0.01431327871978283 -0.03011852689087391 -0.0068977889604866505) 1.279469506543137 (-0.00037613912718370557 -0.011318125762045383 0.009612332098186016 0.028387611731886864) -1.8309257823041234)
  ("net.patch-embed.proj.weight" (64 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -1.7278694175911369 (0.05409583821892738 0.04426020756363869 0.05635871738195419 0.07945264130830765) 3.818883819418091)
  ("net.patch-embed.proj.bias" (64) float32 (0.1347522884607315 0.10955227166414261 -0.12629686295986176 -0.05658426135778427) 0.2790553728118539 (0.0175484586507082 -0.13960447907447815 0.028967196121811867 0.13771186769008636) 0.6593736270646862)
  ("net.blocks.0.self-attn.query.weight" (64 64) float32 (-0.022835640236735344 0.04113854467868805 -0.0021667529363185167 -0.007118819281458855) -0.006321603672404308 (0.018381770700216293 0.005185736808925867 -0.00583070982247591 -0.039634328335523605) 0.19318892864022685)
  ("net.blocks.0.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.key.weight" (64 64) float32 (0.011283841915428638 0.01361675001680851 -0.017611723393201828 -0.003990823868662119) -0.45046929513796385 (-0.024058083072304726 0.013767808675765991 -0.029132649302482605 -0.004322784952819347) 0.4020890711178611)
  ("net.blocks.0.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.value.weight" (64 64) float32 (-0.004101467784494162 -0.03789935261011124 -0.02085728384554386 -0.001777081866748631) -0.6191507613038176 (0.019003111869096756 -0.022126898169517517 0.01202054601162672 0.0020239742007106543) 1.3186076680294865)
  ("net.blocks.0.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.self-attn.out.weight" (64 64) float32 (0.017246173694729805 -0.020566584542393684 -0.01675421930849552 0.00938909687101841) 0.8378056545470827 (-0.00568247539922595 -0.047344956547021866 0.002427851315587759 0.019036732614040375) 0.20316786863108283)
  ("net.blocks.0.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.linear1.weight" (256 64) float32 (0.013055788353085518 0.0023032904136925936 -0.014637620188295841 -0.01686246693134308) -1.2503506873123627 (-0.0003225205291528255 0.004135728348046541 -0.004228736273944378 0.024824973195791245) 1.4188204129597484)
  ("net.blocks.0.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.linear2.weight" (64 256) float32 (-0.0009258826030418277 -0.025646526366472244 -0.007235579192638397 -0.029615772888064384) 4.444237875557974 (-0.006766376551240683 0.00857352651655674 0.001355518470518291 0.0005953476065769792) 1.7014237304473636)
  ("net.blocks.0.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.0.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.0.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.0.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.query.weight" (64 64) float32 (0.015180704183876514 -0.027759777382016182 0.001145626767538488 0.005492629949003458) 1.4562624827290165 (0.010247200727462769 0.0026781216729432344 0.0020267735235393047 -0.0077876197174191475) 0.028977965659782556)
  ("net.blocks.1.self-attn.query.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.key.weight" (64 64) float32 (-0.030764639377593994 -0.0228066835552454 -0.005242484621703625 -0.011175224557518959) 1.2340314482559904 (-0.029023198410868645 -0.01765790767967701 0.031781043857336044 0.0262784231454134) 0.28529625125564456)
  ("net.blocks.1.self-attn.key.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.value.weight" (64 64) float32 (0.025687789544463158 0.006601906847208738 0.005727937910705805 0.020043615251779556) -1.176520125688512 (-0.0028911817353218794 0.014142467640340328 -0.04272577539086342 -0.006824885029345751) 0.49936349636511773)
  ("net.blocks.1.self-attn.value.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.self-attn.out.weight" (64 64) float32 (0.010936475358903408 0.0087479492649436 -0.01256504189223051 -0.0023380497004836798) -1.1117772528898513 (-0.015073003247380257 0.009963307529687881 0.009255336597561836 0.010476703755557537) 0.9280033016053183)
  ("net.blocks.1.self-attn.out.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.linear1.weight" (256 64) float32 (4.380188329378143e-5 -0.001033241394907236 -0.0035126085858792067 -0.010840505361557007) 1.2560860791815003 (0.026863407343626022 0.021435348317027092 0.025261225178837776 -0.011582350358366966) -4.02894218854318)
  ("net.blocks.1.linear1.bias" (256) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.linear2.weight" (64 256) float32 (0.01195486355572939 0.007013965863734484 0.0023975088261067867 0.033781498670578) 0.2849408451839963 (0.02528364770114422 0.005177571438252926 -0.007012491580098867 0.006561412010341883) 3.173743086585237)
  ("net.blocks.1.linear2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.norm1.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.1.norm1.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.blocks.1.norm2.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.blocks.1.norm2.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.norm.weight" (64) float32 (1.0 1.0 1.0 1.0) 64.0 (1.0 1.0 1.0 1.0) 1.1461195680727136)
  ("net.norm.bias" (64) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.head.weight" (10 64) float32 (-0.015016932971775532 0.004145510960370302 0.026434525847434998 -0.01811819337308407) -0.25149490593867085 (-0.01906248927116394 0.05621432140469551 -0.021803174167871475 -0.02665061131119728) 0.23435759895980093)
  ("net.head.bias" (10) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("augment.0.weight" (32 32) float32 (0.08572359383106232 -0.10813741385936737 0.15762145817279816 -0.1700454205274582) -0.11293871390807908 (-0.06348194181919098 0.009772125631570816 0.10928835719823837 0.12107940018177032) 2.9525802774895062)
  ("augment.0.bias" (32) float32 (-0.10866713523864746 0.10262506455183029 0.125925213098526 -0.04495791718363762) -0.40135559625923634 (0.07088389992713928 -0.11238376796245575 -0.07858201861381531 -0.11628036946058273) 0.28947565512892964))
 (frozen)
 (evaluating)
 (init-formals
  ("positional" "net")
  ("keyword" "#:total-steps" "total-steps")
  ("keyword" "#:max-lr" "max-lr")
  ("keyword" "#:augment" "augment"))
 (init-dropped
  "net"
  "augment")
 (hyper-parameters
  ("max-lr" 0.001)
  ("total-steps" 2))
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/acc"))
(torch/scribblings/examples/19-dino (dino-net small-config)
 (next-draw 0.24229609966278076 -0.3042697012424469)
 (hparams)
 (descendants
  "backbone"
  "backbone.patch-embed"
  "backbone.patch-embed.proj"
  "backbone.blocks"
  "backbone.blocks.0"
  "backbone.blocks.0.self-attn"
  "backbone.blocks.0.self-attn.query"
  "backbone.blocks.0.self-attn.key"
  "backbone.blocks.0.self-attn.value"
  "backbone.blocks.0.self-attn.out"
  "backbone.blocks.0.linear1"
  "backbone.blocks.0.dropout"
  "backbone.blocks.0.linear2"
  "backbone.blocks.0.norm1"
  "backbone.blocks.0.norm2"
  "backbone.blocks.0.dropout1"
  "backbone.blocks.0.dropout2"
  "backbone.blocks.1"
  "backbone.blocks.1.self-attn"
  "backbone.blocks.1.self-attn.query"
  "backbone.blocks.1.self-attn.key"
  "backbone.blocks.1.self-attn.value"
  "backbone.blocks.1.self-attn.out"
  "backbone.blocks.1.linear1"
  "backbone.blocks.1.dropout"
  "backbone.blocks.1.linear2"
  "backbone.blocks.1.norm1"
  "backbone.blocks.1.norm2"
  "backbone.blocks.1.dropout1"
  "backbone.blocks.1.dropout2"
  "backbone.norm"
  "head"
  "head.mlp"
  "head.mlp.0"
  "head.mlp.1"
  "head.mlp.2"
  "head.mlp.3"
  "head.mlp.4"
  "head.last-layer")
 (parameters
  "backbone.cls-token"
  "backbone.pos-embed"
  "backbone.patch-embed.proj.weight"
  "backbone.patch-embed.proj.bias"
  "backbone.blocks.0.self-attn.query.weight"
  "backbone.blocks.0.self-attn.query.bias"
  "backbone.blocks.0.self-attn.key.weight"
  "backbone.blocks.0.self-attn.key.bias"
  "backbone.blocks.0.self-attn.value.weight"
  "backbone.blocks.0.self-attn.value.bias"
  "backbone.blocks.0.self-attn.out.weight"
  "backbone.blocks.0.self-attn.out.bias"
  "backbone.blocks.0.linear1.weight"
  "backbone.blocks.0.linear1.bias"
  "backbone.blocks.0.linear2.weight"
  "backbone.blocks.0.linear2.bias"
  "backbone.blocks.0.norm1.weight"
  "backbone.blocks.0.norm1.bias"
  "backbone.blocks.0.norm2.weight"
  "backbone.blocks.0.norm2.bias"
  "backbone.blocks.1.self-attn.query.weight"
  "backbone.blocks.1.self-attn.query.bias"
  "backbone.blocks.1.self-attn.key.weight"
  "backbone.blocks.1.self-attn.key.bias"
  "backbone.blocks.1.self-attn.value.weight"
  "backbone.blocks.1.self-attn.value.bias"
  "backbone.blocks.1.self-attn.out.weight"
  "backbone.blocks.1.self-attn.out.bias"
  "backbone.blocks.1.linear1.weight"
  "backbone.blocks.1.linear1.bias"
  "backbone.blocks.1.linear2.weight"
  "backbone.blocks.1.linear2.bias"
  "backbone.blocks.1.norm1.weight"
  "backbone.blocks.1.norm1.bias"
  "backbone.blocks.1.norm2.weight"
  "backbone.blocks.1.norm2.bias"
  "backbone.norm.weight"
  "backbone.norm.bias"
  "head.mlp.0.weight"
  "head.mlp.0.bias"
  "head.mlp.2.weight"
  "head.mlp.2.bias"
  "head.mlp.4.weight"
  "head.mlp.4.bias"
  "head.last-layer.v")
 (state
  ("backbone.cls-token" (1 1 8) float32 (0.013847876340150833 -0.011289815418422222 0.049627918750047684 -0.03339359164237976) -0.01692439359612763 (-0.005562358535826206 0.003467538161203265 -0.027828024700284004 -0.005793936550617218) -0.006313427848538455)
  ("backbone.pos-embed" (1 65 8) float32 (0.0013724035816267133 -0.014293264597654343 0.017321385443210602 -0.013315597549080849) -0.45676819620712195 (-0.022189060226082802 -0.025084270164370537 -0.00969874020665884 -0.002377535682171583) -0.36683383147221205)
  ("backbone.patch-embed.proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("backbone.patch-embed.proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041)
  ("backbone.blocks.0.self-attn.query.weight" (8 8) float32 (-0.004821470472961664 0.012996836565434933 0.0360451340675354 0.006794509012252092) -0.1019438180810539 (0.01758476160466671 -0.016106432303786278 -0.002678539138287306 0.01724732667207718) -0.08459536789243052)
  ("backbone.blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.self-attn.key.weight" (8 8) float32 (0.007070091087371111 -0.016869261860847473 -0.002901658648625016 0.0016024416545405984) -0.28778827034693677 (-0.014996524900197983 3.2447947887703776e-5 -0.026401938870549202 0.01473039947450161) -0.02564458124131988)
  ("backbone.blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.self-attn.value.weight" (8 8) float32 (0.009363755583763123 -0.00945789460092783 0.02042151615023613 0.040496133267879486) 0.23966693725378718 (-0.006944792810827494 0.020644450560212135 -0.01371657196432352 -0.0020860873628407717) 0.06119661503974063)
  ("backbone.blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.self-attn.out.weight" (8 8) float32 (0.02049240469932556 0.008029744029045105 -0.0152429835870862 -0.0034618701320141554) -0.04898327512637479 (0.003975579049438238 0.03387424349784851 0.015094184316694736 0.0027147296350449324) 0.10322407924068308)
  ("backbone.blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.linear1.weight" (32 8) float32 (-0.015123235061764717 0.042726486921310425 0.036039259284734726 -0.02537528984248638) -0.42846256597294996 (0.012573447078466415 -0.013774239458143711 -0.02295137383043766 0.013715192675590515) 0.3183023382671214)
  ("backbone.blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.linear2.weight" (8 32) float32 (-0.0005868854932487011 -0.03437648341059685 -0.0058854613453149796 0.03075380250811577) -0.0021367947847465985 (-0.013396456837654114 0.002567405579611659 0.0016095963073894382 0.007453586906194687) 0.11842085304656451)
  ("backbone.blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("backbone.blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("backbone.blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.self-attn.query.weight" (8 8) float32 (-0.0009285369887948036 -0.014653044752776623 -0.00791579857468605 0.0002518753462936729) -0.20168059278512374 (-0.0034006135538220406 -0.029130151495337486 0.009337527677416801 -0.013062363490462303) 0.10464627599995928)
  ("backbone.blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.self-attn.key.weight" (8 8) float32 (0.008251085877418518 0.009932954795658588 0.04820946604013443 -0.01793515682220459) 0.27795816051366273 (0.004201325587928295 -0.02451663464307785 0.010553423315286636 0.0010345656191930175) 0.06875363667775784)
  ("backbone.blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.self-attn.value.weight" (8 8) float32 (0.01611115224659443 -0.002418350661173463 -0.011249595321714878 0.016243774443864822) 0.08034168788435636 (0.014891322702169418 -0.02895345166325569 -0.0006996311130933464 0.006265715695917606) 0.10527163985718233)
  ("backbone.blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.self-attn.out.weight" (8 8) float32 (0.003906631842255592 0.012852341867983341 -0.006210146471858025 -0.007594305090606213) -0.13728380581596866 (0.02598205767571926 -0.007571460213512182 0.027218159288167953 0.018110282719135284) 0.10815275671324995)
  ("backbone.blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.linear1.weight" (32 8) float32 (0.003874677699059248 -0.017358647659420967 -0.010514135472476482 0.013863638043403625) -0.04737221407231118 (-0.02508063055574894 -0.017930811271071434 -0.018605193123221397 -0.019496647641062737) -0.02966093602929218)
  ("backbone.blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.linear2.weight" (8 32) float32 (-0.008964159525930882 0.015278860926628113 -0.013282351195812225 -0.011402728036046028) -0.37905345812032465 (0.0004667866451200098 0.015880243852734566 0.0032770629040896893 0.012046552263200283) -0.045800411018212334)
  ("backbone.blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("backbone.blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("backbone.blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("backbone.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("backbone.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.mlp.0.weight" (16 8) float32 (-0.013900754041969776 0.024505818262696266 0.01809561997652054 0.014816644601523876) -0.6248630679615417 (-0.030744122341275215 -0.007011275738477707 -0.03136998042464256 -0.01629115268588066) 0.1531459970509466)
  ("head.mlp.0.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.mlp.2.weight" (16 16) float32 (0.014446327462792397 -0.017076797783374786 -0.006086183711886406 -0.0073559158481657505) 0.029232770999897184 (-0.01672280766069889 0.004214828368276358 -0.01530345156788826 0.022893279790878296) -0.10255472641368829)
  ("head.mlp.2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.mlp.4.weight" (8 16) float32 (-0.003379340749233961 0.016374705359339714 0.0034657898359000683 0.037864360958337784) -0.12965913458901923 (-0.003161747008562088 -0.0037332563661038876 -0.0013129562139511108 0.024577971547842026) -0.32560442921554117)
  ("head.mlp.4.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("head.last-layer.v" (16 8) float32 (0.021693699061870575 -0.13652852177619934 -0.21607129275798798 0.19582971930503845) 1.6708252332173288 (0.20450864732265472 0.1596813052892685 -0.029080398380756378 0.008375589735805988) 0.7644654957851051))
 (frozen)
 (evaluating))
(torch/scribblings/examples/19-dino (Dino small-config #:epochs 2 #:epoch-steps 2)
 (next-draw 0.24229609966278076 -0.3042697012424469)
 (hparams
  (momentum 0.996)
  (teacher-temp 0.04))
 (descendants
  "student"
  "student.backbone"
  "student.backbone.patch-embed"
  "student.backbone.patch-embed.proj"
  "student.backbone.blocks"
  "student.backbone.blocks.0"
  "student.backbone.blocks.0.self-attn"
  "student.backbone.blocks.0.self-attn.query"
  "student.backbone.blocks.0.self-attn.key"
  "student.backbone.blocks.0.self-attn.value"
  "student.backbone.blocks.0.self-attn.out"
  "student.backbone.blocks.0.linear1"
  "student.backbone.blocks.0.dropout"
  "student.backbone.blocks.0.linear2"
  "student.backbone.blocks.0.norm1"
  "student.backbone.blocks.0.norm2"
  "student.backbone.blocks.0.dropout1"
  "student.backbone.blocks.0.dropout2"
  "student.backbone.blocks.1"
  "student.backbone.blocks.1.self-attn"
  "student.backbone.blocks.1.self-attn.query"
  "student.backbone.blocks.1.self-attn.key"
  "student.backbone.blocks.1.self-attn.value"
  "student.backbone.blocks.1.self-attn.out"
  "student.backbone.blocks.1.linear1"
  "student.backbone.blocks.1.dropout"
  "student.backbone.blocks.1.linear2"
  "student.backbone.blocks.1.norm1"
  "student.backbone.blocks.1.norm2"
  "student.backbone.blocks.1.dropout1"
  "student.backbone.blocks.1.dropout2"
  "student.backbone.norm"
  "student.head"
  "student.head.mlp"
  "student.head.mlp.0"
  "student.head.mlp.1"
  "student.head.mlp.2"
  "student.head.mlp.3"
  "student.head.mlp.4"
  "student.head.last-layer"
  "teacher"
  "teacher.backbone"
  "teacher.backbone.patch-embed"
  "teacher.backbone.patch-embed.proj"
  "teacher.backbone.blocks"
  "teacher.backbone.blocks.0"
  "teacher.backbone.blocks.0.self-attn"
  "teacher.backbone.blocks.0.self-attn.query"
  "teacher.backbone.blocks.0.self-attn.key"
  "teacher.backbone.blocks.0.self-attn.value"
  "teacher.backbone.blocks.0.self-attn.out"
  "teacher.backbone.blocks.0.linear1"
  "teacher.backbone.blocks.0.dropout"
  "teacher.backbone.blocks.0.linear2"
  "teacher.backbone.blocks.0.norm1"
  "teacher.backbone.blocks.0.norm2"
  "teacher.backbone.blocks.0.dropout1"
  "teacher.backbone.blocks.0.dropout2"
  "teacher.backbone.blocks.1"
  "teacher.backbone.blocks.1.self-attn"
  "teacher.backbone.blocks.1.self-attn.query"
  "teacher.backbone.blocks.1.self-attn.key"
  "teacher.backbone.blocks.1.self-attn.value"
  "teacher.backbone.blocks.1.self-attn.out"
  "teacher.backbone.blocks.1.linear1"
  "teacher.backbone.blocks.1.dropout"
  "teacher.backbone.blocks.1.linear2"
  "teacher.backbone.blocks.1.norm1"
  "teacher.backbone.blocks.1.norm2"
  "teacher.backbone.blocks.1.dropout1"
  "teacher.backbone.blocks.1.dropout2"
  "teacher.backbone.norm"
  "teacher.head"
  "teacher.head.mlp"
  "teacher.head.mlp.0"
  "teacher.head.mlp.1"
  "teacher.head.mlp.2"
  "teacher.head.mlp.3"
  "teacher.head.mlp.4"
  "teacher.head.last-layer")
 (parameters
  "student.backbone.cls-token"
  "student.backbone.pos-embed"
  "student.backbone.patch-embed.proj.weight"
  "student.backbone.patch-embed.proj.bias"
  "student.backbone.blocks.0.self-attn.query.weight"
  "student.backbone.blocks.0.self-attn.query.bias"
  "student.backbone.blocks.0.self-attn.key.weight"
  "student.backbone.blocks.0.self-attn.key.bias"
  "student.backbone.blocks.0.self-attn.value.weight"
  "student.backbone.blocks.0.self-attn.value.bias"
  "student.backbone.blocks.0.self-attn.out.weight"
  "student.backbone.blocks.0.self-attn.out.bias"
  "student.backbone.blocks.0.linear1.weight"
  "student.backbone.blocks.0.linear1.bias"
  "student.backbone.blocks.0.linear2.weight"
  "student.backbone.blocks.0.linear2.bias"
  "student.backbone.blocks.0.norm1.weight"
  "student.backbone.blocks.0.norm1.bias"
  "student.backbone.blocks.0.norm2.weight"
  "student.backbone.blocks.0.norm2.bias"
  "student.backbone.blocks.1.self-attn.query.weight"
  "student.backbone.blocks.1.self-attn.query.bias"
  "student.backbone.blocks.1.self-attn.key.weight"
  "student.backbone.blocks.1.self-attn.key.bias"
  "student.backbone.blocks.1.self-attn.value.weight"
  "student.backbone.blocks.1.self-attn.value.bias"
  "student.backbone.blocks.1.self-attn.out.weight"
  "student.backbone.blocks.1.self-attn.out.bias"
  "student.backbone.blocks.1.linear1.weight"
  "student.backbone.blocks.1.linear1.bias"
  "student.backbone.blocks.1.linear2.weight"
  "student.backbone.blocks.1.linear2.bias"
  "student.backbone.blocks.1.norm1.weight"
  "student.backbone.blocks.1.norm1.bias"
  "student.backbone.blocks.1.norm2.weight"
  "student.backbone.blocks.1.norm2.bias"
  "student.backbone.norm.weight"
  "student.backbone.norm.bias"
  "student.head.mlp.0.weight"
  "student.head.mlp.0.bias"
  "student.head.mlp.2.weight"
  "student.head.mlp.2.bias"
  "student.head.mlp.4.weight"
  "student.head.mlp.4.bias"
  "student.head.last-layer.v"
  "teacher.backbone.cls-token"
  "teacher.backbone.pos-embed"
  "teacher.backbone.patch-embed.proj.weight"
  "teacher.backbone.patch-embed.proj.bias"
  "teacher.backbone.blocks.0.self-attn.query.weight"
  "teacher.backbone.blocks.0.self-attn.query.bias"
  "teacher.backbone.blocks.0.self-attn.key.weight"
  "teacher.backbone.blocks.0.self-attn.key.bias"
  "teacher.backbone.blocks.0.self-attn.value.weight"
  "teacher.backbone.blocks.0.self-attn.value.bias"
  "teacher.backbone.blocks.0.self-attn.out.weight"
  "teacher.backbone.blocks.0.self-attn.out.bias"
  "teacher.backbone.blocks.0.linear1.weight"
  "teacher.backbone.blocks.0.linear1.bias"
  "teacher.backbone.blocks.0.linear2.weight"
  "teacher.backbone.blocks.0.linear2.bias"
  "teacher.backbone.blocks.0.norm1.weight"
  "teacher.backbone.blocks.0.norm1.bias"
  "teacher.backbone.blocks.0.norm2.weight"
  "teacher.backbone.blocks.0.norm2.bias"
  "teacher.backbone.blocks.1.self-attn.query.weight"
  "teacher.backbone.blocks.1.self-attn.query.bias"
  "teacher.backbone.blocks.1.self-attn.key.weight"
  "teacher.backbone.blocks.1.self-attn.key.bias"
  "teacher.backbone.blocks.1.self-attn.value.weight"
  "teacher.backbone.blocks.1.self-attn.value.bias"
  "teacher.backbone.blocks.1.self-attn.out.weight"
  "teacher.backbone.blocks.1.self-attn.out.bias"
  "teacher.backbone.blocks.1.linear1.weight"
  "teacher.backbone.blocks.1.linear1.bias"
  "teacher.backbone.blocks.1.linear2.weight"
  "teacher.backbone.blocks.1.linear2.bias"
  "teacher.backbone.blocks.1.norm1.weight"
  "teacher.backbone.blocks.1.norm1.bias"
  "teacher.backbone.blocks.1.norm2.weight"
  "teacher.backbone.blocks.1.norm2.bias"
  "teacher.backbone.norm.weight"
  "teacher.backbone.norm.bias"
  "teacher.head.mlp.0.weight"
  "teacher.head.mlp.0.bias"
  "teacher.head.mlp.2.weight"
  "teacher.head.mlp.2.bias"
  "teacher.head.mlp.4.weight"
  "teacher.head.mlp.4.bias"
  "teacher.head.last-layer.v")
 (state
  ("student.backbone.cls-token" (1 1 8) float32 (0.013847876340150833 -0.011289815418422222 0.049627918750047684 -0.03339359164237976) -0.01692439359612763 (-0.005562358535826206 0.003467538161203265 -0.027828024700284004 -0.005793936550617218) -0.006313427848538455)
  ("student.backbone.pos-embed" (1 65 8) float32 (0.0013724035816267133 -0.014293264597654343 0.017321385443210602 -0.013315597549080849) -0.45676819620712195 (-0.022189060226082802 -0.025084270164370537 -0.00969874020665884 -0.002377535682171583) -0.36683383147221205)
  ("student.backbone.patch-embed.proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("student.backbone.patch-embed.proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041)
  ("student.backbone.blocks.0.self-attn.query.weight" (8 8) float32 (-0.004821470472961664 0.012996836565434933 0.0360451340675354 0.006794509012252092) -0.1019438180810539 (0.01758476160466671 -0.016106432303786278 -0.002678539138287306 0.01724732667207718) -0.08459536789243052)
  ("student.backbone.blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.key.weight" (8 8) float32 (0.007070091087371111 -0.016869261860847473 -0.002901658648625016 0.0016024416545405984) -0.28778827034693677 (-0.014996524900197983 3.2447947887703776e-5 -0.026401938870549202 0.01473039947450161) -0.02564458124131988)
  ("student.backbone.blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.value.weight" (8 8) float32 (0.009363755583763123 -0.00945789460092783 0.02042151615023613 0.040496133267879486) 0.23966693725378718 (-0.006944792810827494 0.020644450560212135 -0.01371657196432352 -0.0020860873628407717) 0.06119661503974063)
  ("student.backbone.blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.out.weight" (8 8) float32 (0.02049240469932556 0.008029744029045105 -0.0152429835870862 -0.0034618701320141554) -0.04898327512637479 (0.003975579049438238 0.03387424349784851 0.015094184316694736 0.0027147296350449324) 0.10322407924068308)
  ("student.backbone.blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.linear1.weight" (32 8) float32 (-0.015123235061764717 0.042726486921310425 0.036039259284734726 -0.02537528984248638) -0.42846256597294996 (0.012573447078466415 -0.013774239458143711 -0.02295137383043766 0.013715192675590515) 0.3183023382671214)
  ("student.backbone.blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.linear2.weight" (8 32) float32 (-0.0005868854932487011 -0.03437648341059685 -0.0058854613453149796 0.03075380250811577) -0.0021367947847465985 (-0.013396456837654114 0.002567405579611659 0.0016095963073894382 0.007453586906194687) 0.11842085304656451)
  ("student.backbone.blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.query.weight" (8 8) float32 (-0.0009285369887948036 -0.014653044752776623 -0.00791579857468605 0.0002518753462936729) -0.20168059278512374 (-0.0034006135538220406 -0.029130151495337486 0.009337527677416801 -0.013062363490462303) 0.10464627599995928)
  ("student.backbone.blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.key.weight" (8 8) float32 (0.008251085877418518 0.009932954795658588 0.04820946604013443 -0.01793515682220459) 0.27795816051366273 (0.004201325587928295 -0.02451663464307785 0.010553423315286636 0.0010345656191930175) 0.06875363667775784)
  ("student.backbone.blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.value.weight" (8 8) float32 (0.01611115224659443 -0.002418350661173463 -0.011249595321714878 0.016243774443864822) 0.08034168788435636 (0.014891322702169418 -0.02895345166325569 -0.0006996311130933464 0.006265715695917606) 0.10527163985718233)
  ("student.backbone.blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.out.weight" (8 8) float32 (0.003906631842255592 0.012852341867983341 -0.006210146471858025 -0.007594305090606213) -0.13728380581596866 (0.02598205767571926 -0.007571460213512182 0.027218159288167953 0.018110282719135284) 0.10815275671324995)
  ("student.backbone.blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.linear1.weight" (32 8) float32 (0.003874677699059248 -0.017358647659420967 -0.010514135472476482 0.013863638043403625) -0.04737221407231118 (-0.02508063055574894 -0.017930811271071434 -0.018605193123221397 -0.019496647641062737) -0.02966093602929218)
  ("student.backbone.blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.linear2.weight" (8 32) float32 (-0.008964159525930882 0.015278860926628113 -0.013282351195812225 -0.011402728036046028) -0.37905345812032465 (0.0004667866451200098 0.015880243852734566 0.0032770629040896893 0.012046552263200283) -0.045800411018212334)
  ("student.backbone.blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.0.weight" (16 8) float32 (-0.013900754041969776 0.024505818262696266 0.01809561997652054 0.014816644601523876) -0.6248630679615417 (-0.030744122341275215 -0.007011275738477707 -0.03136998042464256 -0.01629115268588066) 0.1531459970509466)
  ("student.head.mlp.0.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.2.weight" (16 16) float32 (0.014446327462792397 -0.017076797783374786 -0.006086183711886406 -0.0073559158481657505) 0.029232770999897184 (-0.01672280766069889 0.004214828368276358 -0.01530345156788826 0.022893279790878296) -0.10255472641368829)
  ("student.head.mlp.2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.4.weight" (8 16) float32 (-0.003379340749233961 0.016374705359339714 0.0034657898359000683 0.037864360958337784) -0.12965913458901923 (-0.003161747008562088 -0.0037332563661038876 -0.0013129562139511108 0.024577971547842026) -0.32560442921554117)
  ("student.head.mlp.4.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.last-layer.v" (16 8) float32 (0.021693699061870575 -0.13652852177619934 -0.21607129275798798 0.19582971930503845) 1.6708252332173288 (0.20450864732265472 0.1596813052892685 -0.029080398380756378 0.008375589735805988) 0.7644654957851051)
  ("teacher.backbone.cls-token" (1 1 8) float32 (0.013847876340150833 -0.011289815418422222 0.049627918750047684 -0.03339359164237976) -0.01692439359612763 (-0.005562358535826206 0.003467538161203265 -0.027828024700284004 -0.005793936550617218) -0.006313427848538455)
  ("teacher.backbone.pos-embed" (1 65 8) float32 (0.0013724035816267133 -0.014293264597654343 0.017321385443210602 -0.013315597549080849) -0.45676819620712195 (-0.022189060226082802 -0.025084270164370537 -0.00969874020665884 -0.002377535682171583) -0.36683383147221205)
  ("teacher.backbone.patch-embed.proj.weight" (8 3 4 4) float32 (-0.0010806294158101082 0.07742895931005478 -0.11879633367061615 -0.10622365027666092) -0.8291632913023932 (0.12834301590919495 -0.03695950657129288 0.06350883096456528 0.12859472632408142) 2.148159680996362)
  ("teacher.backbone.patch-embed.proj.bias" (8) float32 (0.04774957522749901 0.14429084956645966 0.07486254721879959 0.08972720056772232) 0.3574853092432022 (-0.050517015159130096 0.06925713270902634 0.0165853314101696 -0.03447031229734421) 0.04833043705236041)
  ("teacher.backbone.blocks.0.self-attn.query.weight" (8 8) float32 (-0.004821470472961664 0.012996836565434933 0.0360451340675354 0.006794509012252092) -0.1019438180810539 (0.01758476160466671 -0.016106432303786278 -0.002678539138287306 0.01724732667207718) -0.08459536789243052)
  ("teacher.backbone.blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.key.weight" (8 8) float32 (0.007070091087371111 -0.016869261860847473 -0.002901658648625016 0.0016024416545405984) -0.28778827034693677 (-0.014996524900197983 3.2447947887703776e-5 -0.026401938870549202 0.01473039947450161) -0.02564458124131988)
  ("teacher.backbone.blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.value.weight" (8 8) float32 (0.009363755583763123 -0.00945789460092783 0.02042151615023613 0.040496133267879486) 0.23966693725378718 (-0.006944792810827494 0.020644450560212135 -0.01371657196432352 -0.0020860873628407717) 0.06119661503974063)
  ("teacher.backbone.blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.out.weight" (8 8) float32 (0.02049240469932556 0.008029744029045105 -0.0152429835870862 -0.0034618701320141554) -0.04898327512637479 (0.003975579049438238 0.03387424349784851 0.015094184316694736 0.0027147296350449324) 0.10322407924068308)
  ("teacher.backbone.blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.linear1.weight" (32 8) float32 (-0.015123235061764717 0.042726486921310425 0.036039259284734726 -0.02537528984248638) -0.42846256597294996 (0.012573447078466415 -0.013774239458143711 -0.02295137383043766 0.013715192675590515) 0.3183023382671214)
  ("teacher.backbone.blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.linear2.weight" (8 32) float32 (-0.0005868854932487011 -0.03437648341059685 -0.0058854613453149796 0.03075380250811577) -0.0021367947847465985 (-0.013396456837654114 0.002567405579611659 0.0016095963073894382 0.007453586906194687) 0.11842085304656451)
  ("teacher.backbone.blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.query.weight" (8 8) float32 (-0.0009285369887948036 -0.014653044752776623 -0.00791579857468605 0.0002518753462936729) -0.20168059278512374 (-0.0034006135538220406 -0.029130151495337486 0.009337527677416801 -0.013062363490462303) 0.10464627599995928)
  ("teacher.backbone.blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.key.weight" (8 8) float32 (0.008251085877418518 0.009932954795658588 0.04820946604013443 -0.01793515682220459) 0.27795816051366273 (0.004201325587928295 -0.02451663464307785 0.010553423315286636 0.0010345656191930175) 0.06875363667775784)
  ("teacher.backbone.blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.value.weight" (8 8) float32 (0.01611115224659443 -0.002418350661173463 -0.011249595321714878 0.016243774443864822) 0.08034168788435636 (0.014891322702169418 -0.02895345166325569 -0.0006996311130933464 0.006265715695917606) 0.10527163985718233)
  ("teacher.backbone.blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.out.weight" (8 8) float32 (0.003906631842255592 0.012852341867983341 -0.006210146471858025 -0.007594305090606213) -0.13728380581596866 (0.02598205767571926 -0.007571460213512182 0.027218159288167953 0.018110282719135284) 0.10815275671324995)
  ("teacher.backbone.blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.linear1.weight" (32 8) float32 (0.003874677699059248 -0.017358647659420967 -0.010514135472476482 0.013863638043403625) -0.04737221407231118 (-0.02508063055574894 -0.017930811271071434 -0.018605193123221397 -0.019496647641062737) -0.02966093602929218)
  ("teacher.backbone.blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.linear2.weight" (8 32) float32 (-0.008964159525930882 0.015278860926628113 -0.013282351195812225 -0.011402728036046028) -0.37905345812032465 (0.0004667866451200098 0.015880243852734566 0.0032770629040896893 0.012046552263200283) -0.045800411018212334)
  ("teacher.backbone.blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.0.weight" (16 8) float32 (-0.013900754041969776 0.024505818262696266 0.01809561997652054 0.014816644601523876) -0.6248630679615417 (-0.030744122341275215 -0.007011275738477707 -0.03136998042464256 -0.01629115268588066) 0.1531459970509466)
  ("teacher.head.mlp.0.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.2.weight" (16 16) float32 (0.014446327462792397 -0.017076797783374786 -0.006086183711886406 -0.0073559158481657505) 0.029232770999897184 (-0.01672280766069889 0.004214828368276358 -0.01530345156788826 0.022893279790878296) -0.10255472641368829)
  ("teacher.head.mlp.2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.4.weight" (8 16) float32 (-0.003379340749233961 0.016374705359339714 0.0034657898359000683 0.037864360958337784) -0.12965913458901923 (-0.003161747008562088 -0.0037332563661038876 -0.0013129562139511108 0.024577971547842026) -0.32560442921554117)
  ("teacher.head.mlp.4.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.last-layer.v" (16 8) float32 (0.021693699061870575 -0.13652852177619934 -0.21607129275798798 0.19582971930503845) 1.6708252332173288 (0.20450864732265472 0.1596813052892685 -0.029080398380756378 0.008375589735805988) 0.7644654957851051)
  ("center" (1 16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen
  "teacher.backbone.cls-token"
  "teacher.backbone.pos-embed"
  "teacher.backbone.patch-embed.proj.weight"
  "teacher.backbone.patch-embed.proj.bias"
  "teacher.backbone.blocks.0.self-attn.query.weight"
  "teacher.backbone.blocks.0.self-attn.query.bias"
  "teacher.backbone.blocks.0.self-attn.key.weight"
  "teacher.backbone.blocks.0.self-attn.key.bias"
  "teacher.backbone.blocks.0.self-attn.value.weight"
  "teacher.backbone.blocks.0.self-attn.value.bias"
  "teacher.backbone.blocks.0.self-attn.out.weight"
  "teacher.backbone.blocks.0.self-attn.out.bias"
  "teacher.backbone.blocks.0.linear1.weight"
  "teacher.backbone.blocks.0.linear1.bias"
  "teacher.backbone.blocks.0.linear2.weight"
  "teacher.backbone.blocks.0.linear2.bias"
  "teacher.backbone.blocks.0.norm1.weight"
  "teacher.backbone.blocks.0.norm1.bias"
  "teacher.backbone.blocks.0.norm2.weight"
  "teacher.backbone.blocks.0.norm2.bias"
  "teacher.backbone.blocks.1.self-attn.query.weight"
  "teacher.backbone.blocks.1.self-attn.query.bias"
  "teacher.backbone.blocks.1.self-attn.key.weight"
  "teacher.backbone.blocks.1.self-attn.key.bias"
  "teacher.backbone.blocks.1.self-attn.value.weight"
  "teacher.backbone.blocks.1.self-attn.value.bias"
  "teacher.backbone.blocks.1.self-attn.out.weight"
  "teacher.backbone.blocks.1.self-attn.out.bias"
  "teacher.backbone.blocks.1.linear1.weight"
  "teacher.backbone.blocks.1.linear1.bias"
  "teacher.backbone.blocks.1.linear2.weight"
  "teacher.backbone.blocks.1.linear2.bias"
  "teacher.backbone.blocks.1.norm1.weight"
  "teacher.backbone.blocks.1.norm1.bias"
  "teacher.backbone.blocks.1.norm2.weight"
  "teacher.backbone.blocks.1.norm2.bias"
  "teacher.backbone.norm.weight"
  "teacher.backbone.norm.bias"
  "teacher.head.mlp.0.weight"
  "teacher.head.mlp.0.bias"
  "teacher.head.mlp.2.weight"
  "teacher.head.mlp.2.bias"
  "teacher.head.mlp.4.weight"
  "teacher.head.mlp.4.bias"
  "teacher.head.last-layer.v")
 (evaluating)
 (init-formals
  ("positional" "config")
  ("keyword" "#:epochs" "epochs")
  ("keyword" "#:epoch-steps" "epoch-steps")
  ("keyword" "#:views" "make-views"))
 (init-dropped)
 (hyper-parameters
  ("config" ((batch . 64) (bottleneck . 8) (depth . 2) (head-width . 16) (heads . 2) (lr . 0.04) (patch . 4) (prototypes . 16) (temp-epochs . 2) (warmup-epochs . 1) (width . 8)))
  ("epoch-steps" 2)
  ("epochs" 2)
  ("make-views" #f))
 (callbacks)
 (metrics
  "train/feature-std"
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "train/mean-entropy"
  "train/teacher-entropy"))
(torch/scribblings/examples/19-dino (Dino small-config #:epochs 2 #:epoch-steps 2 #:views (procedure->Layer dino-views #:children (list (cons "net" (Linear 2 2)))))
 (next-draw -0.4330088198184967 -0.2959335148334503)
 (hparams
  (momentum 0.996)
  (teacher-temp 0.04))
 (descendants
  "student"
  "student.backbone"
  "student.backbone.patch-embed"
  "student.backbone.patch-embed.proj"
  "student.backbone.blocks"
  "student.backbone.blocks.0"
  "student.backbone.blocks.0.self-attn"
  "student.backbone.blocks.0.self-attn.query"
  "student.backbone.blocks.0.self-attn.key"
  "student.backbone.blocks.0.self-attn.value"
  "student.backbone.blocks.0.self-attn.out"
  "student.backbone.blocks.0.linear1"
  "student.backbone.blocks.0.dropout"
  "student.backbone.blocks.0.linear2"
  "student.backbone.blocks.0.norm1"
  "student.backbone.blocks.0.norm2"
  "student.backbone.blocks.0.dropout1"
  "student.backbone.blocks.0.dropout2"
  "student.backbone.blocks.1"
  "student.backbone.blocks.1.self-attn"
  "student.backbone.blocks.1.self-attn.query"
  "student.backbone.blocks.1.self-attn.key"
  "student.backbone.blocks.1.self-attn.value"
  "student.backbone.blocks.1.self-attn.out"
  "student.backbone.blocks.1.linear1"
  "student.backbone.blocks.1.dropout"
  "student.backbone.blocks.1.linear2"
  "student.backbone.blocks.1.norm1"
  "student.backbone.blocks.1.norm2"
  "student.backbone.blocks.1.dropout1"
  "student.backbone.blocks.1.dropout2"
  "student.backbone.norm"
  "student.head"
  "student.head.mlp"
  "student.head.mlp.0"
  "student.head.mlp.1"
  "student.head.mlp.2"
  "student.head.mlp.3"
  "student.head.mlp.4"
  "student.head.last-layer"
  "teacher"
  "teacher.backbone"
  "teacher.backbone.patch-embed"
  "teacher.backbone.patch-embed.proj"
  "teacher.backbone.blocks"
  "teacher.backbone.blocks.0"
  "teacher.backbone.blocks.0.self-attn"
  "teacher.backbone.blocks.0.self-attn.query"
  "teacher.backbone.blocks.0.self-attn.key"
  "teacher.backbone.blocks.0.self-attn.value"
  "teacher.backbone.blocks.0.self-attn.out"
  "teacher.backbone.blocks.0.linear1"
  "teacher.backbone.blocks.0.dropout"
  "teacher.backbone.blocks.0.linear2"
  "teacher.backbone.blocks.0.norm1"
  "teacher.backbone.blocks.0.norm2"
  "teacher.backbone.blocks.0.dropout1"
  "teacher.backbone.blocks.0.dropout2"
  "teacher.backbone.blocks.1"
  "teacher.backbone.blocks.1.self-attn"
  "teacher.backbone.blocks.1.self-attn.query"
  "teacher.backbone.blocks.1.self-attn.key"
  "teacher.backbone.blocks.1.self-attn.value"
  "teacher.backbone.blocks.1.self-attn.out"
  "teacher.backbone.blocks.1.linear1"
  "teacher.backbone.blocks.1.dropout"
  "teacher.backbone.blocks.1.linear2"
  "teacher.backbone.blocks.1.norm1"
  "teacher.backbone.blocks.1.norm2"
  "teacher.backbone.blocks.1.dropout1"
  "teacher.backbone.blocks.1.dropout2"
  "teacher.backbone.norm"
  "teacher.head"
  "teacher.head.mlp"
  "teacher.head.mlp.0"
  "teacher.head.mlp.1"
  "teacher.head.mlp.2"
  "teacher.head.mlp.3"
  "teacher.head.mlp.4"
  "teacher.head.last-layer"
  "views"
  "views.net")
 (parameters
  "student.backbone.cls-token"
  "student.backbone.pos-embed"
  "student.backbone.patch-embed.proj.weight"
  "student.backbone.patch-embed.proj.bias"
  "student.backbone.blocks.0.self-attn.query.weight"
  "student.backbone.blocks.0.self-attn.query.bias"
  "student.backbone.blocks.0.self-attn.key.weight"
  "student.backbone.blocks.0.self-attn.key.bias"
  "student.backbone.blocks.0.self-attn.value.weight"
  "student.backbone.blocks.0.self-attn.value.bias"
  "student.backbone.blocks.0.self-attn.out.weight"
  "student.backbone.blocks.0.self-attn.out.bias"
  "student.backbone.blocks.0.linear1.weight"
  "student.backbone.blocks.0.linear1.bias"
  "student.backbone.blocks.0.linear2.weight"
  "student.backbone.blocks.0.linear2.bias"
  "student.backbone.blocks.0.norm1.weight"
  "student.backbone.blocks.0.norm1.bias"
  "student.backbone.blocks.0.norm2.weight"
  "student.backbone.blocks.0.norm2.bias"
  "student.backbone.blocks.1.self-attn.query.weight"
  "student.backbone.blocks.1.self-attn.query.bias"
  "student.backbone.blocks.1.self-attn.key.weight"
  "student.backbone.blocks.1.self-attn.key.bias"
  "student.backbone.blocks.1.self-attn.value.weight"
  "student.backbone.blocks.1.self-attn.value.bias"
  "student.backbone.blocks.1.self-attn.out.weight"
  "student.backbone.blocks.1.self-attn.out.bias"
  "student.backbone.blocks.1.linear1.weight"
  "student.backbone.blocks.1.linear1.bias"
  "student.backbone.blocks.1.linear2.weight"
  "student.backbone.blocks.1.linear2.bias"
  "student.backbone.blocks.1.norm1.weight"
  "student.backbone.blocks.1.norm1.bias"
  "student.backbone.blocks.1.norm2.weight"
  "student.backbone.blocks.1.norm2.bias"
  "student.backbone.norm.weight"
  "student.backbone.norm.bias"
  "student.head.mlp.0.weight"
  "student.head.mlp.0.bias"
  "student.head.mlp.2.weight"
  "student.head.mlp.2.bias"
  "student.head.mlp.4.weight"
  "student.head.mlp.4.bias"
  "student.head.last-layer.v"
  "teacher.backbone.cls-token"
  "teacher.backbone.pos-embed"
  "teacher.backbone.patch-embed.proj.weight"
  "teacher.backbone.patch-embed.proj.bias"
  "teacher.backbone.blocks.0.self-attn.query.weight"
  "teacher.backbone.blocks.0.self-attn.query.bias"
  "teacher.backbone.blocks.0.self-attn.key.weight"
  "teacher.backbone.blocks.0.self-attn.key.bias"
  "teacher.backbone.blocks.0.self-attn.value.weight"
  "teacher.backbone.blocks.0.self-attn.value.bias"
  "teacher.backbone.blocks.0.self-attn.out.weight"
  "teacher.backbone.blocks.0.self-attn.out.bias"
  "teacher.backbone.blocks.0.linear1.weight"
  "teacher.backbone.blocks.0.linear1.bias"
  "teacher.backbone.blocks.0.linear2.weight"
  "teacher.backbone.blocks.0.linear2.bias"
  "teacher.backbone.blocks.0.norm1.weight"
  "teacher.backbone.blocks.0.norm1.bias"
  "teacher.backbone.blocks.0.norm2.weight"
  "teacher.backbone.blocks.0.norm2.bias"
  "teacher.backbone.blocks.1.self-attn.query.weight"
  "teacher.backbone.blocks.1.self-attn.query.bias"
  "teacher.backbone.blocks.1.self-attn.key.weight"
  "teacher.backbone.blocks.1.self-attn.key.bias"
  "teacher.backbone.blocks.1.self-attn.value.weight"
  "teacher.backbone.blocks.1.self-attn.value.bias"
  "teacher.backbone.blocks.1.self-attn.out.weight"
  "teacher.backbone.blocks.1.self-attn.out.bias"
  "teacher.backbone.blocks.1.linear1.weight"
  "teacher.backbone.blocks.1.linear1.bias"
  "teacher.backbone.blocks.1.linear2.weight"
  "teacher.backbone.blocks.1.linear2.bias"
  "teacher.backbone.blocks.1.norm1.weight"
  "teacher.backbone.blocks.1.norm1.bias"
  "teacher.backbone.blocks.1.norm2.weight"
  "teacher.backbone.blocks.1.norm2.bias"
  "teacher.backbone.norm.weight"
  "teacher.backbone.norm.bias"
  "teacher.head.mlp.0.weight"
  "teacher.head.mlp.0.bias"
  "teacher.head.mlp.2.weight"
  "teacher.head.mlp.2.bias"
  "teacher.head.mlp.4.weight"
  "teacher.head.mlp.4.bias"
  "teacher.head.last-layer.v"
  "views.net.weight"
  "views.net.bias")
 (state
  ("student.backbone.cls-token" (1 1 8) float32 (0.020534513518214226 -0.0014756872551515698 0.02334991842508316 0.007959723472595215) -0.07105591159779578 (-0.039305634796619415 -0.04501885548233986 0.010192063637077808 -0.04729195311665535) -0.010805527794941427)
  ("student.backbone.pos-embed" (1 65 8) float32 (-0.03553489223122597 -0.01655171625316143 0.01331394538283348 0.01769396662712097) -0.026192845012701582 (-0.02710966020822525 0.020882464945316315 0.0007657497772015631 -0.021205980330705643) -0.3693635244235306)
  ("student.backbone.patch-embed.proj.weight" (8 3 4 4) float32 (-0.0028597861528396606 0.11444373428821564 -0.01280909962952137 0.03819353133440018) -0.28823428582109045 (0.07486254721879959 0.08972720056772232 -0.050517015159130096 0.06925713270902634) 1.5388631943842783)
  ("student.backbone.patch-embed.proj.bias" (8) float32 (0.0165853314101696 -0.03447031229734421 -0.08136450499296188 -0.08099020272493362) -0.10821986198425293 (-0.11106498539447784 0.09689818322658539 0.10261407494544983 -0.01642744615674019) 0.2982257832377432)
  ("student.backbone.blocks.0.self-attn.query.weight" (8 8) float32 (-0.0007445427472703159 -0.02581404149532318 0.015460502356290817 -0.008133604191243649) -0.054368688055546954 (-0.0007042129291221499 0.023196125403046608 -0.014517581090331078 -0.02196362055838108) -0.01280750016408959)
  ("student.backbone.blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.key.weight" (8 8) float32 (-0.01250783633440733 -0.029931848868727684 -0.03074028715491295 -0.009628554806113243) -0.2761355485563399 (0.012129430659115314 -0.025329986587166786 -0.0251863282173872 -0.01995413564145565) -0.04227856755035067)
  ("student.backbone.blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.value.weight" (8 8) float32 (-0.005193757358938456 0.00377537589520216 0.00020547962049022317 0.029869917780160904) 0.07702535970020108 (0.03233154118061066 -0.009203148074448109 0.02593132108449936 -0.019493119791150093) 0.04689098467000059)
  ("student.backbone.blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.self-attn.out.weight" (8 8) float32 (-0.011181354522705078 -0.015782488510012627 -0.03574139624834061 -0.01788453198969364) -0.2829592015768867 (-0.011142202652990818 -0.006593156140297651 0.004351476207375526 -0.01093047484755516) -0.00852847455143845)
  ("student.backbone.blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.linear1.weight" (32 8) float32 (0.022322628647089005 0.010860496200621128 -0.02962663769721985 0.0010336291743442416) -0.45974275666048925 (0.023574816063046455 -0.027921704575419426 -0.019751794636249542 0.004335434641689062) 0.14762946193266321)
  ("student.backbone.blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.linear2.weight" (8 32) float32 (-0.007507039699703455 -0.023821763694286346 0.013093845918774605 -0.01541479118168354) 0.06341422717378009 (-0.013807186856865883 -0.014227153733372688 0.01674623042345047 -0.010039227083325386) 0.10342811246991127)
  ("student.backbone.blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.query.weight" (8 8) float32 (-0.0172517579048872 -0.023545488715171814 0.005636455491185188 0.023121092468500137) -0.06202622347700526 (-0.002594153629615903 -0.0019238152308389544 0.0024266717955470085 -0.0039545586332678795) -0.09935311110271805)
  ("student.backbone.blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.key.weight" (8 8) float32 (-0.010874614119529724 0.01980782300233841 0.034964725375175476 -0.012485599145293236) 0.1288460887153633 (0.01050849910825491 0.012652444653213024 -0.002082396298646927 0.023125000298023224) 0.07898975585770618)
  ("student.backbone.blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.value.weight" (8 8) float32 (0.02539653517305851 0.04797075688838959 0.04322578385472298 -0.01463526114821434) 0.11227187538315775 (0.006542266346514225 0.00497561926022172 0.0181060042232275 -0.00485787121579051) 0.1575560885244633)
  ("student.backbone.blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.self-attn.out.weight" (8 8) float32 (0.008019326254725456 -0.01646234653890133 -0.011283393017947674 -0.03626159951090813) 0.1906742696883157 (0.02492476813495159 -0.010744073428213596 -0.008962412364780903 -0.017470896244049072) -0.004682935131302204)
  ("student.backbone.blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.linear1.weight" (32 8) float32 (-0.0029808839317411184 -0.032841190695762634 0.0024018296971917152 0.01874045841395855) -0.39411453349748626 (-0.019967801868915558 -0.020281076431274414 -0.020654331892728806 0.019543670117855072) 0.06360857505525166)
  ("student.backbone.blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.linear2.weight" (8 32) float32 (0.008188077248632908 0.0010776497656479478 0.01568983681499958 0.026879865676164627) 0.41723343334160745 (-0.03214242309331894 -0.032694656401872635 0.0015190847916528583 -0.009631033055484295) 0.06113476569062244)
  ("student.backbone.blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.backbone.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("student.backbone.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.0.weight" (16 8) float32 (-0.016921432688832283 -0.019244996830821037 -0.020190570503473282 0.001845037448219955) 0.0829959786751715 (-0.013869330286979675 0.01260102353990078 0.015149994753301144 -0.007519554812461138) 0.13609802238357177)
  ("student.head.mlp.0.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.2.weight" (16 16) float32 (-0.03602935001254082 -0.0020200784783810377 0.05773032456636429 0.011752857826650143) 0.29069223909255015 (0.0040526483207941055 -0.02267667092382908 0.02394590526819229 0.00042792901513166726) 0.04938920260042626)
  ("student.head.mlp.2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.mlp.4.weight" (8 16) float32 (-0.03118557669222355 -0.035988759249448776 -0.031103359535336494 -0.015803374350070953) -0.619473603725055 (0.0174400731921196 -0.021463235840201378 0.012104266323149204 -0.04363241419196129) -0.5119156953439923)
  ("student.head.mlp.4.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("student.head.last-layer.v" (16 8) float32 (0.27529725432395935 0.03474780172109604 0.19913846254348755 -0.16697809100151062) 2.0024526729248464 (0.18321605026721954 -0.17833571135997772 -0.18111436069011688 0.11181027442216873) 0.5995642109748751)
  ("teacher.backbone.cls-token" (1 1 8) float32 (0.020534513518214226 -0.0014756872551515698 0.02334991842508316 0.007959723472595215) -0.07105591159779578 (-0.039305634796619415 -0.04501885548233986 0.010192063637077808 -0.04729195311665535) -0.010805527794941427)
  ("teacher.backbone.pos-embed" (1 65 8) float32 (-0.03553489223122597 -0.01655171625316143 0.01331394538283348 0.01769396662712097) -0.026192845012701582 (-0.02710966020822525 0.020882464945316315 0.0007657497772015631 -0.021205980330705643) -0.3693635244235306)
  ("teacher.backbone.patch-embed.proj.weight" (8 3 4 4) float32 (-0.0028597861528396606 0.11444373428821564 -0.01280909962952137 0.03819353133440018) -0.28823428582109045 (0.07486254721879959 0.08972720056772232 -0.050517015159130096 0.06925713270902634) 1.5388631943842783)
  ("teacher.backbone.patch-embed.proj.bias" (8) float32 (0.0165853314101696 -0.03447031229734421 -0.08136450499296188 -0.08099020272493362) -0.10821986198425293 (-0.11106498539447784 0.09689818322658539 0.10261407494544983 -0.01642744615674019) 0.2982257832377432)
  ("teacher.backbone.blocks.0.self-attn.query.weight" (8 8) float32 (-0.0007445427472703159 -0.02581404149532318 0.015460502356290817 -0.008133604191243649) -0.054368688055546954 (-0.0007042129291221499 0.023196125403046608 -0.014517581090331078 -0.02196362055838108) -0.01280750016408959)
  ("teacher.backbone.blocks.0.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.key.weight" (8 8) float32 (-0.01250783633440733 -0.029931848868727684 -0.03074028715491295 -0.009628554806113243) -0.2761355485563399 (0.012129430659115314 -0.025329986587166786 -0.0251863282173872 -0.01995413564145565) -0.04227856755035067)
  ("teacher.backbone.blocks.0.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.value.weight" (8 8) float32 (-0.005193757358938456 0.00377537589520216 0.00020547962049022317 0.029869917780160904) 0.07702535970020108 (0.03233154118061066 -0.009203148074448109 0.02593132108449936 -0.019493119791150093) 0.04689098467000059)
  ("teacher.backbone.blocks.0.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.self-attn.out.weight" (8 8) float32 (-0.011181354522705078 -0.015782488510012627 -0.03574139624834061 -0.01788453198969364) -0.2829592015768867 (-0.011142202652990818 -0.006593156140297651 0.004351476207375526 -0.01093047484755516) -0.00852847455143845)
  ("teacher.backbone.blocks.0.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.linear1.weight" (32 8) float32 (0.022322628647089005 0.010860496200621128 -0.02962663769721985 0.0010336291743442416) -0.45974275666048925 (0.023574816063046455 -0.027921704575419426 -0.019751794636249542 0.004335434641689062) 0.14762946193266321)
  ("teacher.backbone.blocks.0.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.linear2.weight" (8 32) float32 (-0.007507039699703455 -0.023821763694286346 0.013093845918774605 -0.01541479118168354) 0.06341422717378009 (-0.013807186856865883 -0.014227153733372688 0.01674623042345047 -0.010039227083325386) 0.10342811246991127)
  ("teacher.backbone.blocks.0.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.0.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.0.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.0.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.query.weight" (8 8) float32 (-0.0172517579048872 -0.023545488715171814 0.005636455491185188 0.023121092468500137) -0.06202622347700526 (-0.002594153629615903 -0.0019238152308389544 0.0024266717955470085 -0.0039545586332678795) -0.09935311110271805)
  ("teacher.backbone.blocks.1.self-attn.query.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.key.weight" (8 8) float32 (-0.010874614119529724 0.01980782300233841 0.034964725375175476 -0.012485599145293236) 0.1288460887153633 (0.01050849910825491 0.012652444653213024 -0.002082396298646927 0.023125000298023224) 0.07898975585770618)
  ("teacher.backbone.blocks.1.self-attn.key.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.value.weight" (8 8) float32 (0.02539653517305851 0.04797075688838959 0.04322578385472298 -0.01463526114821434) 0.11227187538315775 (0.006542266346514225 0.00497561926022172 0.0181060042232275 -0.00485787121579051) 0.1575560885244633)
  ("teacher.backbone.blocks.1.self-attn.value.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.self-attn.out.weight" (8 8) float32 (0.008019326254725456 -0.01646234653890133 -0.011283393017947674 -0.03626159951090813) 0.1906742696883157 (0.02492476813495159 -0.010744073428213596 -0.008962412364780903 -0.017470896244049072) -0.004682935131302204)
  ("teacher.backbone.blocks.1.self-attn.out.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.linear1.weight" (32 8) float32 (-0.0029808839317411184 -0.032841190695762634 0.0024018296971917152 0.01874045841395855) -0.39411453349748626 (-0.019967801868915558 -0.020281076431274414 -0.020654331892728806 0.019543670117855072) 0.06360857505525166)
  ("teacher.backbone.blocks.1.linear1.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.linear2.weight" (8 32) float32 (0.008188077248632908 0.0010776497656479478 0.01568983681499958 0.026879865676164627) 0.41723343334160745 (-0.03214242309331894 -0.032694656401872635 0.0015190847916528583 -0.009631033055484295) 0.06113476569062244)
  ("teacher.backbone.blocks.1.linear2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.norm1.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.1.norm1.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.blocks.1.norm2.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.blocks.1.norm2.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.backbone.norm.weight" (8) float32 (1.0 1.0 1.0 1.0) 8.0 (1.0 1.0 1.0 1.0) 1.478254078313837)
  ("teacher.backbone.norm.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.0.weight" (16 8) float32 (-0.016921432688832283 -0.019244996830821037 -0.020190570503473282 0.001845037448219955) 0.0829959786751715 (-0.013869330286979675 0.01260102353990078 0.015149994753301144 -0.007519554812461138) 0.13609802238357177)
  ("teacher.head.mlp.0.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.2.weight" (16 16) float32 (-0.03602935001254082 -0.0020200784783810377 0.05773032456636429 0.011752857826650143) 0.29069223909255015 (0.0040526483207941055 -0.02267667092382908 0.02394590526819229 0.00042792901513166726) 0.04938920260042626)
  ("teacher.head.mlp.2.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.mlp.4.weight" (8 16) float32 (-0.03118557669222355 -0.035988759249448776 -0.031103359535336494 -0.015803374350070953) -0.619473603725055 (0.0174400731921196 -0.021463235840201378 0.012104266323149204 -0.04363241419196129) -0.5119156953439923)
  ("teacher.head.mlp.4.bias" (8) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("teacher.head.last-layer.v" (16 8) float32 (0.27529725432395935 0.03474780172109604 0.19913846254348755 -0.16697809100151062) 2.0024526729248464 (0.18321605026721954 -0.17833571135997772 -0.18111436069011688 0.11181027442216873) 0.5995642109748751)
  ("views.net.weight" (2 2) float32 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) -0.7283393302932382 (-0.005293981172144413 0.37932288646698 -0.5819807648658752 -0.5203874707221985) 0.9570241946246043)
  ("views.net.bias" (2) float32 (-0.27234524488449097 0.1896158903837204) -0.08272935450077057 (-0.27234524488449097 0.1896158903837204) -0.1698953420809264)
  ("center" (1 16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0))
 (frozen
  "teacher.backbone.cls-token"
  "teacher.backbone.pos-embed"
  "teacher.backbone.patch-embed.proj.weight"
  "teacher.backbone.patch-embed.proj.bias"
  "teacher.backbone.blocks.0.self-attn.query.weight"
  "teacher.backbone.blocks.0.self-attn.query.bias"
  "teacher.backbone.blocks.0.self-attn.key.weight"
  "teacher.backbone.blocks.0.self-attn.key.bias"
  "teacher.backbone.blocks.0.self-attn.value.weight"
  "teacher.backbone.blocks.0.self-attn.value.bias"
  "teacher.backbone.blocks.0.self-attn.out.weight"
  "teacher.backbone.blocks.0.self-attn.out.bias"
  "teacher.backbone.blocks.0.linear1.weight"
  "teacher.backbone.blocks.0.linear1.bias"
  "teacher.backbone.blocks.0.linear2.weight"
  "teacher.backbone.blocks.0.linear2.bias"
  "teacher.backbone.blocks.0.norm1.weight"
  "teacher.backbone.blocks.0.norm1.bias"
  "teacher.backbone.blocks.0.norm2.weight"
  "teacher.backbone.blocks.0.norm2.bias"
  "teacher.backbone.blocks.1.self-attn.query.weight"
  "teacher.backbone.blocks.1.self-attn.query.bias"
  "teacher.backbone.blocks.1.self-attn.key.weight"
  "teacher.backbone.blocks.1.self-attn.key.bias"
  "teacher.backbone.blocks.1.self-attn.value.weight"
  "teacher.backbone.blocks.1.self-attn.value.bias"
  "teacher.backbone.blocks.1.self-attn.out.weight"
  "teacher.backbone.blocks.1.self-attn.out.bias"
  "teacher.backbone.blocks.1.linear1.weight"
  "teacher.backbone.blocks.1.linear1.bias"
  "teacher.backbone.blocks.1.linear2.weight"
  "teacher.backbone.blocks.1.linear2.bias"
  "teacher.backbone.blocks.1.norm1.weight"
  "teacher.backbone.blocks.1.norm1.bias"
  "teacher.backbone.blocks.1.norm2.weight"
  "teacher.backbone.blocks.1.norm2.bias"
  "teacher.backbone.norm.weight"
  "teacher.backbone.norm.bias"
  "teacher.head.mlp.0.weight"
  "teacher.head.mlp.0.bias"
  "teacher.head.mlp.2.weight"
  "teacher.head.mlp.2.bias"
  "teacher.head.mlp.4.weight"
  "teacher.head.mlp.4.bias"
  "teacher.head.last-layer.v")
 (evaluating)
 (init-formals
  ("positional" "config")
  ("keyword" "#:epochs" "epochs")
  ("keyword" "#:epoch-steps" "epoch-steps")
  ("keyword" "#:views" "make-views"))
 (init-dropped
  "make-views")
 (hyper-parameters
  ("config" ((batch . 64) (bottleneck . 8) (depth . 2) (head-width . 16) (heads . 2) (lr . 0.04) (patch . 4) (prototypes . 16) (temp-epochs . 2) (warmup-epochs . 1) (width . 8)))
  ("epoch-steps" 2)
  ("epochs" 2))
 (callbacks)
 (metrics
  "train/feature-std"
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "train/mean-entropy"
  "train/teacher-entropy"))
(torch/scribblings/examples/20-fashion-mnist (fashion-net)
 (next-draw -0.3656236529350281 0.5653817653656006)
 (hparams)
 (descendants
  "0"
  "0.conv"
  "0.bn"
  "0.pool"
  "1"
  "1.conv"
  "1.bn"
  "1.pool"
  "2"
  "3"
  "4"
  "5")
 (parameters
  "0.conv.weight"
  "0.conv.bias"
  "0.bn.weight"
  "0.bn.bias"
  "1.conv.weight"
  "1.conv.bias"
  "1.bn.weight"
  "1.bn.bias"
  "3.weight"
  "3.bias"
  "5.weight"
  "5.bias")
 (state
  ("0.conv.weight" (16 1 3 3) float32 (-0.0024956068955361843 0.17881453037261963 -0.2743483781814575 -0.24531301856040955) -1.0519974026829004 (0.31574875116348267 0.21168529987335205 0.3164711892604828 -0.02410721778869629) 1.407483893529752)
  ("0.conv.bias" (16) float32 (-0.29944050312042236 -0.15802574157714844 0.2269684076309204 -0.0021608273964375257) -1.5316754307132214 (0.20792734622955322 -0.26083648204803467 -0.07047009468078613 -0.13515755534172058) -1.2304686875583335)
  ("0.bn.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("0.bn.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("1.conv.weight" (32 16 3 3) float32 (-0.0160512737929821 -0.016361892223358154 -0.07477916777133942 -0.07195316255092621) -3.4190548679725907 (-0.038591884076595306 -0.08174409717321396 0.05104094743728638 0.06504195183515549) -5.829280099055389)
  ("1.conv.bias" (32) float32 (-0.030330121517181396 0.02673112414777279 0.020186176523566246 -0.07169648259878159) 0.24710378027521074 (-0.07006533443927765 0.007904937490820885 0.05092834681272507 -0.04456654191017151) 0.040480524124114785)
  ("1.bn.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("1.bn.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("3.weight" (128 1568) float32 (0.024794412776827812 0.005759309511631727 0.010740615427494049 -0.009751643054187298) 9.485429030914574 (0.011679220013320446 -0.022582540288567543 0.009248006157577038 0.005671990569680929) -2.8593016718857975)
  ("3.bias" (128) float32 (0.020737329497933388 0.024693550541996956 0.0231722891330719 0.013876133598387241) 0.16445294556888257 (-0.0016344035975635052 -0.010121950879693031 -0.007207448128610849 -0.0017746833618730307) 0.157767872170177)
  ("5.weight" (10 128) float32 (0.04583276808261871 0.01486346498131752 -0.08238895237445831 0.028071992099285126) -0.835696594476758 (-0.07246506959199905 0.05980229750275612 -0.006569165736436844 -0.08193041384220123) 0.48018300379640383)
  ("5.bias" (10) float32 (0.06743471324443817 0.02929484099149704 0.008625236339867115 -0.020693480968475342) 0.08084187377244234 (0.028220243752002716 -0.026733513921499252 0.07689503580331802 -0.049038100987672806) 0.11120044045242486)
  ("0.bn.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("0.bn.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("0.bn.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("1.bn.running-mean" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("1.bn.running-var" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("1.bn.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating))
(torch/scribblings/examples/20-fashion-mnist (FashionClassifier)
 (next-draw -0.3656236529350281 0.5653817653656006)
 (hparams)
 (descendants
  "net"
  "net.0"
  "net.0.conv"
  "net.0.bn"
  "net.0.pool"
  "net.1"
  "net.1.conv"
  "net.1.bn"
  "net.1.pool"
  "net.2"
  "net.3"
  "net.4"
  "net.5")
 (parameters
  "net.0.conv.weight"
  "net.0.conv.bias"
  "net.0.bn.weight"
  "net.0.bn.bias"
  "net.1.conv.weight"
  "net.1.conv.bias"
  "net.1.bn.weight"
  "net.1.bn.bias"
  "net.3.weight"
  "net.3.bias"
  "net.5.weight"
  "net.5.bias")
 (state
  ("net.0.conv.weight" (16 1 3 3) float32 (-0.0024956068955361843 0.17881453037261963 -0.2743483781814575 -0.24531301856040955) -1.0519974026829004 (0.31574875116348267 0.21168529987335205 0.3164711892604828 -0.02410721778869629) 1.407483893529752)
  ("net.0.conv.bias" (16) float32 (-0.29944050312042236 -0.15802574157714844 0.2269684076309204 -0.0021608273964375257) -1.5316754307132214 (0.20792734622955322 -0.26083648204803467 -0.07047009468078613 -0.13515755534172058) -1.2304686875583335)
  ("net.0.bn.weight" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("net.0.bn.bias" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.1.conv.weight" (32 16 3 3) float32 (-0.0160512737929821 -0.016361892223358154 -0.07477916777133942 -0.07195316255092621) -3.4190548679725907 (-0.038591884076595306 -0.08174409717321396 0.05104094743728638 0.06504195183515549) -5.829280099055389)
  ("net.1.conv.bias" (32) float32 (-0.030330121517181396 0.02673112414777279 0.020186176523566246 -0.07169648259878159) 0.24710378027521074 (-0.07006533443927765 0.007904937490820885 0.05092834681272507 -0.04456654191017151) 0.040480524124114785)
  ("net.1.bn.weight" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.1.bn.bias" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.3.weight" (128 1568) float32 (0.024794412776827812 0.005759309511631727 0.010740615427494049 -0.009751643054187298) 9.485429030914574 (0.011679220013320446 -0.022582540288567543 0.009248006157577038 0.005671990569680929) -2.8593016718857975)
  ("net.3.bias" (128) float32 (0.020737329497933388 0.024693550541996956 0.0231722891330719 0.013876133598387241) 0.16445294556888257 (-0.0016344035975635052 -0.010121950879693031 -0.007207448128610849 -0.0017746833618730307) 0.157767872170177)
  ("net.5.weight" (10 128) float32 (0.04583276808261871 0.01486346498131752 -0.08238895237445831 0.028071992099285126) -0.835696594476758 (-0.07246506959199905 0.05980229750275612 -0.006569165736436844 -0.08193041384220123) 0.48018300379640383)
  ("net.5.bias" (10) float32 (0.06743471324443817 0.02929484099149704 0.008625236339867115 -0.020693480968475342) 0.08084187377244234 (0.028220243752002716 -0.026733513921499252 0.07689503580331802 -0.049038100987672806) 0.11120044045242486)
  ("net.0.bn.running-mean" (16) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.0.bn.running-var" (16) float32 (1.0 1.0 1.0 1.0) 16.0 (1.0 1.0 1.0 1.0) 0.7153279970638451)
  ("net.0.bn.num-batches-tracked" () int64 (0) 0 (0) 0.0)
  ("net.1.bn.running-mean" (32) float32 (0.0 0.0 0.0 0.0) 0.0 (0.0 0.0 0.0 0.0) 0.0)
  ("net.1.bn.running-var" (32) float32 (1.0 1.0 1.0 1.0) 32.0 (1.0 1.0 1.0 1.0) 0.5875782044655252)
  ("net.1.bn.num-batches-tracked" () int64 (0) 0 (0) 0.0))
 (frozen)
 (evaluating)
 (init-formals)
 (init-dropped)
 (hyper-parameters)
 (callbacks)
 (metrics
  "train/loss"
  "train/loss-epoch"
  "train/loss-step"
  "val/acc"
  "val/loss"))
