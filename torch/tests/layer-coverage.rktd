(torch/nn
 (predicates-of-no-layer
  Buffer? Parameter? Children? Parameters? adam? adamw? rmsprop? sgd? param-group? scheduler?
  grad-scaler? ema? metric?)
 (constructing-no-layer ema-average eval! train! set-mode! layer-copy layer-rebuild))

(torch/train
 (predicates-of-no-layer
  run? training-logger? linear-probe? probe-dataset? scheduler-config?)
 (constructing-no-layer load-from-checkpoint run-trainer)
 (defining-no-layer name name))

(torch/vision/augment
 (predicates-of-no-layer crop-view?))

(torch/vision/diffusion
 (predicates-of-no-layer schedule?)
 (reached-in-a-case
  (Stage (UNet) "downs.0")))

(torch/vision/image-folder
 (predicates-of-no-layer image-folder?))

(torch/scribblings/examples/00-randn
 (constructing-no-layer
  run-example))

(torch/scribblings/examples/01-arith
 (constructing-no-layer
  run-example))

(torch/scribblings/examples/02-matmul
 (constructing-no-layer
  run-example))

(torch/scribblings/examples/03-autograd
 (constructing-no-layer
  run-example))

(torch/scribblings/examples/04-mlp
 (constructing-no-layer
  run-example)
 (reached-in-a-case
  (mlp (let-values ([(_losses net _device) (run-example 'cpu)]) net) "")))

(torch/scribblings/examples/05-mnist
 (constructing-no-layer
  pick-device run-example test-accuracy train-mnist)
 (reached-in-a-case
  (conv-block (convnet) "0")))

(torch/scribblings/examples/06-gpt
 (constructing-no-layer
  generate load-excerpt pick-device run-example train-excerpt train-novel))

(torch/scribblings/examples/07-asr
 (constructing-no-layer
  asr-loader evaluate greedy-decode hybrid-batch-loss mel-frames pick-device run-example
  train-librispeech transcribe utterance-features))

(torch/scribblings/examples/08-diffusion
 (constructing-no-layer
  pick-device run-example train-cifar10 train-step))

(torch/scribblings/examples/09-resnet
 (constructing-no-layer
  pick-device run-example test-accuracy train-cifar10 train-step))

(torch/scribblings/examples/10-dcgan
 (constructing-no-layer
  pick-device run-example train-dcgan train-step))

(torch/scribblings/examples/11-vae
 (constructing-no-layer
  decode pick-device run-example train-vae vae-loss))

(torch/scribblings/examples/12-char-rnn
 (constructing-no-layer
  load-excerpt pick-device run-example sample train-excerpt train-novel))

(torch/scribblings/examples/13-translation
 (constructing-no-layer
  pick-device run-example split-pairs token-error-rate train-pairs train-translator translate))

(torch/scribblings/examples/14-imagenet
 (constructing-no-layer
  classify photos->batch pick-device run-example top-k))

(torch/scribblings/examples/15-finetune
 (constructing-no-layer
  finetune head-parameters load-train load-val pick-device set-frozen! train-batch train-phase
  validation-accuracy))

(torch/scribblings/examples/16-style-transfer
 (constructing-no-layer
  activations gram-matrix load-image pick-device style-transfer))

(torch/scribblings/examples/17-workers
 (constructing-no-layer
  collate-digits encoded-digits epoch-result epoch-result-accuracy epoch-result-loss
  epoch-result-seconds epoch-result-workers epoch-result? first-batch first-labels jitter
  jitter-draws pgm-decode pgm-encode run-example train-workers))

(torch/scribblings/examples/18-vit
 (constructing-no-layer
  augment-batch pick-device run-example train-cifar10))

(torch/scribblings/examples/19-dino
 (constructing-no-layer
  dino-callbacks dino-curves dino-views fit-dino plain-features run-example seed-directory
  train-dino)
 (reached-in-a-case
  (DinoNet (dino-net small-config) "")
  (DinoHead (dino-net small-config) "head")
  (WeightNormed (dino-net small-config) "head.last-layer")))

(torch/scribblings/examples/20-fashion-mnist
 (constructing-no-layer
  train-fashion-mnist warmup-steps)
 (reached-in-a-case
  (conv-block (fashion-net) "0")))
