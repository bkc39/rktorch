(((batch-norm-elemt
   batch-norm-gather-stats
   batch-norm-gather-stats-with-counts
   batch-norm-stats
   conv-depthwise3d
   cudnn-affine-grid-generator
   cudnn-batch-norm
   cudnn-convolution
   cudnn-convolution-add-relu
   cudnn-convolution-relu
   cudnn-convolution-transpose
   cudnn-grid-sampler
   cudnn-rnn-flatten-weight)
  no-cpu-kernel
  "needs a CUDA device")
 ((copy-sparse-to-sparse
   hspmm
   native-norm
   native-norm-scalaropt-dim-dtype
   resize-as-sparse
   sparse-resize
   sparse-resize-and-clear)
  no-cpu-kernel
  "needs a sparse tensor; generated-untested-test calls it with one")
 ((smm sspaddmm)
  rejected
  "needs a sparse tensor; generated-untested-test calls it with one")
 ((sparse-sampled-addmm)
  no-cpu-kernel
  "needs a tensor in a compressed sparse layout, which no binding here makes")
 ((ccol-indices-copy col-indices-copy crow-indices-copy row-indices-copy values-copy)
  rejected
  "needs a tensor in a compressed sparse layout, which no binding here makes")
 ((indices-copy)
  rejected
  "refuses every layout but the coordinate one, for which it has no kernel")
 ((mkldnn-adaptive-avg-pool2d
   mkldnn-linear
   mkldnn-max-pool2d
   mkldnn-max-pool3d
   mkldnn-reorder-conv2d-weight
   mkldnn-reorder-conv3d-weight)
  no-cpu-kernel
  "needs a tensor in MKL-DNN's layout, which no binding here makes")
 ((nested-to-padded-tensor)
  no-cpu-kernel
  "needs a nested tensor, which no binding here makes")
 ((dequantize-tensors
   int-repr
   q-per-channel-scales
   q-per-channel-zero-points
   quantized-batch-norm
   quantized-max-pool1d
   quantized-max-pool2d
   quantized-max-pool3d)
  no-cpu-kernel
  "needs a quantized tensor, which no binding here makes")
 ((fbgemm-linear-fp16-weight fbgemm-linear-fp16-weight-fp32-activation)
  rejected
  "takes FBGEMM's packed weights; generated-untested-test packs some")
 ((fbgemm-pack-gemm-matrix-fp16)
  rejected
  "answers an address; generated-untested-test passes it on")
 ((fbgemm-linear-int8-weight
   fbgemm-linear-int8-weight-fp32-activation
   fbgemm-pack-quantized-matrix
   fbgemm-pack-quantized-matrix-kn
   quantized-gru-cell
   quantized-lstm-cell
   quantized-rnn-relu-cell
   quantized-rnn-tanh-cell)
  rejected
  "takes int8 weights, a dtype no binding here makes")
 ((mkldnn-rnn-layer)
  rejected
  "answers a workspace PyTorch leaves unfilled; generated-untested-test reads the rest"))
