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
   copy-sparse-to-sparse!
   hspmm
   native-norm
   native-norm-scalaropt-dim-dtype
   resize-as-sparse
   sparse-resize
   sparse-resize-and-clear
   sparse-sampled-addmm)
  no-cpu-kernel
  "needs a sparse tensor, which no binding here makes")
 ((ccol-indices-copy
   col-indices-copy
   crow-indices-copy
   indices-copy
   row-indices-copy
   smm
   sspaddmm
   values-copy)
  rejected
  "needs a sparse tensor, which no binding here makes")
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
 ((int-repr
   q-per-channel-scales
   q-per-channel-zero-points
   quantized-batch-norm
   quantized-max-pool1d
   quantized-max-pool2d
   quantized-max-pool3d)
  no-cpu-kernel
  "needs a quantized tensor, which no binding here makes")
 ((fbgemm-linear-fp16-weight
   fbgemm-linear-fp16-weight-fp32-activation
   fbgemm-linear-int8-weight
   fbgemm-linear-int8-weight-fp32-activation
   fbgemm-pack-gemm-matrix-fp16
   fbgemm-pack-quantized-matrix
   fbgemm-pack-quantized-matrix-kn
   quantized-gru-cell
   quantized-lstm-cell
   quantized-rnn-relu-cell
   quantized-rnn-tanh-cell)
  rejected
  "takes FBGEMM's packed weights, or answers them as an address")
 ((mkldnn-rnn-layer)
  rejected
  "answers a workspace that PyTorch leaves unfilled")
 ((imag view-as-real view-as-real-copy)
  rejected
  "needs a complex tensor, a dtype Racket cannot name"))
