((amp-update-scale!
  (scale_backoff_factor "read only when an inf was found; the [found-inf] override has one"))
 (batch-norm (cudnn_enabled "chooses a CUDA kernel"))
 (conv1d (groups "needs a weight of another shape; the [groups-2] override has it"))
 (conv2d (groups "needs a weight of another shape; the [groups-2] override has it"))
 (conv-transpose2d-input
  (output_padding "needs a stride above 1; the [stride-2+output-padding] override has it"))
 (copy! (non_blocking "changes when a copy between devices finishes, not what it holds"))
 (ctc-loss-intlist
  (zero_infinity "needs an infinite loss; the [zero-infinity] override has one"))
 (embedding
  (padding_idx "changes the gradient alone")
  (scale_grad_by_freq "changes the gradient alone")
  (sparse "changes the gradient alone"))
 (foreach-copy! (non_blocking "changes when a copy between devices finishes, not what it holds"))
 (fused-adam!
  (max_exp_avg_sqs "read only with amsgrad; the [amsgrad] override has both")
  (amsgrad "needs max_exp_avg_sqs; the [amsgrad] override has both"))
 (fused-adamw!
  (max_exp_avg_sqs "read only with amsgrad; the [amsgrad] override has both")
  (amsgrad "needs max_exp_avg_sqs; the [amsgrad] override has both"))
 (gather (sparse_grad "changes the gradient alone"))
 (group-norm (cudnn_enabled "chooses a CUDA kernel"))
 (gru-input
  (has_biases "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them")
  (num_layers "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them")
  (bidirectional "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them"))
 (layer-norm (cudnn_enable "chooses a CUDA kernel"))
 (lstm-input
  (has_biases "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them")
  (bidirectional "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them"))
 (repeat-interleave-self-int
  (output_size "states the length the answer has anyway; any other is refused"))
 (scaled-dot-product-attention
  (enable_gqa "needs fewer key heads than query heads; the [grouped-query] override has them"))
 (topk (sorted "the CPU kernel sorts either way")))
