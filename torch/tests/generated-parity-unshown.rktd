((amp-foreach-non-finite-check-and-unscale!
  (found_inf "written, never read; the [non-finite] override checks the write"))
 (amp-update-scale!
  (scale_backoff_factor "read only when an inf was found; the two [found-inf] overrides have one"))
 (batch-norm (cudnn_enabled "chooses a CUDA kernel" #f #t))
 (conv1d (groups "needs a weight of another shape; the [groups-2] override has it"))
 (conv2d (groups "needs a weight of another shape; the [groups-2] override has it"))
 (conv-transpose2d-input
  (output_padding "needs a stride above 1; the [stride-2+output-padding] override has it"))
 (copy!
  (non_blocking "changes when a copy between devices finishes, not what it holds" #f #t))
 (ctc-loss-intlist
  (zero_infinity "needs an infinite loss; the [zero-infinity] and [infinite] overrides have one"))
 (embedding
  (padding_idx "changes the gradient alone" -1 0)
  (scale_grad_by_freq "changes the gradient alone" #f #t)
  (sparse "changes the gradient alone" #f #t))
 (foreach-copy!
  (non_blocking "changes when a copy between devices finishes, not what it holds" #f #t))
 (fused-adam!
  (max_exp_avg_sqs "read only with amsgrad; the [amsgrad] override has both")
  (amsgrad "needs max_exp_avg_sqs; the [amsgrad] override has both")
  (found_inf "read as true only when 1; the [found-inf] override has that"))
 (fused-adamw!
  (max_exp_avg_sqs "read only with amsgrad; the [amsgrad] override has both")
  (amsgrad "needs max_exp_avg_sqs; the [amsgrad] override has both")
  (found_inf "read as true only when 1; the [found-inf] override has that"))
 (fused-sgd! (found_inf "read as true only when 1; the [found-inf] override has that"))
 (gather (sparse_grad "changes the gradient alone" #f #t))
 (group-norm (cudnn_enabled "chooses a CUDA kernel" #f #t))
 (gru-input
  (has_biases "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them")
  (num_layers "needs weights of another count; the [1-layer] override has them")
  (bidirectional "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them"))
 (layer-norm (cudnn_enable "chooses a CUDA kernel" #f #t))
 (lstm-input
  (has_biases "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them")
  (bidirectional "needs weights of another count; the [2-layer-bidirectional-batch-first-no-bias] override has them"))
 (repeat-interleave-self-int
  (output_size "states the length the answer has anyway; any other is refused" #f))
 (scaled-dot-product-attention
  (enable_gqa "needs fewer key heads than query heads; the [grouped-query] override has them"))
 (topk
  (sorted "the order without it is unspecified; the [unsorted] override has an input whose order differs, and one libtorch answers both halves")))
