((amp-foreach-non-finite-check-and-unscale!
  "[finite]"
  (((randn 3) (randn 2 2)) (float32 0.0) (float32 0.5)))
 (amp-foreach-non-finite-check-and-unscale!
  "[non-finite]"
  (((cycle float32 (+inf.0 -inf.0 +nan.0) 3) (randn 2 2)) (float32 0.0) (float32 0.5)))
 (amp-update-scale!
  "[found-inf]"
  ((float32 65536.0) (int32 0) (float32 1.0) 2.0 0.5 2))
 (amp-update-scale!
  "[found-inf+backoff-0.25]"
  ((float32 65536.0) (int32 0) (float32 1.0) 2.0 0.25 2))
 (amp-update-scale!
  "[waits]"
  ((float32 65536.0) (int32 0) (float32 0.0) 2.0 0.5 2))
 (batch-norm
  "[training+no-stats+no-affine]"
  ((randn 2 3 4 4) #f #f #f #f #t 0.1 1e-5 #t))
 (conv1d
  "[groups-2]"
  ((randn 1 4 8) (randn 2 2 3) (randn 2) (1) (0) (1) 2))
 (conv2d
  "[groups-2]"
  ((randn 1 4 5 6) (randn 2 2 3 3) (randn 2) (1 1) (0 0) (1 1) 2))
 (conv-transpose2d-input
  "[stride-2+output-padding]"
  ((randn 1 2 4 4) (randn 2 3 3 3) (randn 3) (2 2) (0 0) (1 1) 1 (1 1)))
 (conv-transpose2d-input
  "[groups-2+dilation-2]"
  ((randn 1 4 4 4) (randn 4 3 3 3) (randn 6) (1 1) (0 0) (0 0) 2 (2 2)))
 (cross-entropy-loss "[none]" ((randn 4 3) (int64 (0 2 1 0)) #f 0 -100 0.0))
 (ctc-loss-intlist
  "[zero-infinity]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (1 4) (2 2) 0 1 #t))
 (ctc-loss-intlist
  "[infinite]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (1 4) (2 2) 0 1 #f))
 (div-tensor! "[broadcast]" ((randn 2 3) (randn 2 1)))
 (flip "[both-dims]" ((randn 2 3) (0 1)))
 (foreach-norm-scalar "[inf]" (((randn 3) (randn 2 2)) +inf.0 #f))
 (fused-adam!
  "[found-inf]"
  (((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2))
   ()
   ((float32 1.0) (float32 3.0))
   0.01 0.9 0.999 0.01 1e-8 #f #f #f (float32 1.0)))
 (fused-adam!
  "[amsgrad]"
  (((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2))
   ((rand 3) (rand 2 2))
   ((float32 1.0) (float32 3.0))
   0.01 0.9 0.999 0.01 1e-8 #t #f #f #f))
 (fused-adamw!
  "[found-inf]"
  (((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2))
   ()
   ((float32 1.0) (float32 3.0))
   0.01 0.9 0.999 0.01 1e-8 #f #f #f (float32 1.0)))
 (fused-adamw!
  "[amsgrad]"
  (((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2))
   ((rand 3) (rand 2 2))
   ((float32 1.0) (float32 3.0))
   0.01 0.9 0.999 0.01 1e-8 #t #f #f #f))
 (fused-sgd!
  "[found-inf]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   5e-4 0.9 0.1 0.0 #f #f #f #f (float32 1.0)))
 (fused-sgd!
  "[nesterov]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   5e-4 0.9 0.1 0.0 #t #f #f #f #f))
 (grid-sampler-2d
  "[bicubic-reflection]"
  ((randn 2 3 4 5) (randn 2 6 7 2) 2 2 #f))
 (gru-input
  "[1-layer]"
  ((randn 2 2 3)
   (randn 1 2 4)
   ((randn 12 3) (randn 12 4) (randn 12) (randn 12))
   #t 1 0.0 #f #f #f))
 (gru-input
  "[2-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3)
   (randn 4 2 4)
   ((randn 12 3) (randn 12 4) (randn 12 3) (randn 12 4)
    (randn 12 8) (randn 12 4) (randn 12 8) (randn 12 4))
   #f 2 0.0 #f #t #t))
 (huber-loss "[none+delta-0.5]" ((randn 2 3) (randn 2 3) 0 0.5))
 (layer-norm
  "[multi-dim]"
  ((randn 2 2 3) (2 3) (randn 2 3) (randn 2 3) 1e-5 #t))
 (linalg-vector-norm "[inf]" ((randn 2 3) +inf.0 #f #f #f))
 (linalg-vector-norm "[dim-keepdim]" ((randn 2 3) 2.0 (1) #t #f))
 (lstm-input
  "[2-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3)
   ((randn 4 2 4) (randn 4 2 4))
   ((randn 16 3) (randn 16 4) (randn 16 3) (randn 16 4)
    (randn 16 8) (randn 16 4) (randn 16 8) (randn 16 4))
   #f 2 0.0 #f #t #t))
 (maximum "[broadcast]" ((randn 2 1 3) (randn 4 1)))
 (minimum "[broadcast]" ((randn 2 1 3) (randn 4 1)))
 (mean-dim "[dim-keepdim]" ((randn 2 3) (1) #t #f))
 (nll-loss "[none]" ((randn 4 3) (int64 (0 2 1 0)) #f 0 -100))
 (repeat-interleave-self-int "[flattened+output-size]" ((randn 2 3) 3 #f 18))
 (scaled-dot-product-attention
  "[bool-mask]"
  ((randn 2 3 4) (randn 2 5 4) (randn 2 5 6) (bool (1 0 1 1 0)) 0.0 #f #f #f))
 (scaled-dot-product-attention
  "[grouped-query]"
  ((randn 2 4 3 8) (randn 2 2 5 8) (randn 2 2 5 8) #f 0.0 #f #f #t))
 (sum-dim-intlist "[dim-keepdim]" ((randn 2 3) (1) #t #f))
 (topk "[unsorted]" ((randn 8) 4 -1 #t #f))
 (tril "[diag=-1]" ((randn 4 4) -1))
 (upsample-bicubic2d "[downscale-aligned]" ((randn 1 2 8 8) (4 4) #t #f #f)))
