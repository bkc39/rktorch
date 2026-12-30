((amp-foreach-non-finite-check-and-unscale!
  "[finite]"
  (((randn 3) (randn 2 2)) (float32 0.0) (float32 0.5)))
 (amp-foreach-non-finite-check-and-unscale!
  "[non-finite]"
  (((cycle float32 (+inf.0 -inf.0 +nan.0) 3) (randn 2 2)) (float32 0.0) (float32 0.5)))
 (amp-update-scale! "[found-inf]" ((float32 65536.0) (int32 0) (float32 1.0) 2.0 0.5 2))
 (amp-update-scale!
  "[found-inf+backoff-0.25]"
  ((float32 65536.0) (int32 0) (float32 1.0) 2.0 0.25 2))
 (amp-update-scale! "[waits]" ((float32 65536.0) (int32 0) (float32 0.0) 2.0 0.5 2))
 (avg-pool1d "[without-padding]" ((randn 1 2 6) (3) (2) (1) #f #f))
 (avg-pool3d "[without-padding]" ((randn 1 2 4 4 4) (3 3 3) (2 2 2) (1 1 1) #f #f #f))
 (batch-norm
  "[training+no-stats+no-affine]"
  ((randn 2 3 4 4) #f #f #f #f #t 0.1 1e-5 #t))
 (batch-norm-update-stats "[running-stats]" ((randn 4 3) (randn 3) (rand 3) 0.1))
 (bincount "[5-bins]" ((int64 (0 1 1)) #f 5))
 (bucketize-scalar
  "[no-double-holds]"
  (9007199254740993 (int64 (9007199254740992 9007199254740993)) #f #f))
 (choose-qparams-optimized
  "[outlier+20-bins]"
  ((float32 (0.0 1.0 1.5 2.0 1.0 0.5 1.5 9.0)) 8 20 0.16 2))
 (choose-qparams-optimized
  "[outlier+200-bins]"
  ((float32 (0.0 1.0 1.5 2.0 1.0 0.5 1.5 9.0)) 8 200 0.16 4))
 (col2im "[all-others]" ((randn 1 6 15) (5 7) (2 3) (2 1) (1 0) (1 2)))
 (column-stack "[vectors]" (((randn 3) (randn 3))))
 (conv-transpose1d
  "[stride-2+output-padding]"
  ((randn 1 2 4) (randn 2 3 3) #f (2) (1) (1) 1 (1)))
 (conv-transpose2d-input
  "[stride-2+output-padding]"
  ((randn 1 2 4 4) (randn 2 3 3 3) (randn 3) (2 2) (0 0) (1 1) 1 (1 1)))
 (conv-transpose2d-input
  "[groups-2+dilation-2]"
  ((randn 1 4 4 4) (randn 4 3 3 3) (randn 6) (1 1) (0 0) (0 0) 2 (2 2)))
 (conv-transpose3d-input
  "[stride-2+output-padding]"
  ((randn 1 2 3 3 3) (randn 2 1 2 2 2) #f (2 2 2) (0 0 0) (1 0 1) 1 (1 1 1)))
 (conv1d "[groups-2]" ((randn 1 4 8) (randn 2 2 3) (randn 2) (1) (0) (1) 2))
 (conv2d "[groups-2]" ((randn 1 4 5 6) (randn 2 2 3 3) (randn 2) (1 1) (0 0) (1 1) 2))
 (conv3d
  "[groups-2]"
  ((randn 1 4 3 3 3) (randn 2 2 2 2 2) #f (1 1 1) (0 0 0) (1 1 1) 2))
 (convolution "[groups-2]" ((randn 1 4 8) (randn 2 2 3) #f (1) (0) (1) #f (0) 2))
 (cross-entropy-loss "[none]" ((randn 4 3) (int64 (0 2 1 0)) #f 0 -100 0.0))
 (ctc-loss-intlist
  "[zero-infinity]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (1 4) (2 2) 0 1 #t))
 (ctc-loss-intlist
  "[infinite]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (1 4) (2 2) 0 1 #f))
 (ctc-loss-tensor
  "[zero-infinity]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (int64 (1 4)) (int64 (2 2)) 0 1 #t))
 (ctc-loss-tensor
  "[infinite]"
  ((randn 4 2 5) (int64 ((1 2) (3 4))) (int64 (1 4)) (int64 (2 2)) 0 1 #f))
 (detach! "[dim-of-1]" ((randn 2 1 3)))
 (diagonal-scatter "[dims-2-and-0]" ((randn 2 3 4) (randn 3 2) -1 2 0))
 (div-tensor! "[broadcast]" ((randn 2 3) (randn 2 1)))
 (embedding-bag
  "[per-sample-weights]"
  ((randn 4 3) (int64 (0 2 1 3 0)) (int64 (0 2 3)) #f 0 #f (randn 5) #f))
 (embedding-bag-padding-idx
  "[per-sample-weights]"
  ((randn 4 3) (int64 (0 2 1 3 0)) (int64 (0 2 3)) #f 0 #f (randn 5) #f 1))
 (fake-quantize-per-tensor-affine "[clamps]" ((randn 3 4) 0.1 3 -5 5))
 (fake-quantize-per-tensor-affine-cachemask "[clamps]" ((randn 3 4) 0.1 3 -5 5))
 (fake-quantize-per-tensor-affine-tensor-qparams
  "[wide]"
  ((randn 3 4) (float32 0.1) (int32 3) -20 20))
 (flip "[both-dims]" ((randn 2 3) (0 1)))
 (foreach-norm-scalar "[inf]" (((randn 3) (randn 2 2)) +inf.0 #f))
 (fused-adam!
  "[found-inf]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2)) () ((float32 1.0) (float32 3.0)) 0.01 0.9 0.999 0.01 1e-8 #f #f
   #f (float32 1.0)))
 (fused-adam!
  "[amsgrad]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2)) ((rand 3) (rand 2 2)) ((float32 1.0) (float32 3.0)) 0.01 0.9
   0.999 0.01 1e-8 #t #f #f #f))
 (fused-adamw!
  "[found-inf]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2)) () ((float32 1.0) (float32 3.0)) 0.01 0.9 0.999 0.01 1e-8 #f #f
   #f (float32 1.0)))
 (fused-adamw!
  "[amsgrad]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2))
   ((rand 3) (rand 2 2)) ((rand 3) (rand 2 2)) ((float32 1.0) (float32 3.0)) 0.01 0.9
   0.999 0.01 1e-8 #t #f #f #f))
 (fused-sgd!
  "[found-inf]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) 5e-4 0.9 0.1
   0.0 #f #f #f #f (float32 1.0)))
 (fused-sgd!
  "[nesterov]"
  (((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) ((randn 3) (randn 2 2)) 5e-4 0.9 0.1
   0.0 #t #f #f #f #f))
 (glu-jvp "[dim-1]" ((randn 3 2) (randn 3 4) (randn 3 4) 1))
 (gradient-scalarrayarray "[dims-1-and-0]" ((randn 4 5) (0.5 2.0) (1 0) 1))
 (gradient-tensorarray
  "[dims-1-and-0]"
  ((randn 4 3) ((float32 (0.0 2.0 3.0)) (float32 (0.0 1.0 3.0 4.0))) (1 0) 1))
 (gradient-tensorarrayint "[dim-1]" ((randn 4 3) ((float32 (0.0 2.0 3.0))) 1 1))
 (grid-sampler "[volume]" ((randn 1 2 3 3 3) (rand 1 2 2 2 3) 0 0 #f))
 (grid-sampler-2d "[bicubic-reflection]" ((randn 2 3 4 5) (randn 2 6 7 2) 2 2 #f))
 (gru-data
  "[1-layer-bidirectional-no-bias]"
  ((randn 5 3) (int64 (2 2 1)) (randn 2 2 4)
   ((randn 12 3) (randn 12 4) (randn 12 3) (randn 12 4)) #f 1 0.0 #f #t))
 (gru-input
  "[1-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3) (randn 2 2 4) ((randn 12 3) (randn 12 4) (randn 12 3) (randn 12 4)) #f
   1 0.0 #f #t #t))
 (hstack "[vectors]" (((randn 3) (randn 3))))
 (huber-loss "[none+delta-0.5]" ((randn 2 3) (randn 2 3) 0 0.5))
 ((index-reduce index-reduce!)
  "[dim-1]"
  ((randn 3 4) 1 (int64 (0 0 2 3)) (randn 3 4) "amax" #t))
 (isin-scalar-tensor
  "[no-double-holds]"
  (9007199254740993 (int64 (9007199254740992 9007199254740994)) #f #f))
 (layer-norm "[multi-dim]" ((randn 2 2 3) (2 3) (randn 2 3) (randn 2 3) 1e-5 #t))
 (linalg-ldl-solve
  "[2-by-2-block]"
  ((float32 ((0.0 0.0) (2.0 0.0))) (int32 (-2 -2)) (randn 2 3) #f))
 (linalg-lu-solve
  "[no-swap]"
  ((float32 ((3.0 1.0) (0.5 2.0))) (int32 (1 2)) (randn 2 2) #t #f))
 (linalg-matrix-rank-atol-rtol-float
  "[hermitian]"
  ((float32 ((0.0 1.0) (0.0 0.0))) #f #f #t))
 (linalg-matrix-rank-atol-rtol-tensor
  "[hermitian]"
  ((float32 ((0.0 1.0) (0.0 0.0))) #f #f #t))
 (linalg-tensorinv "[ind-1]" ((randn 6 2 3) 1))
 (linalg-vector-norm "[inf]" ((randn 2 3) +inf.0 #f #f #f))
 (linalg-vector-norm "[dim-keepdim]" ((randn 2 3) 2.0 (1) #t #f))
 (lstm-data
  "[1-layer-bidirectional-no-bias]"
  ((randn 5 3) (int64 (2 2 1)) ((randn 2 2 4) (randn 2 2 4))
   ((randn 16 3) (randn 16 4) (randn 16 3) (randn 16 4)) #f 1 0.0 #f #t))
 (lstm-input
  "[1-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3) ((randn 2 2 4) (randn 2 2 4))
   ((randn 16 3) (randn 16 4) (randn 16 3) (randn 16 4)) #f 1 0.0 #f #t #t))
 (lu-solve "[no-swap]" ((randn 2 3) (float32 ((3.0 1.0) (0.5 2.0))) (int32 (1 2))))
 (lu-unpack "[no-swap]" ((float32 ((3.0 1.0) (0.5 2.0))) (int32 (1 2)) #t #t))
 (maximum "[broadcast]" ((randn 2 1 3) (randn 4 1)))
 (mean-dim "[dim-keepdim]" ((randn 2 3) (1) #t #f))
 (minimum "[broadcast]" ((randn 2 1 3) (randn 4 1)))
 (mkldnn-convolution "[groups-2]" ((randn 1 4 5) (randn 2 2 3) #f (0) (1) (1) 2))
 (moveaxis-int "[dims-0-and-2]" ((randn 2 3 4) 0 2))
 (movedim-int "[dims-0-and-2]" ((randn 2 3 4) 0 2))
 (nan-to-num "[infinities]" ((cycle float32 (+nan.0 +inf.0 -inf.0 1.0) 4) 0.5 2.0 -3.0))
 (nan-to-num!
  "[infinities]"
  ((cycle float32 (+nan.0 +inf.0 -inf.0 1.0) 4) 0.5 2.0 -3.0))
 (native-batch-norm
  "[running-stats]"
  ((randn 2 3 4) (randn 3) (randn 3) (randn 3) (rand 3) #f 0.1 1e-5))
 (native-batch-norm
  "[training]"
  ((randn 2 3 4) (randn 3) (randn 3) (randn 3) (rand 3) #t 0.2 1e-5))
 (native-batch-norm
  "[training+momentum-0.1]"
  ((randn 2 3 4) (randn 3) (randn 3) (randn 3) (rand 3) #t 0.1 1e-5))
 (native-group-norm "[3-by-6-by-2]" ((randn 3 6 2) (randn 6) (randn 6) 3 6 2 3 1e-5))
 (nll-loss "[none]" ((randn 4 3) (int64 (0 2 1 0)) #f 0 -100))
 (nll-loss-nd
  "[images]"
  ((randn 2 3 2 2) (int64 (((0 1) (2 0)) ((1 1) (0 2)))) #f 1 -100))
 (nll-loss2d
  "[weight]"
  ((randn 2 3 2 2) (int64 (((0 1) (2 0)) ((1 1) (0 2)))) (rand 3) 1 -100))
 (nll-loss2d-forward
  "[weight]"
  ((randn 2 3 2 2) (int64 (((0 1) (2 0)) ((1 1) (0 2)))) (rand 3) 1 -100))
 (one-hot "[5-classes]" ((int64 (0 1 2)) 5))
 (repeat-interleave-self-int "[flattened+output-size]" ((randn 2 3) 3 #f 18))
 (repeat-interleave-self-tensor "[dim-1]" ((randn 3 2) (int64 (2 1)) 1 3))
 (resize-as "[3-by-2]" ((randn 2 3) (randn 3 2) #f))
 (rnn-relu-data
  "[1-layer-bidirectional-no-bias]"
  ((randn 5 3) (int64 (2 2 1)) (randn 2 2 4)
   ((randn 4 3) (randn 4 4) (randn 4 3) (randn 4 4)) #f 1 0.0 #f #t))
 (rnn-relu-input
  "[1-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3) (randn 2 2 4) ((randn 4 3) (randn 4 4) (randn 4 3) (randn 4 4)) #f 1
   0.0 #f #t #t))
 (rnn-tanh-data
  "[1-layer-bidirectional-no-bias]"
  ((randn 5 3) (int64 (2 2 1)) (randn 2 2 4)
   ((randn 4 3) (randn 4 4) (randn 4 3) (randn 4 4)) #f 1 0.0 #f #t))
 (rnn-tanh-input
  "[1-layer-bidirectional-batch-first-no-bias]"
  ((randn 2 5 3) (randn 2 2 4) ((randn 4 3) (randn 4 4) (randn 4 3) (randn 4 4)) #f 1
   0.0 #f #t #t))
 (scaled-dot-product-attention
  "[bool-mask]"
  ((randn 2 3 4) (randn 2 5 4) (randn 2 5 6) (bool (1 0 1 1 0)) 0.0 #f #f #f))
 (scaled-dot-product-attention
  "[grouped-query]"
  ((randn 2 4 3 8) (randn 2 2 5 8) (randn 2 2 5 8) #f 0.0 #f #f #t))
 (scaled-dot-product-attention
  "[dropout]"
  ((randn 2 3 4) (randn 2 5 4) (randn 2 5 6) #f 0.5 #f #f #f))
 (segment-reduce "[offsets]" ((randn 5 2) "sum" #f #f (int64 (0 2)) 0 #f #f))
 (segment-reduce "[axis-1]" ((randn 2 5) "sum" (int64 ((2 3) (1 4))) #f #f 1 #f #f))
 (slice-scatter "[every-second-column]" ((randn 4 6) (randn 4 2) 1 1 5 2))
 (slow-conv-dilated2d
  "[kernel-3]"
  ((randn 1 2 5 5) (randn 3 2 3 3) (3 3) #f (1 1) (0 0) (1 1)))
 (slow-conv-dilated3d
  "[kernel-3]"
  ((randn 1 2 4 4 4) (randn 3 2 3 3 3) (3 3 3) #f (1 1 1) (0 0 0) (1 1 1)))
 (slow-conv-transpose3d
  "[kernel-3]"
  ((randn 1 2 3 3 3) (randn 2 1 3 3 3) (3 3 3) #f (1 1 1) (0 0 0) (0 0 0) (1 1 1)))
 (sum-dim-intlist "[dim-keepdim]" ((randn 2 3) (1) #t #f))
 (swapaxes "[dims-0-and-2]" ((randn 2 3 4) 0 2))
 (swapdims "[dims-0-and-2]" ((randn 2 3 4) 0 2))
 (thnn-conv2d "[kernel-3]" ((randn 1 2 5 5) (randn 3 2 3 3) (3 3) #f (1 1) (0 0)))
 (topk "[unsorted]" ((randn 8) 4 -1 #t #f))
 (transpose-int "[dims-0-and-2]" ((randn 2 3 4) 0 2))
 (tril "[diag=-1]" ((randn 4 4) -1))
 (unflatten-dense-tensors "[2-by-2-first]" ((randn 6) ((randn 2 2) (randn 2))))
 (unflatten-int "[dim-1]" ((randn 2 12 2) 1 (3 4)))
 (upsample-bicubic2d "[downscale-aligned]" ((randn 1 2 8 8) (4 4) #t #f #f))
 ((alias atleast-1d atleast-2d conj conj-physical dequantize-self detach lift lift-fresh
         positive real resolve-conj resolve-neg)
  "[rank-0]"
  ((float32 1.5)))
 ((alias atleast-1d atleast-2d conj conj-physical dequantize-self detach lift lift-fresh
         positive real resolve-conj resolve-neg)
  "[int64]"
  ((int64 (1 2))))
 ((alias atleast-1d atleast-2d conj conj-physical detach lift lift-fresh positive real
         resolve-conj resolve-neg)
  "[complex]"
  ((complex (randn 2 3) (randn 2 3))))
 ((alias detach lift lift-fresh positive resolve-conj resolve-neg)
  "[conjugated]"
  ((conj (complex (randn 2 3) (randn 2 3)))))
 ((alias detach lift lift-fresh positive resolve-conj resolve-neg)
  "[negated]"
  ((imag (conj (complex (randn 2 3) (randn 2 3))))))
 ((alias detach lift lift-fresh) "[bool]" ((bool (1 0))))
 ((detach! sgn sgn! t) "[complex]" ((complex (randn 2 3) (randn 2 3))))
 ((i0 special-i0) "[float16]" ((float16 (0.5 1.5))))
 ((dot vdot)
  "[complex]"
  ((complex (randn 3) (randn 3)) (complex (randn 3) (randn 3))))
 (chain-matmul "[one-matrix]" (((randn 2 3))))
 ((add-scalar sub-scalar subtract-scalar) "[other-0.5]" ((int64 (1 2)) 0.5 1))
 ((add-scalar! sub-scalar! subtract-scalar!) "[other-wraps]" ((uint8 (1 2)) 300 1))
 (argsort-stable "[30-ties]" ((cycle float32 (1.0 0.0) 30) #f 0 #f))
 (argsort-stable "[30-ties+stable]" ((cycle float32 (1.0 0.0) 30) #t 0 #f))
 (cdist
  "[30-far-points]"
  ((cycle float32 (4096.0 4097.0) 30 1) (cycle float32 (4096.0 4097.0) 30 1) 2.0 #f))
 (cdist
  "[30-far-points+no-matmul]"
  ((cycle float32 (4096.0 4097.0) 30 1) (cycle float32 (4096.0 4097.0) 30 1) 2.0 2))
 (cdist
  "[2-far-points+matmul]"
  ((float32 ((4096.0) (4097.0))) (float32 ((4096.0) (4097.0))) 2.0 1))
 (gru-input
  "[1-layer-bidirectional-no-bias]"
  ((randn 2 5 3) (randn 2 5 4) ((randn 12 3) (randn 12 4) (randn 12 3) (randn 12 4)) #f
   1 0.0 #f #t #f))
 (lstm-input
  "[1-layer-bidirectional-no-bias]"
  ((randn 2 5 3) ((randn 2 5 4) (randn 2 5 4))
   ((randn 16 3) (randn 16 4) (randn 16 3) (randn 16 4)) #f 1 0.0 #f #t #f))
 ((rnn-relu-input rnn-tanh-input)
  "[1-layer-bidirectional-no-bias]"
  ((randn 2 5 3) (randn 2 5 4) ((randn 4 3) (randn 4 4) (randn 4 3) (randn 4 4)) #f 1
   0.0 #f #t #f))
 (isin-tensor-tensor "[repeats]" ((int64 (1 1 2)) (cycle int64 (5) 20) #f #f))
 (isin-tensor-tensor "[repeats+assume-unique]" ((int64 (1 1 2)) (cycle int64 (5) 20) #t #f))
 (linalg-ldl-factor
  "[complex]"
  ((complex (float32 ((2.0 1.0) (1.0 3.0))) (float32 ((1.0 1.0) (-1.0 2.0)))) #f))
 (linalg-ldl-factor
  "[complex+hermitian]"
  ((complex (float32 ((2.0 1.0) (1.0 3.0))) (float32 ((1.0 1.0) (-1.0 2.0)))) #t))
 (linalg-ldl-factor-ex
  "[complex]"
  ((complex (float32 ((2.0 1.0) (1.0 3.0))) (float32 ((1.0 1.0) (-1.0 2.0)))) #f #f))
 (linalg-ldl-factor-ex
  "[complex+hermitian]"
  ((complex (float32 ((2.0 1.0) (1.0 3.0))) (float32 ((1.0 1.0) (-1.0 2.0)))) #t #f))
 (linalg-ldl-solve
  "[complex]"
  ((complex (float32 ((2.0 0.0) (0.5 2.0))) (float32 ((0.0 0.0) (-0.5 0.0)))) (int32 (1 2))
   (complex (randn 2 3) (randn 2 3)) #f))
 (linalg-ldl-solve
  "[complex+hermitian]"
  ((complex (float32 ((2.0 0.0) (0.5 2.0))) (float32 ((0.0 0.0) (-0.5 0.0)))) (int32 (1 2))
   (complex (randn 2 3) (randn 2 3)) #t))
 (linalg-vecdot
  "[complex]"
  ((complex (randn 2 3) (randn 2 3)) (complex (randn 2 3) (randn 2 3)) -1))
 ((moveaxis-intlist movedim-intlist) "[0-1-to-1-2]" ((randn 2 3 4) (0 1) (1 2))))
