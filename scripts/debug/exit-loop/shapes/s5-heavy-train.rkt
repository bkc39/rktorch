(require torch/nn)
(define-layer (mlp)
  (define-field* [fc1 (Linear 256 512)]
                 [fc2 (Linear 512 512)]
                 [fc3 (Linear 512 10)])
  (define-forward (x) (~> x fc1 relu fc2 relu fc3)))
(define net (with-default-device dev (mlp)))
(define opt (adam (parameters net) #:lr 0.001))
(with-default-device dev
  (for ([step (in-range 400)])
    (zero-grads! opt)
    (define loss (mse-loss (net (randn 64 256)) (randn 64 10)))
    (backward! loss)
    (step! opt)
    (when (zero? (modulo step 100)) (printf "step ~a loss ~a\n" step (item loss)))))
(with-default-device dev (randn 1200 1200))
(with-default-device dev
  (for ([_ (in-range 3000)]) (void (matmul (randn 256 256) (randn 256 256)))))
(printf "REPRO-SHAPE-OK s5\n")
(finalizer-failures)
(native-memory-use)
