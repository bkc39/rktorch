#lang racket/base

(module+ main
  (require (only-in torch accelerator-if-available to ~>)
           (only-in torch/audio/librispeech librispeech)
           (only-in torch/data/loader dataloader in-dataloader)
           (only-in "../../../examples/test/private/env.rkt" env-number)
           (only-in "../librispeech-tree.rkt" librispeech-tree-root librispeech-tree-utterances)
           (only-in "batch-log.rkt" log-batch!)
           (only-in "log-mels.rkt" mel-frames))

  (define epochs (env-number "EPOCHS" 2))
  (define workers (env-number "WORKERS" 0))
  (define batch (env-number "BATCH" 16))
  (define samples (env-number "SAMPLES" #f))
  (define device (accelerator-if-available))

  (define loader
    (~> (librispeech-tree-root)
        (librispeech-tree-utterances #:samples samples)
        (librispeech #:transform mel-frames)
        (dataloader #:batch-size batch #:workers workers #:drop-last? #t)))

  (for* ([_epoch (in-range epochs)] [(x _lengths _transcripts) (in-dataloader loader)])
    (log-batch! (to x device))))
