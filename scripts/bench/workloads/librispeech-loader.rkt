#lang racket/base

(require (only-in racket/contract/base ->* or/c)
         (only-in torch ~>)
         (only-in torch/audio/librispeech librispeech)
         (only-in torch/data/loader dataloader dataloader?)
         (only-in "../../../torch/private/contract.rkt" define/contract-out)
         (only-in "../librispeech-tree.rkt" librispeech-tree-utterances)
         (only-in "log-mels.rkt" mel-frames))

(define/contract-out (librispeech-loader root ;; noqa
                                         #:samples [samples #f]
                                         #:batch [batch 16]
                                         #:workers [workers 0])
  (->* [path-string?]
       [#:samples (or/c #f exact-positive-integer?)
        #:batch exact-positive-integer?
        #:workers exact-nonnegative-integer?]
       dataloader?)
  (~> root
      (librispeech-tree-utterances #:samples samples)
      (librispeech #:transform mel-frames)
      (dataloader #:batch-size batch #:workers workers #:drop-last? #t)))

(module+ main
  (require (only-in torch accelerator-if-available to)
           (only-in torch/data/loader in-dataloader)
           (only-in "../../../examples/test/private/env.rkt" env-number)
           (only-in "../librispeech-tree.rkt" librispeech-tree-root)
           (only-in "batch-log.rkt" log-batch!))

  (define epochs (env-number "EPOCHS" 2))
  (define workers (env-number "WORKERS" 0))
  (define batch (env-number "BATCH" 16))
  (define samples (env-number "SAMPLES" #f))
  (define device (accelerator-if-available))

  (define loader
    (librispeech-loader (librispeech-tree-root) #:samples samples #:batch batch #:workers workers))

  (for* ([_epoch (in-range epochs)] [(x _lengths _transcripts) (in-dataloader loader)])
    (log-batch! (to x device))))
