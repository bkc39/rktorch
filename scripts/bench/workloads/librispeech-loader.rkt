#lang racket/base

(module+ main
  (require (only-in torch accelerator-if-available ref to ~>)
           (only-in torch/audio/functional filterbank-fits? log-mel-spectrogram mel-filterbank)
           (only-in torch/audio/librispeech librispeech)
           (only-in torch/data/loader dataloader in-dataloader)
           (only-in "../../../examples/test/private/env.rkt" env-number)
           (only-in "../librispeech-tree.rkt" librispeech-tree-root librispeech-tree-utterances)
           (only-in "batch-log.rkt" log-batch!))

  (define epochs (env-number "EPOCHS" 1))
  (define workers (env-number "WORKERS" 0))
  (define batch (env-number "BATCH" 16))
  (define samples (env-number "SAMPLES" #f))
  (define device (accelerator-if-available))

  (define bank-16k
    (mel-filterbank #:n-freqs 201 #:n-mels 80 #:sample-rate 16000 #:device 'cpu))

  (define (mel-frames waveform rate)
    (log-mel-spectrogram (ref waveform 0)
                         #:sample-rate rate
                         #:filterbank (and (= rate 16000)
                                           (filterbank-fits? bank-16k waveform)
                                           bank-16k)))

  (define loader
    (~> (librispeech-tree-root)
        (librispeech-tree-utterances #:samples samples)
        (librispeech #:transform mel-frames)
        (dataloader #:batch-size batch #:workers workers #:drop-last? #t)))

  (for* ([_ (in-range epochs)] [(x _lengths _transcripts) (in-dataloader loader)])
    (log-batch! (to x device))))
