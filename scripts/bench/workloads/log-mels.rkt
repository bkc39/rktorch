#lang racket/base

(require (only-in racket/contract/base ->)
         (only-in torch ref tensor?)
         (only-in torch/audio/functional filterbank-fits? log-mel-spectrogram mel-filterbank)
         (only-in "../../../torch/private/contract.rkt" define/contract-out))

(define sample-rate 16000)
(define n-fft 400)

(define bank
  (mel-filterbank #:n-freqs (add1 (quotient n-fft 2)) #:n-mels 80 #:sample-rate sample-rate
                  #:device 'cpu))

(define/contract-out (mel-frames waveform rate) ;; noqa
  (-> tensor? exact-positive-integer? tensor?)
  (log-mel-spectrogram (ref waveform 0)
                       #:sample-rate rate
                       #:n-fft n-fft
                       #:filterbank (and (= rate sample-rate)
                                         (filterbank-fits? bank waveform)
                                         bank)))
