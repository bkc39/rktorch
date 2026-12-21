#lang racket/base

(require (only-in racket/contract/base -> ->* listof or/c)
         (only-in racket/list take)
         (only-in torch/audio/librispeech librispeech-utterances utterance?)
         (only-in "../../torch/private/contract.rkt" define/contract-out)
         (only-in "../../torch/private/util.rkt" cache-dir env-setting))

(define/contract-out (librispeech-tree-root) ;; noqa
  (-> path?)
  (path->complete-path
   (or (env-setting "RKTORCH_LIBRISPEECH_ROOT")
       (build-path (cache-dir "RKTORCH_AUDIO_DIR" "audio") "librispeech" "dev-clean"))))

(define (split-dir root)
  (build-path root "LibriSpeech" "dev-clean"))

(define/contract-out (librispeech-tree? root) ;; noqa
  (-> path-string? boolean?)
  (directory-exists? (split-dir root)))

(define (refuse! root)
  (define audio (simplify-path (build-path root 'up 'up)))
  (raise-user-error
   'librispeech-tree
   (string-append "no LibriSpeech dev-clean at ~a: fetch it with RKTORCH_AUDIO_DIR=~a racket"
                  " -l racket/base -l torch/audio/librispeech -e '(librispeech-root \"dev-clean\")',"
                  " which extracts it to ~a, or set RKTORCH_LIBRISPEECH_ROOT to a directory holding"
                  " LibriSpeech/dev-clean")
   (split-dir root) audio (build-path audio "librispeech" "dev-clean")))

(define/contract-out (librispeech-tree-utterances root #:samples [samples #f]) ;; noqa
  (->* [path-string?] [#:samples (or/c #f exact-positive-integer?)] (listof utterance?))
  (unless (librispeech-tree? root)
    (refuse! root))
  (define all (librispeech-utterances "dev-clean" #:root root))
  (if samples (take all (min samples (length all))) all))
