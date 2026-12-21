#lang racket/base

(require (only-in racket/contract/base -> ->* listof or/c)
         (only-in racket/list take)
         (only-in racket/match == match)
         (only-in threading ~>)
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

(define (cache-audio-dir root)
  (match (~> root path->complete-path simplify-path explode-path reverse)
    [(list* (== (string->path "dev-clean")) (== (string->path "librispeech")) (? pair? audio))
     (apply build-path (reverse audio))]
    [_ #f]))

(define (refuse! root)
  (define audio (cache-audio-dir root))
  (raise-user-error
   'librispeech-tree "no LibriSpeech dev-clean at ~a: ~a" (split-dir root)
   (if audio
       (format (string-append "fetch it with RKTORCH_AUDIO_DIR=~a racket -l racket/base"
                              " -l torch/audio/librispeech -e '(librispeech-root \"dev-clean\")',"
                              " which extracts it to ~a, or set RKTORCH_LIBRISPEECH_ROOT to a"
                              " directory holding LibriSpeech/dev-clean")
               audio (build-path audio "librispeech" "dev-clean"))
       (format "put LibriSpeech/dev-clean under ~a" root))))

(define/contract-out (librispeech-tree-utterances root #:samples [samples #f]) ;; noqa
  (->* [path-string?] [#:samples (or/c #f exact-positive-integer?)] (listof utterance?))
  (unless (librispeech-tree? root)
    (refuse! root))
  (define all (librispeech-utterances "dev-clean" #:root root))
  (if samples (take all (min samples (length all))) all))
