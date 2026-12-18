#lang racket/base

(require (only-in racket/contract/base -> ->* listof or/c)
         (only-in racket/file file->lines find-files)
         (only-in racket/list append-map take)
         (only-in racket/match match-define)
         (only-in threading ~>)
         (only-in torch/audio/librispeech parse-trans-line utterance utterance? utterance-id)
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

(define (transcript-file? p)
  (regexp-match? #rx"[.]trans[.]txt$" (path->string p)))

(define (chapter-utterances trans)
  (define-values (chapter _name _dir?) (split-path trans))
  (for*/list ([line (in-list (file->lines trans))]
              [entry (in-value (parse-trans-line line))]
              #:when entry)
    (match-define (cons id transcript) entry)
    (utterance id (build-path chapter (format "~a.flac" id)) transcript)))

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
  (define all
    (~> (split-dir root)
        (find-files transcript-file? _)
        (append-map chapter-utterances _)
        (sort string<? #:key utterance-id)))
  (if samples (take all (min samples (length all))) all))
