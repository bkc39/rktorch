#lang racket/base

(require (only-in racket/contract/base -> ->* listof or/c)
         (only-in racket/file find-files)
         (only-in racket/list append-map take)
         (only-in threading ~>)
         (only-in torch/audio/librispeech parse-trans-line utterance utterance? utterance-id)
         (only-in "../../torch/private/contract.rkt" define/contract-out)
         (only-in "../../torch/private/util.rkt" cache-dir env-setting))

(define fetch-command
  "racket -l racket/base -l torch/audio/librispeech -e '(librispeech-root \"dev-clean\")'")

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
  (with-input-from-file trans
    (lambda ()
      (for*/list ([line (in-lines)]
                  [entry (in-value (parse-trans-line line))]
                  #:when entry)
        (utterance (car entry) (build-path chapter (format "~a.flac" (car entry))) (cdr entry))))))

(define/contract-out (librispeech-tree-utterances root #:samples [samples #f]) ;; noqa
  (->* [path-string?] [#:samples (or/c #f exact-positive-integer?)] (listof utterance?))
  (unless (librispeech-tree? root)
    (raise-user-error 'librispeech-tree
                      "no LibriSpeech dev-clean at ~a: fetch it with ~a, or set RKTORCH_LIBRISPEECH_ROOT to a directory holding LibriSpeech/dev-clean"
                      (split-dir root) fetch-command))
  (define all
    (~> (split-dir root)
        (find-files transcript-file? _)
        (append-map chapter-utterances _)
        (sort string<? #:key utterance-id)))
  (if (and samples (< samples (length all))) (take all samples) all))
