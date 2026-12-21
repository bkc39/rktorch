#lang racket/base

(require (only-in racket/file make-directory*)
         (only-in racket/match match-define)
         (only-in "../../audio/data.rkt" load-audio save-audio)
         (only-in "../../audio/librispeech.rkt" librispeech-fixture-utterance utterance-path)
         (only-in "../../main.rkt" narrow))

(provide librispeech-cuts
         write-librispeech-tree!)

(define librispeech-cuts
  '(("174" "50" "0000" 5500 "A NEW SPEAKER")
    ("19" "198" "0000" 4000 "THE FIRST CUT")
    ("19" "198" "0001" 6000 "THE SECOND CUT")
    ("19" "227" "0000" 3000 "A THIRD")
    ("84" "121" "0000" 5000 "THE FOURTH")
    ("84" "121" "0001" 7000 "AND A FIFTH")
    ("84" "121" "0002" 4500 "THE SIXTH")))

(define (write-librispeech-tree! root #:split [split "dev-clean"])
  (define-values (samples rate)
    (load-audio (utterance-path (librispeech-fixture-utterance))))
  (for ([cut (in-list librispeech-cuts)])
    (match-define (list speaker chapter utt frames transcript) cut)
    (define dir (build-path root "LibriSpeech" split speaker chapter))
    (make-directory* dir)
    (define id (format "~a-~a-~a" speaker chapter utt))
    (save-audio (build-path dir (format "~a.flac" id)) (narrow samples 1 0 frames) rate)
    (call-with-output-file (build-path dir (format "~a-~a.trans.txt" speaker chapter))
      #:exists 'append
      (lambda (out) (fprintf out "~a ~a\n" id transcript)))))
