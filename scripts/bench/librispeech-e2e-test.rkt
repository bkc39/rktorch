#lang racket/base

(module+ test
  (require (only-in racket/file make-directory* make-temporary-directory make-temporary-file)
           (only-in racket/list fifth remove-duplicates take)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in torch item narrow shape sum to-dtype ~>)
           (only-in torch/audio/data load-audio save-audio)
           (only-in torch/audio/librispeech
                    librispeech librispeech-fixture-utterance utterance-id utterance-path
                    utterance-transcript)
           (only-in torch/data/loader dataset-batch default-collate)
           (only-in torch/tests/private/python-env python-module-available?)
           (only-in "e2e-examples.rkt" find-examples)
           (only-in "e2e-suite.rkt" run-e2e)
           (only-in "e2e.rkt" cache-env)
           (only-in "harness.rkt" with-temporary-path)
           (only-in "librispeech-tree.rkt"
                    librispeech-tree? librispeech-tree-root librispeech-tree-utterances)
           (only-in "pytorch.rkt" pytorch-available?)
           (only-in "summary.rkt" read-records)
           (only-in "workloads/log-mels.rkt" mel-frames))

  (define quiet (open-output-nowhere))

  (define cuts
    '(("19" "198" "0000" 4000 "THE FIRST CUT")
      ("19" "198" "0001" 6000 "THE SECOND CUT")
      ("19" "227" "0000" 3000 "A THIRD")
      ("84" "121" "0000" 5000 "THE FOURTH")
      ("84" "121" "0001" 7000 "AND A FIFTH")
      ("84" "121" "0002" 4500 "THE SIXTH")))

  (define tiny-variants
    '(("tiny-0" ("BATCH" . "2") ("SAMPLES" . "5") ("WORKERS" . "0"))
      ("tiny-2" ("BATCH" . "2") ("SAMPLES" . "5") ("WORKERS" . "2"))))

  (define (write-tree! root)
    (define-values (samples rate)
      (load-audio (utterance-path (librispeech-fixture-utterance))))
    (for ([cut (in-list cuts)])
      (match-define (list speaker chapter utt frames transcript) cut)
      (define dir (build-path root "LibriSpeech" "dev-clean" speaker chapter))
      (make-directory* dir)
      (define id (format "~a-~a-~a" speaker chapter utt))
      (save-audio (build-path dir (format "~a.flac" id)) (narrow samples 1 0 frames) rate)
      (call-with-output-file (build-path dir (format "~a-~a.trans.txt" speaker chapter))
        #:exists 'append
        (lambda (out) (fprintf out "~a ~a\n" id transcript)))))

  (define (records-of thunk)
    (with-temporary-path (path (make-temporary-file "bench-~a.jsonl"))
      (call-with-output-file path #:exists 'truncate thunk)
      (read-records (list path))))

  (define (run names variants log #:root root)
    (define env (environment-variables-copy (current-environment-variables)))
    (environment-variables-set! env #"RKTORCH_LIBRISPEECH_ROOT" (path->bytes root))
    (parameterize ([current-environment-variables env])
      (records-of (lambda (out)
                    (run-e2e (find-examples names) #:rounds 1 #:full? #f #:variants variants
                             #:cache #f #:max-load #f #:libtorch "x" #:out out #:log log
                             #:time-limit 900)))))

  (define twin? (and (pytorch-available?) (python-module-available? "torchaudio")))
  (define names (if twin? '("librispeech-loader" "py-librispeech-loader") '("librispeech-loader")))

  (define (group records g)
    (filter (lambda (r) (equal? (hash-ref r 'group) g)) records))

  (unless twin?
    (displayln "[librispeech-e2e-test] the PyTorch twin skipped: no python3 with torch and torchaudio"))

  (test-case "a cache root holds the corpus where the Racket library extracts it under DIR/audio"
    (define cached (cdr (assoc "RKTORCH_LIBRISPEECH_ROOT" (cache-env "/c"))))
    (parameterize ([current-environment-variables
                    (make-environment-variables #"RKTORCH_AUDIO_DIR" #"/c/audio")])
      (check-equal? (librispeech-tree-root) (string->path cached))))

  (with-temporary-path (root (make-temporary-directory "bench-librispeech-~a"))
    (write-tree! root)

    (test-case "the tree lists its utterances in id order, the first SAMPLES of them when capped"
      (define all (librispeech-tree-utterances root))
      (check-equal? (map utterance-id all)
                    '("19-198-0000" "19-198-0001" "19-227-0000"
                      "84-121-0000" "84-121-0001" "84-121-0002"))
      (check-equal? (map utterance-transcript all) (map fifth cuts))
      (check-true (andmap (lambda (u) (file-exists? (utterance-path u))) all))
      (check-equal? (length (librispeech-tree-utterances root #:samples 5)) 5)
      (check-equal? (length (librispeech-tree-utterances root #:samples 60)) 6))

    (test-case "the root is RKTORCH_LIBRISPEECH_ROOT, else the split the Racket library extracts"
      (parameterize ([current-environment-variables (make-environment-variables
                                                     #"RKTORCH_LIBRISPEECH_ROOT" (path->bytes root)
                                                     #"RKTORCH_AUDIO_DIR" #"/a")])
        (check-equal? (librispeech-tree-root) root)
        (putenv "RKTORCH_LIBRISPEECH_ROOT" "")
        (check-equal? (librispeech-tree-root) (string->path "/a/librispeech/dev-clean"))))

    (define tiny-records (run names tiny-variants quiet #:root root))
    (define runs (group tiny-records "run"))

    (test-case "the arm runs under e2e at its short settings, two epochs of whole batches of five"
      (check-equal? (group tiny-records "error") '())
      (check-equal? (length runs) (* 2 (length names)))
      (check-equal? (remove-duplicates (map (lambda (r) (hash-ref r 'steps)) runs)) '(4)
                    "two epochs of the five utterances in whole batches of two")
      (check-equal? (length (group tiny-records "summary")) (* 2 (length names))))

    (when twin?
      (test-case "the twin's first batch is the Racket side's: shape, lengths and sum"
        (define-values (x lengths _transcripts)
          (~> (librispeech-tree-utterances root)
              (take 2)
              (librispeech #:transform mel-frames)
              (dataset-batch '(0 1) default-collate)))
        (define racket-sum (~> x (to-dtype 'float64) sum item))
        (for ([r (in-list runs)] #:when (equal? (hash-ref r 'case) "py-librispeech-loader"))
          (define meta (hash-ref r 'meta))
          (define first-batch (hash-ref meta 'first_batch))
          (check-equal? (hash-ref meta 'utterances) 5)
          (check-equal? (hash-ref first-batch 'shape) (shape x))
          (check-equal? (hash-ref first-batch 'lengths) lengths)
          (check-= (hash-ref first-batch 'sum) racket-sum (* 1e-5 (abs racket-sum)))))))

  (with-temporary-path (empty (make-temporary-directory "bench-librispeech-~a"))
    (test-case "without the corpus each side refuses, naming how to fetch it"
      (define log (open-output-string))
      (define records (run names (list (car tiny-variants)) log #:root empty))
      (check-equal? (map (lambda (r) (hash-ref r 'case)) (group records "error")) names)
      (check-equal? (group records "summary") '())
      (define refusals
        (regexp-match* #rx"no LibriSpeech dev-clean at [^\n]*librispeech-root \"dev-clean\""
                       (get-output-string log)))
      (check-equal? (length refusals) (length names))))

  (define real-root (librispeech-tree-root))
  (if (librispeech-tree? real-root)
      (test-case "the arm runs on the real dev-clean"
        (define records
          (run names '(("real" ("BATCH" . "16") ("SAMPLES" . "32"))) quiet #:root real-root))
        (check-equal? (group records "error") '())
        (check-equal? (remove-duplicates (map (lambda (r) (hash-ref r 'steps)) (group records "run")))
                      '(4)))
      (printf "[librispeech-e2e-test] dev-clean skipped: no LibriSpeech dev-clean under ~a\n"
              real-root)))
