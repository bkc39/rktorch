#lang racket/base

(module+ test
  (require (only-in racket/file make-temporary-directory make-temporary-file)
           (only-in racket/list fifth remove-duplicates take)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           (only-in racket/string string-split)
           rackunit
           (only-in torch item shape sum to-dtype ~>)
           (only-in torch/audio/librispeech
                    librispeech-utterances utterance-id utterance-path utterance-transcript)
           (only-in torch/data/loader in-dataloader)
           (only-in torch/tests/private/librispeech-tree librispeech-cuts write-librispeech-tree!)
           (only-in torch/tests/private/python-env python-module-available?)
           (only-in "e2e-examples.rkt" find-examples)
           (only-in "e2e-suite.rkt" run-e2e)
           (only-in "e2e.rkt" cache-env)
           (only-in "harness.rkt" with-temporary-path)
           (only-in "librispeech-tree.rkt"
                    librispeech-tree? librispeech-tree-root librispeech-tree-utterances)
           (only-in "pytorch.rkt" pytorch-available?)
           (only-in "summary.rkt" read-records)
           (only-in "workloads/librispeech-loader.rkt" librispeech-loader))

  (define quiet (open-output-nowhere))

  (define tiny-variants
    '(("tiny-0" ("BATCH" . "2") ("SAMPLES" . "5") ("WORKERS" . "0"))
      ("tiny-2" ("BATCH" . "2") ("SAMPLES" . "5") ("WORKERS" . "2"))))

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

  (define twin?
    (and (pytorch-available?)
         (python-module-available? "torchaudio")
         (python-module-available? "torchcodec.decoders")))
  (define names (if twin? '("librispeech-loader" "py-librispeech-loader") '("librispeech-loader")))

  (define (group records g)
    (filter (lambda (r) (equal? (hash-ref r 'group) g)) records))

  (unless twin?
    (displayln (string-append "[librispeech-e2e-test] the PyTorch twin skipped:"
                              " no python3 with torch, torchaudio and torchcodec")))

  (test-case "a cache root holds the corpus where the Racket library extracts it under DIR/audio"
    (define cached (cdr (assoc "RKTORCH_LIBRISPEECH_ROOT" (cache-env "/c"))))
    (parameterize ([current-environment-variables
                    (make-environment-variables #"RKTORCH_AUDIO_DIR" #"/c/audio")])
      (check-equal? (librispeech-tree-root) (string->path cached))))

  (with-temporary-path (root (make-temporary-directory "bench-librispeech-~a"))
    (write-librispeech-tree! root)

    (test-case "the tree lists the library's utterances under #:root, the first SAMPLES when capped"
      (define all (librispeech-tree-utterances root))
      (check-equal? all (librispeech-utterances "dev-clean" #:root root))
      (check-equal? (map utterance-id all)
                    '("174-50-0000" "19-198-0000" "19-198-0001" "19-227-0000"
                      "84-121-0000" "84-121-0001" "84-121-0002"))
      (check-equal? (map utterance-transcript all) (map fifth librispeech-cuts))
      (check-true (andmap (lambda (u) (file-exists? (utterance-path u))) all))
      (check-equal? (length (librispeech-tree-utterances root #:samples 5)) 5)
      (check-equal? (length (librispeech-tree-utterances root #:samples 60)) 7))

    (test-case "the listing is in code point order, which the fixture's speakers tell from numeric"
      (define ids (map utterance-id (librispeech-tree-utterances root)))
      (define (speaker id) (~> (string-split id "-") car string->number))
      (check-equal? ids (sort ids string<?))
      (check-not-equal? ids (sort ids < #:key speaker)))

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
      (test-case "the twin's first batch is the arm's: utterance ids, shape, lengths and sum"
        (match-define (list x lengths)
          (for/first ([(x lengths _transcripts)
                       (in-dataloader (librispeech-loader root #:samples 5 #:batch 2))])
            (list x lengths)))
        (define racket-ids (~> (librispeech-tree-utterances root #:samples 5) (take 2)
                               (map utterance-id _)))
        (define racket-sum (~> x (to-dtype 'float64) sum item))
        (for ([r (in-list runs)] #:when (equal? (hash-ref r 'case) "py-librispeech-loader"))
          (define meta (hash-ref r 'meta))
          (define first-batch (hash-ref meta 'first_batch))
          (check-equal? (hash-ref meta 'utterances) 5)
          (check-equal? (hash-ref first-batch 'ids) racket-ids)
          (check-equal? (hash-ref first-batch 'shape) (shape x))
          (check-equal? (hash-ref first-batch 'lengths) lengths)
          (check-= (hash-ref first-batch 'sum) racket-sum (* 1e-5 (abs racket-sum)))))))

  (with-temporary-path (empty (make-temporary-directory "bench-librispeech-~a"))
    (define (refusals root)
      (define log (open-output-string))
      (define records (run names (list (car tiny-variants)) log #:root root))
      (check-equal? (map (lambda (r) (hash-ref r 'case)) (group records "error")) names)
      (check-equal? (group records "summary") '())
      (get-output-string log))

    (test-case "without the corpus at a root set by hand each side refuses, naming where to put it"
      (define hint (format "no LibriSpeech dev-clean at ~a: put LibriSpeech/dev-clean under ~a"
                           (build-path empty "LibriSpeech" "dev-clean") empty))
      (check-equal? (length (regexp-match* (regexp-quote hint) (refusals empty))) (length names)))

    (test-case "without the corpus at the cache's root each side refuses, naming how to fetch it"
      (define audio (build-path empty "audio"))
      (define hint (format "RKTORCH_AUDIO_DIR=~a racket -l racket/base -l torch/audio/librispeech" audio))
      (check-equal? (~> (build-path audio "librispeech" "dev-clean")
                        refusals
                        (regexp-match* (regexp-quote hint) _)
                        length)
                    (length names))))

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
