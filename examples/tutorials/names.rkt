#lang racket/base

(require (only-in racket/file file->lines)
         (only-in racket/match match-define)
         (only-in racket/path file-name-from-path path-has-extension?)
         torch torch/data/loader torch/nn)

(define allowed-characters
  "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,;'_")

(define n-letters (length allowed-characters))

(define letter-indices
  (for/hasheqv ([letter (in-string allowed-characters)] [i (in-naturals)])
    (values letter i)))

(define (unicode->ascii s)
  (list->string
   (for/list ([c (in-string (string-normalize-nfd s))]
              #:unless (eq? (char-general-category c) 'mn)
              #:when (hash-has-key? letter-indices c))
     c)))

(define (letter->index letter)
  (hash-ref letter-indices letter (hash-ref letter-indices #\_)))

(define (line->tensor line)
  (~> (for/list ([letter (in-string line)]) (letter->index letter))
      tensor
      (one-hot n-letters)
      (to 'float32)
      (unsqueeze 1)))

(define (name-files data-dir)
  (for/list ([file (in-directory data-dir)] #:when (path-has-extension? file #".txt"))
    file))

(define (name-classes data-dir)
  (for/list ([file (in-list (name-files data-dir))])
    (~> file file-name-from-path (path-replace-extension #"") path->string)))

(define-dataset names-dataset (rows)
  #:init (data-dir)
  (set! rows
        (for*/vector ([(file label) (in-indexed (name-files data-dir))]
                      [name (in-list (file->lines file))])
          (list (tensor (list label)) (line->tensor name))))
  #:length (length rows)
  #:ref (idx) (apply values (vector-ref rows idx)))

(define (random-split dataset #:test-percent [test-percent 15] #:seed [seed 2024])
  (define n (length dataset))
  (define test-size (quotient (* n test-percent) 100))
  (split-with-sizes (randperm n #:generator (make-generator seed))
                    (list (- n test-size) test-size)))

(define-layer (CharRNN input-size hidden-size output-size)
  (define-field* [rnn (RNN input-size hidden-size)]
                 [h2o (Linear hidden-size output-size)])
  (define-forward (line)
    (define-values (_rnn-out hidden) (rnn line))
    (~> (ref hidden 0) h2o (log-softmax 1))))

(define (label-from-output output classes)
  (define-values (_top-n top-i) (topk output 1))
  (define label-i (item top-i))
  (values (list-ref classes label-i) label-i))

(define (train-names! rnn dataset indices
                      #:epochs [epochs 10] #:batch-size [batch-size 64] #:lr [lr 0.2])
  (train! rnn)
  (define optimizer (sgd (parameters rnn) #:lr lr))
  (define n (length indices))
  (for/list ([_ (in-range epochs)])
    (define batches (split (ref indices (randperm n)) batch-size))
    (define epoch-loss
      (for/sum ([batch (in-list batches)])
        (define batch-loss
          (for/fold ([batch-loss 0]) ([i (in-flattened-tensor batch)])
            (define-values (label name) (dataset-ref dataset i))
            (~> (rnn name) (nll-loss label) (+ batch-loss))))
        (backward! batch-loss)
        (clip-grad-norm! (parameters rnn) 3)
        (step! optimizer)
        (zero-grads! optimizer)
        (/ (item batch-loss) (length batch))))
    (/ epoch-loss (length batches))))

(define (evaluate rnn dataset indices classes)
  (define confusion (zeros (length classes) (length classes)))
  (eval! rnn)
  (with-no-grad
    (for ([i (in-flattened-tensor indices)])
      (define-values (label name) (dataset-ref dataset i))
      (define-values (_guess guess-i) (label-from-output (rnn name) classes))
      (define label-i (item label))
      (ref! confusion label-i guess-i (+ (ref confusion label-i guess-i) 1))))
  confusion)

(define (row-normalized confusion)
  (/ confusion (clamp (sum confusion 1 #:keepdim? #t) #:min 1)))

(module+ main
  (require (only-in file/unzip make-filesystem-entry-reader unzip)
           (only-in torch/private/download download-cached published-file-check)
           (only-in torch/private/util cache-dir with-temporary-directory)
           (only-in "../test/private/env.rkt" env-number))

  (define url "https://download.pytorch.org/tutorial/data.zip")

  (define (names-archive)
    (download-cached 'names (cache-dir "RKTORCH_NAMES_DIR" "names") "data.zip" url
                     #:valid? (published-file-check
                               'names url 2882130
                               "fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5")))

  (define-values (names classes)
    (with-temporary-directory (dir)
      (unzip (names-archive) (make-filesystem-entry-reader #:dest dir))
      (define data-dir (build-path dir "data" "names"))
      (values (names-dataset data-dir) (name-classes data-dir))))
  (match-define (list train-set test-set) (random-split names))

  (manual-seed! 0)
  (define rnn (CharRNN n-letters 128 (length classes)))
  (for ([loss (in-list (train-names! rnn names train-set
                                     #:epochs (env-number "EPOCHS" 27) #:lr 0.15))]
        [epoch (in-naturals 1)])
    (printf "epoch ~a: average batch loss ~a\n" epoch loss))

  (define confusion (evaluate rnn names test-set classes))
  (printf "test accuracy ~a\n" (item (/ (sum (diag confusion)) (sum confusion))))
  (for ([class (in-list classes)]
        [recall (~> (row-normalized confusion) diag in-flattened-tensor)])
    (printf "~a: ~a\n" class recall)))

(module+ test
  (require (only-in racket/list first last)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "private/twin.rkt" twin-results))

  (test-case "names become ASCII, and letters become one-hot rows"
    (check-equal? (unicode->ascii "Ślusàrski") "Slusarski")
    (check-equal? (unicode->ascii "O'Néàl 3") "O'Neal ")
    (check-equal? (letter->index #\a) 0)
    (check-equal? (letter->index #\ń) (letter->index #\_))
    (define ahn (line->tensor "Ahn"))
    (check-equal? (shape ahn) '(3 1 58))
    (check-equal? (tensor->list (argmax ahn 2)) '(26 7 13))
    (check-equal? (tensor->list (sum ahn 2)) '(1.0 1.0 1.0)))

  (define-runtime-path data-dir "fixtures/names")
  (define names (names-dataset data-dir))
  (define classes (name-classes data-dir))
  (match-define (list train-set test-set) (random-split names))

  (test-case "the dataset and its split"
    (check-equal? classes '("Elmish" "Gorn" "Tavi"))
    (check-equal? (length names) 60)
    (check-equal? (map length (list train-set test-set)) '(51 9))
    (check-equal? (sort (tensor->list (cat (list train-set test-set))) <)
                  (for/list ([i (in-range 60)]) i))
    (define-values (label name) (dataset-ref names 20))
    (check-equal? (tensor->list label) '(1))
    (check-equal? (tensor->list (argmax name 2))
                  (map letter->index (string->list "Burgorzogk"))))

  (manual-seed! 0)
  (define rnn (CharRNN n-letters 128 (length classes)))
  (define losses (train-names! rnn names train-set #:epochs 5 #:batch-size 16 #:lr 0.15))
  (define confusion (evaluate rnn names test-set classes))

  (test-case "the RNN answers log-probabilities over the classes"
    (define output (rnn (line->tensor "Burtok")))
    (check-equal? (shape output) '(1 3))
    (check-within (item (sum (exp output))) 1.0 1e-5)
    (define-values (label label-i) (label-from-output (tensor '((-3.0 -0.1 -2.0))) classes))
    (check-equal? label "Gorn")
    (check-equal? label-i 1))

  (test-case "training learns the invented languages"
    (check < (last losses) (* 1/2 (first losses)))
    (check-equal? (item (sum confusion)) 9.0)
    (check > (item (sum (diag confusion))) 6.0)
    (for ([total (~> (row-normalized confusion) (sum 1) in-flattened-tensor)])
      (check-within total 1.0 1e-5)))

  (define twin (twin-results "names"))
  (test-case "the losses and the confusion matrix are the twin's"
    (check-within losses (hash-ref twin 'losses losses) 1e-3)
    (define confusion-rows (tensor->list confusion))
    (check-equal? confusion-rows (hash-ref twin 'confusion confusion-rows))))
