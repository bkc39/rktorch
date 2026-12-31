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
  (~> (map letter->index (string->list line))
      tensor
      (one-hot n-letters)
      (to 'float32)
      (unsqueeze 1)))

(define (name-files data-dir)
  (filter (lambda (file) (path-has-extension? file #".txt"))
          (directory-list data-dir #:build? #t)))

(define (file-language file)
  (~> file file-name-from-path (path-replace-extension #"") path->string))

(define (name-classes data-dir)
  (map file-language (name-files data-dir)))

(define-dataset names-dataset (rows)
  #:init (data-dir)
  (set! rows
        (for*/vector ([(file label) (in-indexed (name-files data-dir))]
                      [name (in-list (file->lines file))])
          (list (tensor (list label)) (line->tensor name))))
  #:length (length rows)
  #:ref (idx)
  (match-define (list label name) (vector-ref rows idx))
  (values label name))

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

(define (batch-lengths n batch-size)
  (define batches (quotient n batch-size))
  (define-values (size longer) (quotient/remainder n batches))
  (for/list ([i (in-range batches)])
    (if (< i longer) (+ size 1) size)))

(define (train-names! rnn dataset indices
                      #:epochs [epochs 10] #:batch-size [batch-size 64] #:lr [lr 0.2]
                      #:report-every [report-every 50])
  (train! rnn)
  (define optimizer (sgd (parameters rnn) #:lr lr))
  (define n (length indices))
  (for/list ([epoch (in-inclusive-range 1 epochs)])
    (define batches (split (ref indices (randperm n)) (batch-lengths n batch-size)))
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
    (define average-loss (/ epoch-loss (length batches)))
    (when (zero? (remainder epoch report-every))
      (printf "epoch ~a: average batch loss ~a\n" epoch average-loss))
    average-loss))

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
  (require (only-in "../test/private/env.rkt" env-count)
           (only-in "private/names-data.rkt" call-with-names-data))
  (define epochs (env-count "EPOCHS" 27))

  (with-default-device (accelerator-if-available)
    (define-values (names classes)
      (call-with-names-data
       (lambda (data-dir) (values (names-dataset data-dir) (name-classes data-dir)))))
    (match-define (list train-set test-set) (random-split names))

    (manual-seed! 0)
    (define rnn (CharRNN n-letters 128 (length classes)))
    (void (train-names! rnn names train-set #:epochs epochs #:lr 0.15 #:report-every 1))

    (define confusion (evaluate rnn names test-set classes))
    (printf "test accuracy ~a\n" (item (/ (sum (diag confusion)) (sum confusion))))
    (for ([class (in-list classes)]
          [recall (~> (row-normalized confusion) diag in-flattened-tensor)])
      (printf "~a: ~a\n" class recall))))

(module+ test
  (require (only-in racket/list first last make-list second)
           (only-in racket/port with-output-to-string)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "private/twin.rkt" check-twin))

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

  (test-case "minibatches are numpy.array_split's"
    (check-equal? (batch-lengths 51 16) '(17 17 17))
    (check-equal? (batch-lengths 10 3) '(4 3 3))
    (check-equal? (batch-lengths 17063 64)
                  (append (make-list 39 65) (make-list (- 266 39) 64))))

  (manual-seed! 0)
  (define rnn (CharRNN n-letters 128 (length classes)))
  (define losses #f)
  (define printed
    (with-output-to-string
      (lambda ()
        (set! losses (train-names! rnn names train-set #:epochs 5 #:batch-size 16 #:lr 0.15
                                   #:report-every 2)))))
  (define confusion (evaluate rnn names test-set classes))

  (test-case "the RNN answers log-probabilities over the classes"
    (define output (rnn (line->tensor "Burtok")))
    (check-equal? (shape output) '(1 3))
    (check-within (item (sum (exp output))) 1.0 1e-5)
    (define-values (label label-i) (label-from-output (tensor '((-3.0 -0.1 -2.0))) classes))
    (check-equal? label "Gorn")
    (check-equal? label-i 1))

  (test-case "the confusion matrix has a row for each true class"
    (manual-seed! 0)
    (define untrained (evaluate (CharRNN n-letters 128 (length classes))
                                names test-set classes))
    (check-equal? (tensor->list untrained) '(0.0 4.0 0.0 0.0 3.0 0.0 0.0 2.0 0.0))
    (check-equal? (tensor->list (row-normalized untrained))
                  '(0.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0)))

  (test-case "training learns the invented languages"
    (check < (last losses) (* 1/2 (first losses)))
    (check-within losses '(1.07485 0.75920 0.36258 0.11422 0.06047) 5e-3)
    (check-equal? (map string->number (regexp-match* #rx"epoch ([0-9]+)" printed
                                                     #:match-select second))
                  '(2 4))
    (check-equal? (item (sum confusion)) 9.0)
    (check > (item (sum (diag confusion))) 6.0)
    (for ([total (~> (row-normalized confusion) (sum 1) in-flattened-tensor)])
      (check-within total 1.0 1e-5)))

  (check-twin "names" (hasheq 'losses losses 'confusion (tensor->list confusion))
              (lambda (_name actual expected) (check-within actual expected 1e-3))))
