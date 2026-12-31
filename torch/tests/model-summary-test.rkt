#lang racket/base

(module+ test
  (require (only-in racket/list last remove-duplicates)
           (only-in racket/match == match match-define)
           (only-in racket/port with-output-to-string)
           (only-in racket/string
                    string-contains? string-prefix? string-split string-suffix? string-trim)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" manual-seed! numel ones requires-grad! sum to)
           (only-in "../nn.rkt"
                    BatchNorm1d Embedding Linear Parameter Sequential child-ref
                    children-by-key define-field define-layer eval! mse-loss parameters
                    parameters-by-key sgd)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/monitor-world.rkt" fixture)
           (only-in "private/trainer-kit.rkt"
                    call-with-quiet-stderr collecting-logger collecting-steps toy-loader)
           (only-in "private/within.rkt" bounded-test))

  (define-layer (Scale weight)
    (define-field weight)
    (define-forward (x) x))

  (define-trainer Summed (layers own)
    (define-init (entries [mine '()])
      (set! layers (children-by-key entries))
      (set! own (parameters-by-key mine)))
    (define-optimizers (~> run run-trainer parameters (sgd #:lr 0.1)))
    (define-training-step (_x _y) (~> run run-trainer parameters last sum)))

  (define (scale) (Parameter (ones 3)))

  (define (nested)
    (list (cons "body" (Sequential (Linear 4 8) (Sequential (Linear 8 8) (BatchNorm1d 8))))
          (cons "head" (Linear 8 1))))

  (define (shared)
    (define layer (Linear 4 4))
    (list (cons "first" layer)
          (cons "body" (Sequential (Sequential layer) (Linear 4 4)))
          (cons "last" layer)))

  (define (shared-from-below)
    (define layer (Linear 4 4))
    (list (cons "body" (Sequential (Sequential layer))) (cons "last" layer)))

  (define (tied)
    (define embedding (Embedding 6 4))
    (match-define (list weight) (parameters embedding))
    (list (cons "embedding" embedding) (cons "head" (Sequential (Scale weight)))))

  (define (frozen)
    (define layers (nested))
    (match-define (list (cons _ body) _) layers)
    (for ([p (in-list (parameters (child-ref body "0")))])
      (requires-grad! p #f))
    layers)

  (define (partly-eval)
    (define layers (nested))
    (match-define (list (cons _ body) _) layers)
    (eval! (child-ref body "1"))
    layers)

  (define (sized . rows)
    (list (cons "tables" (apply Sequential (for/list ([n (in-list rows)]) (Embedding n 1))))))

  (define (own-also-in-a-layer)
    (define layer (Linear 4 4))
    (match-define (list weight _) (parameters layer))
    (Summed (list (cons "layer" layer)) (list (cons "scale" weight))))

  (define makers
    (hasheq 'nested (lambda () (Summed (nested)))
            'shared (lambda () (Summed (shared)))
            'shared-from-below (lambda () (Summed (shared-from-below)))
            'tied (lambda () (Summed (tied)))
            'frozen (lambda () (Summed (frozen)))
            'partly-eval (lambda () (Summed (partly-eval)))
            'counts (lambda ()
                      (Summed (sized 999 1000 1250 1350 99949 99950 99999
                                     100000 123456 999999 1250000)))
            'size-tie (lambda () (Summed (sized 125)))
            'own (lambda () (Summed (list (cons "layer" (Linear 4 4)))
                                    (list (cons "scale" (scale)))))
            'own-also-in-a-layer own-also-in-a-layer
            'own-only (lambda () (Summed '() (list (cons "scale" (scale)))))))

  (define (summarized tr depth)
    (define out (open-output-string))
    (call-with-quiet-stderr
     (lambda ()
       (fit tr (toy-loader 4) #:max-epochs 1 #:logger #f
            #:callbacks (list (model-summary #:max-depth depth #:out out)))))
    (get-output-string out))

  (define (lines text) (string-split text "\n"))

  (define (row? line) (string-contains? line " | "))

  (define (row tr depth name)
    (for/or ([line (in-list (lines (summarized tr depth)))] #:when (row? line))
      (match (map string-trim (string-split line "|" #:trim? #f))
        [(and cells (list* _ (== name) _)) cells]
        [_ #f])))

  (define (totals tr)
    (for/hash ([line (in-list (lines (summarized tr 1)))]
               #:unless (or (row? line) (string-prefix? line "-")))
      (match-define (list _ count label) (regexp-match #px"^(\\S+) +(.+)$" line))
      (values label count)))

  (define twin (hash-ref fixture 'summary))

  (test-case "M1: the fixture's cases are the ones built here"
    (check-equal? (sort (hash-keys twin) symbol<?) (sort (hash-keys makers) symbol<?)))

  (for* ([(name tables) (in-hash twin)] [table (in-list tables)])
    (match-define (list depth expected) table)
    (bounded-test (format "M1: ~a at depth ~a is Lightning's table" name depth)
      (define printed (summarized ((hash-ref makers name)) depth))
      (check-equal? (lines printed) expected)
      (check-true (string-suffix? printed "eval mode\n"))))

  (define nested-count (+ (* 4 8) 8 (* 8 8) 8 8 8 8 1))

  (bounded-test "M2: the totals count each parameter once, by whether it trains"
    (for ([(name trainable frozen)
           (in-parallel '(nested shared tied frozen own own-also-in-a-layer)
                        (list nested-count (* 2 (+ 16 4)) (* 6 4) (- nested-count (+ 32 8))
                              (+ 16 4 3) (+ 16 4))
                        (list 0 0 0 (+ 32 8) 0 0))])
      (define label (symbol->string name))
      (define tr ((hash-ref makers name)))
      (define distinct (for/sum ([p (in-list (remove-duplicates (parameters tr) eq?))]) (numel p)))
      (define counts (totals tr))
      (define (count-of total) (string->number (hash-ref counts total)))
      (check-equal? (count-of "Trainable params") trainable label)
      (check-equal? (count-of "Non-trainable params") frozen label)
      (check-equal? (count-of "Total params") (+ trainable frozen) label)
      (check-equal? (count-of "Total params") distinct label)))

  (bounded-test "M2: the size is of each parameter's own dtype"
    (define (size . layers)
      (define entries
        (for/list ([layer (in-list layers)] [i (in-naturals)])
          (cons (number->string i) layer)))
      (~> (Summed entries) totals (hash-ref "Total estimated model params size (MB)")))
    (define (linear dtype) (to (Linear 999 1) dtype))
    (check-equal? (size (linear 'float16)) "0.002")
    (check-equal? (size (linear 'bfloat16)) "0.002")
    (check-equal? (size (linear 'float32)) "0.004")
    (check-equal? (size (linear 'float64)) "0.008")
    (check-equal? (size (linear 'float16) (linear 'float64)) "0.010"))

  (bounded-test "M3: the trainer's own parameters are the other params row at every depth"
    (for ([depth (in-list '(1 2 3 -1))])
      (check-equal? (row (Summed (nested) (list (cons "scale" (scale)))) depth "other params")
                    '("" "other params" "n/a" "3" "n/a"))
      (check-equal? (row (Summed (tied) (list (cons "scale" (scale)))) depth "other params")
                    '("" "other params" "n/a" "3" "n/a"))
      (check-false (row (Summed (nested)) depth "other params"))))

  (define-trainer Scored (net)
    (define-init () (set! net (Sequential (Linear 2 4) (Linear 4 1))))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (log! 'loss loss)
      loss)
    (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y)))
    (define-test-step (x y) (log! 'test-loss (mse-loss (net x) y)))
    (define-predict-step (x _y) (net x)))

  (define (logged-rows callbacks)
    (define logger (collecting-logger))
    (manual-seed! 0)
    (fit (Scored) (toy-loader 6) #:max-epochs 2 #:val (toy-loader 4) #:log-every-n-steps 1
         #:logger logger #:callbacks callbacks)
    (collecting-steps logger))

  (bounded-test "M4: a fit prints one table, to #:out, and logs what it logs without it"
    (define out (open-output-string))
    (define rows #f)
    (check-equal? (with-output-to-string
                   (lambda () (set! rows (logged-rows (list (model-summary #:out out))))))
                  "")
    (check-equal? (length (regexp-match* #rx"Total params" (get-output-string out))) 1)
    (check-pred pair? rows)
    (check-equal? rows (logged-rows '())))

  (bounded-test "M4: the default port is current-output-port when the fit starts"
    (define cb (model-summary))
    (define printed (with-output-to-string (lambda () (logged-rows (list cb)))))
    (check-equal? (length (regexp-match* #rx"Total params" printed)) 1))

  (bounded-test "M4: depth 0 prints nothing"
    (check-equal? (summarized (Scored) 0) ""))

  (bounded-test "M4: validate, test and predict print nothing"
    (define out (open-output-string))
    (define callbacks (list (model-summary #:out out)))
    (validate (Scored) (toy-loader 4) #:logger #f #:callbacks callbacks)
    (test (Scored) (toy-loader 4) #:logger #f #:callbacks callbacks)
    (predict (Scored) (toy-loader 4) #:callbacks callbacks)
    (check-equal? (get-output-string out) ""))

  (test-case "M5: a bad argument blames the caller"
    (for ([make (in-list (list (lambda () (model-summary #:max-depth -2))
                               (lambda () (model-summary #:max-depth 1.0))
                               (lambda () (model-summary #:out "summary.txt"))
                               (lambda () (model-summary #:out (open-input-string "")))))])
      (check-exn (blames-caller? "model-summary-test") make))
    (check-true (model-summary? (model-summary #:max-depth -1)))
    (check-false (model-summary? 5))))
