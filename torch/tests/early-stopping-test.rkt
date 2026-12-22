#lang racket/base

(module+ test
  (require (only-in racket/list make-list)
           (only-in racket/match match match-define)
           (only-in racket/string string-replace)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" full)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in (submod "../train/logging.rkt" private) host-reads)
           (only-in "private/blame.rkt" blamed blames-caller? contract-violation?)
           (only-in "private/resume-harness.rkt"
                    check-resume fixture-world world world-callbacks)
           (only-in "private/stopping-world.rkt" finish-of fixture run-stopping Scripted)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr collecting-logger toy-loader
                    warnings-matching)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "early-stopping-test"))

  (define (refused-by? who)
    (contract-violation? (blamed "early-stopping-test") (regexp (string-append "^" who ":"))))

  (test-case "T4a-L1: a bad argument blames the caller and names the constructor"
    (for ([make (in-list (list (lambda () (early-stopping "val-loss"))
                               (lambda () (early-stopping 'v #:patience -1))
                               (lambda () (early-stopping 'v #:min-delta +nan.0))
                               (lambda () (early-stopping 'v #:min-delta -0.1))
                               (lambda () (early-stopping 'v #:mode 'least))
                               (lambda () (early-stopping 'v #:stopping-threshold +inf.0))
                               (lambda () (early-stopping 'v #:divergence-threshold +nan.0))
                               (lambda () (early-stopping 'v #:check-on-train-epoch-end 'end))))])
      (check-exn blames-this-test? make)
      (check-exn (refused-by? "early-stopping") make)))

  (test-case "T4a-L1: each reader given 5 blames the caller"
    (for ([(name read) (in-hash (hash "early-stopping-best-score" early-stopping-best-score
                                      "early-stopping-wait-count" early-stopping-wait-count
                                      "early-stopping-stopped-epoch" early-stopping-stopped-epoch
                                      "early-stopping-reason" early-stopping-reason
                                      "early-stopping-message" early-stopping-message))])
      (check-exn blames-this-test? (lambda () (read 5)) name)
      (check-exn (refused-by? name) (lambda () (read 5)) name)))

  (define (points-the-right-way message)
    (~> message
        (string-replace " < " " _ ")
        (string-replace " > " " < ")
        (string-replace " _ " " > ")))

  (define (finish row)
    (define state (hash-ref row 'state))
    (hasheq 'epoch (hash-ref row 'epoch)
            'step (hash-ref row 'step)
            'state-key (hash-ref row 'state-key)
            'state (if (= 2 (hash-ref state "stopping_reason"))
                       (hash-update state "stopping_reason_message" points-the-right-way)
                       state)))

  (define reasons
    (hasheqv 0 #f 1 'stopping-threshold 2 'divergence-threshold 3 'patience-exhausted
             4 'non-finite))

  (define (check-readers stop state what)
    (define reason (hash-ref reasons (hash-ref state "stopping_reason")))
    (define best (hash-ref state "best_score"))
    (define mode (if (regexp-match? #rx"max" what) 'max 'min))
    (check-equal? (early-stopping-reason stop) reason what)
    (check-equal? (early-stopping-wait-count stop) (hash-ref state "wait_count") what)
    (check-equal? (early-stopping-stopped-epoch stop)
                  (and reason (hash-ref state "stopped_epoch")) what)
    (check-equal? (early-stopping-message stop) (hash-ref state "stopping_reason_message") what)
    (check-equal? (early-stopping-best-score stop)
                  (and (not (= best (if (eq? mode 'max) -inf.0 +inf.0))) best) what))

  (define (check-row row what)
    (define-values (stop r) (run-stopping row))
    (define expected (finish row))
    (check-equal? (finish-of stop r) expected what)
    (check-readers stop (hash-ref expected 'state)
                   (format "~a ~a" what (hash-ref (hash-ref row 'options) 'mode 'min))))

  (bounded-test "T4a-L3, L4, L6: epoch, step, state and key are Lightning's on every fixture case"
    (for ([(name row) (in-hash (hash-ref fixture 'early-stopping))]
          #:unless (hash-ref row 'raises #f))
      (check-row row (symbol->string name))))

  (bounded-test "T4a-L3: scores a rounding from the boundary are judged in their own precision"
    (define rows (hash-ref fixture 'early-stopping-arithmetic))
    (check-equal? (length rows) 24)
    (for ([row (in-list rows)])
      (check-row row (format "~s ~s ~s" (hash-ref row 'scores) (hash-ref row 'dtype)
                             (hash-ref row 'options)))))

  (bounded-test "T4a-L5: a key never logged raises, naming the key and the logged ones"
    (check-true (hash-ref (hash-ref (hash-ref fixture 'early-stopping) 'missing) 'raises))
    (define (go . kws)
      (call-with-quiet-stderr
       (lambda ()
         (fit (Scripted '(0.5 0.5)) (toy-loader 4) #:val (toy-loader 2) #:max-epochs 2 #:logger #f
              #:callbacks kws))))
    (check-exn #rx"^early-stopping: .*did the trainer log!.*'absent.*'\\(score\\)"
               (lambda () (go (early-stopping 'absent))))
    (define lenient (early-stopping 'absent #:strict? #f))
    (check-equal? (run-epoch (go lenient)) 2)
    (check-equal? (early-stopping-wait-count lenient) 0)
    (check-false (early-stopping-best-score lenient)))

  (define-trainer Steady (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (log! 'score 1.0 #:on-step? #f #:on-epoch? #t)
      (mse-loss (net x) y))
    (define-validation-step (_x _y) (void)))

  (define (checks-made stop)
    (if (early-stopping-best-score stop) (add1 (early-stopping-wait-count stop)) 0))

  (define-callback look-after (counts log)
    #:kind checkpoint
    (define-init (c l) (set! counts c) (set! log l))
    (define-hook (on-train-epoch-end) (set-box! log (cons (cons 'epoch (counts)) (unbox log))))
    (define-hook (on-validation-end) (set-box! log (cons (cons 'validation (counts)) (unbox log)))))

  (define (hooks-that-moved log select)
    (for/fold ([before 0] [moved '()] #:result (reverse moved))
              ([entry (in-list (reverse log))])
      (define now (select entry))
      (values now (if (= now before) moved (cons (list (car entry) (- now before)) moved)))))

  (define epochs 4)

  (define (expected-checks choice every interval val?)
    (define at-epoch-end?
      (match choice
        ['auto (and (= every 1) (or (not val?) (not (member interval '(0.5 2)))))]
        [b b]))
    (define loops (if (member interval '(0.5 2)) 2 1))
    (define validations (* loops (quotient epochs every)))
    (cond
      [at-epoch-end? (make-list epochs '(epoch 1))]
      [val? (make-list validations '(validation 1))]
      [else '()]))

  (bounded-test "T4a-L7: it checks once per epoch or validation loop, where model-checkpoint saves"
    (with-temporary-directory (root #:template "stopping-grid-~a")
      (for* ([choice (in-list '(auto #t #f))]
             [every (in-list '(1 2))]
             [interval (in-list '(#f 1.0 0.5 2))]
             [val? (in-list '(#t #f))])
        (define what (format "~s" (list choice every interval val?)))
        (define stop (early-stopping 'score #:patience 100 #:check-on-train-epoch-end choice))
        (define saver (model-checkpoint #:dirpath (build-path root what) #:monitor 'score
                                        #:save-top-k -1 #:save-on-train-epoch-end choice))
        (define log (box '()))
        (define (counts)
          (list (checks-made stop) (hash-count (model-checkpoint-best-k-models saver))))
        (void (fit (Steady) (toy-loader 8) #:val (and val? (toy-loader 2)) #:max-epochs epochs
                   #:check-val-every-n-epoch every #:val-check-interval interval #:logger #f
                   #:callbacks (list stop saver (look-after counts log))))
        (define checked (hooks-that-moved (unbox log) cadr))
        (check-equal? checked (expected-checks choice every interval val?) what)
        (check-equal? checked (hooks-that-moved (unbox log) caddr) what))))

  (define ((world-with-stop made) dir)
    (define stop (early-stopping 'val-loss #:patience 3 #:min-delta 10.0))
    (set-box! made (cons stop (unbox made)))
    (define w (fixture-world dir))
    (struct-copy world w [callbacks (append (world-callbacks w) (list stop))]))

  (bounded-test "T4a-L8: the count and the best score carry over a resume at an epoch end"
    (define made (box '()))
    (check-resume (world-with-stop made) #:split '(2) #:total 6)
    (match-define (list resumed first straight) (unbox made))
    (check-equal? (map early-stopping-stopped-epoch (list straight first resumed)) '(3 #f 3))
    (check-equal? (early-stopping-reason resumed) 'patience-exhausted))

  (bounded-test "T4a-L8: a validation pending at a save inside an epoch is checked once"
    (define made (box '()))
    (check-resume (world-with-stop made) #:split-step 12 #:total 6
                  #:fit-args '((#:val-check-interval . 4)))
    (match-define (list resumed _ straight) (unbox made))
    (check-equal? (map early-stopping-stopped-epoch (list straight resumed)) '(1 1)))

  (define (resume-rows name)
    (match-define (hash-table ('first first) ('second second))
      (hash-ref (hash-ref fixture 'early-stopping-resumed) name))
    (with-temporary-directory (dir #:template "stopping-resume-~a")
      (define saver (model-checkpoint #:dirpath dir))
      (define-values (stop r) (run-stopping first #:callbacks (list saver)))
      (check-equal? (finish-of stop r) (finish first) (format "~a: the first fit" name))
      (define-values (resumed warnings)
        (call-with-logged-warnings
         (lambda ()
           (call-with-quiet-stderr
            (lambda ()
              (define-values (stop r)
                (run-stopping second #:ckpt-path (model-checkpoint-best-model-path saver)))
              (finish-of stop r))))))
      (check-equal? resumed (finish second) (format "~a: the resumed fit" name))
      (list (hash-ref first 'epoch) (hash-ref second 'epoch)
            (~> #rx"early-stopping: the checkpoint's patience, 2, replaces"
                (warnings-matching warnings)
                length))))

  (bounded-test "T4a-L9: a fit resumed from the file saved at the stop goes on to the next check"
    (match-define (list stopped-at resumed-to warned) (resume-rows 'flat))
    (check-equal? resumed-to (add1 stopped-at))
    (check-equal? warned 0)
    (match-define (list _ further _) (resume-rows 'improving))
    (check-true (> further resumed-to)))

  (bounded-test "T4a-L10: a saved patience replaces the constructor's, with one warning"
    (match-define (list _ _ warned) (resume-rows 'patience))
    (check-equal? warned 1))

  (define-trainer Tensors (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (log! 'loss loss #:on-step? #t #:on-epoch? #t)
      loss)
    (define-validation-step (_x _y) (log! 'score (full 1.0))))

  (define (reads-between-batches callbacks)
    (define readings '())
    (define spy
      (lambda-callback #:on-train-batch-start
                       (lambda (r . _)
                         (set! readings (cons (list (run-epoch r) (host-reads)) readings)))))
    (void (fit (Tensors) (toy-loader 8) #:val (toy-loader 2) #:max-epochs 3 #:log-every-n-steps 1
               #:logger (collecting-logger) #:callbacks (append callbacks (list spy))))
    (for/list ([later (in-list readings)]
               [earlier (in-list (cdr readings))]
               #:when (equal? (car later) (car earlier)))
      (- (cadr later) (cadr earlier))))

  (bounded-test "T4a-L11: it adds no host read to a training step"
    (define without (reads-between-batches '()))
    (check-equal? without '(1 1 1 1 1 1 1 1 1))
    (check-equal? (reads-between-batches (list (early-stopping 'loss #:patience 100))) without)
    (check-equal? (reads-between-batches (list (early-stopping 'score #:patience 100))) without)))
