#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" make-generator manual-seed! randn tensor)
           (only-in "../nn.rkt" child-ref)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/resume-harness.rkt"
                    check-resume every-epoch-saver training-world world world-callbacks world-train
                    world-trainer)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings call-with-quiet-stderr collecting-logger
                    collecting-steps failing-at warnings-matching)
           (only-in "private/within.rkt" within))

  (define labelled
    (tensor-dataset (randn 32 4 #:generator (make-generator 6))
                    (tensor (for/list ([i (in-range 32)]) (modulo i 4)))))

  (define (evaluator #:every-n-epochs [n 1] #:floors [floors '(random-init pixels)])
    (probe-evaluator labelled
                     #:forward (lambda (tr x) ((child-ref tr "net") x))
                     #:pool #f #:select-per-class 3 #:k 5 #:weight-decays '(1e-4 1e-2)
                     #:max-iter 10 #:every-n-epochs n #:floors floors))

  (define (probed-world _dir)
    (define w (training-world))
    (struct-copy world w [callbacks (append (world-callbacks w) (list (evaluator)))]))

  (test-case "R1: a fit resumed at each epoch's end equals the straight fit, probes included"
    (within 300 (lambda () (check-resume probed-world #:split '(1 2) #:total 3))))

  (test-case "R2: a fit resumed inside an epoch equals the straight fit, probes included"
    (within 300 (lambda () (check-resume probed-world #:split-step 11 #:total 3))))

  (define (probe-rows l)
    (for/list ([row (in-list (collecting-steps l))]
               #:when (hash-has-key? (cdr row) 'probe/val-acc))
      (cdr row)))

  (define (fit-world callbacks #:seed seed #:max-epochs epochs #:ckpt-path [path #f])
    (manual-seed! seed)
    (random-seed seed)
    (define w (training-world))
    (define l (collecting-logger))
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (call-with-quiet-stderr
          (lambda ()
            (fit (world-trainer w) (world-train w) #:max-epochs epochs #:logger l
                 #:callbacks callbacks #:ckpt-path path))))))
    (values l warnings))

  (define (floor-keys row)
    (for/hasheq ([(key v) (in-hash row)]
                 #:when (regexp-match? #rx"^probe/(random-init|pixels)/" (symbol->string key)))
      (values key v)))

  (define (implied-floor row floor score)
    (- (hash-ref row (string->symbol (format "probe/~a" score)))
       (hash-ref row (string->symbol (format "probe/~a-over-~a" score floor)))))

  (test-case "R3: the floors after a resume are the first leg's, and are logged once"
    (within 120
      (lambda ()
        (with-temporary-directory (dir #:template "probe-floors-~a")
          (define-values (first-leg _first)
            (fit-world (list (evaluator) (every-epoch-saver dir)) #:seed 0 #:max-epochs 1))
          (define-values (resumed _resumed)
            (fit-world (list (evaluator)) #:seed 12345 #:max-epochs 3
                       #:ckpt-path (build-path dir "split-epoch=0-step=8.ckpt")))
          (match-define (list first-row) (probe-rows first-leg))
          (define floors (floor-keys first-row))
          (check-equal? (hash-count floors) 8)
          (define rows (probe-rows resumed))
          (check-equal? (length rows) 2)
          (for ([row (in-list rows)])
            (check-equal? (hash-count (floor-keys row)) 0)
            (for* ([floor (in-list '(random-init pixels))] [score (in-list '(val-acc knn-val-acc))])
              (check-= (implied-floor row floor score)
                       (hash-ref floors (string->symbol (format "probe/~a/~a" floor score)))
                       1e-12
                       (format "~a ~a" floor score))))))))

  (test-case "R3: a resume asking for fewer floors than the checkpoint holds logs only its gaps"
    (within 120
      (lambda ()
        (with-temporary-directory (dir #:template "probe-fewer-~a")
          (fit-world (list (evaluator) (every-epoch-saver dir)) #:seed 0 #:max-epochs 1)
          (define-values (resumed _resumed)
            (fit-world (list (evaluator #:floors '(pixels))) #:seed 12345 #:max-epochs 2
                       #:ckpt-path (build-path dir "split-epoch=0-step=8.ckpt")))
          (match-define (list row) (probe-rows resumed))
          (define gaps
            (for/list ([key (in-hash-keys row)]
                       #:when (regexp-match? #rx"-over-" (symbol->string key)))
              key))
          (check-equal? (sort gaps symbol<?)
                        '(probe/knn-val-acc-over-pixels probe/val-acc-over-pixels))))))

  (test-case "R4: without saved floors a resume past step 0 omits random-init with one warning"
    (within 120
      (lambda ()
        (with-temporary-directory (dir #:template "probe-missing-~a")
          (fit-world (list (every-epoch-saver dir)) #:seed 0 #:max-epochs 1)
          (define-values (resumed warnings)
            (fit-world (list (evaluator)) #:seed 12345 #:max-epochs 3
                       #:ckpt-path (build-path dir "split-epoch=0-step=8.ckpt")))
          (check-equal? (length (warnings-matching #rx"probe-evaluator:.*no random-init" warnings)) 1)
          (define rows (probe-rows resumed))
          (check-equal? (length rows) 2)
          (for* ([row (in-list rows)] [key (in-hash-keys row)])
            (check-false (regexp-match? #rx"random-init" (symbol->string key))
                         (symbol->string key)))
          (check-equal? (hash-count (floor-keys (car rows))) 4)
          (for ([row (in-list rows)])
            (check-true (hash-has-key? row 'probe/val-acc-over-pixels)))))))

  (test-case "R5: an interrupted fit probes the same epochs after its resume as the straight one"
    (within 180
      (lambda ()
        (with-temporary-directory (dir #:template "probe-interrupted-~a")
          (define (epochs-of l)
            (map (lambda (row) (hash-ref row 'epoch)) (probe-rows l)))
          (define (sparse) (evaluator #:every-n-epochs 3))
          (define-values (straight _straight)
            (fit-world (list (sparse)) #:seed 0 #:max-epochs 5))
          (check-equal? (epochs-of straight) '(2 4))
          (for ([fail-at (in-list '(1 3))])
            (define interrupted (collecting-logger))
            (manual-seed! 0)
            (define w (training-world))
            (check-exn #rx"planned failure"
                       (lambda ()
                         (call-with-quiet-stderr
                          (lambda ()
                            (fit (world-trainer w) (world-train w) #:max-epochs 5
                                 #:logger interrupted
                                 #:callbacks (list (sparse)
                                                   (on-exception-checkpoint #:dirpath dir)
                                                   (failing-at fail-at 5)))))))
            (define-values (resumed _resumed)
              (fit-world (list (sparse)) #:seed 12345 #:max-epochs 5
                         #:ckpt-path (build-path dir "on_exception.ckpt")))
            (check-equal? (append (epochs-of interrupted) (epochs-of resumed)) '(2 4)
                          (format "failing in epoch ~a" fail-at))))))))
