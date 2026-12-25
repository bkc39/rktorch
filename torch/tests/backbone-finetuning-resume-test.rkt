#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../nn.rkt" BatchNorm1d LayerNorm adamw child-ref parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt" batches-per-epoch fitted saving seeded val)
           (only-in "private/finetuning-world.rkt"
                    Finetuned noting-groups only-optimizer outcome rates values-under)
           (only-in "private/trainer-kit.rkt" call-with-quiet-stderr failing-at))

  (define unfreezing-epoch 2)
  (define last-epoch 4)

  (struct setting (accumulate interval schedule norm train-bn? ema?))

  (define settings
    (list (setting 1 #f #f BatchNorm1d #t #f)
          (setting 1 2 'epoch BatchNorm1d #f #f)
          (setting 4 #f 'epoch LayerNorm #t #f)
          (setting 4 2 'step LayerNorm #t #t)
          (setting 1 #f 'step BatchNorm1d #t #t)))

  (define (described s)
    (match-define (setting a interval schedule norm train-bn? ema?) s)
    (format "accumulating ~a, validating every ~a, step-lr by ~a, ~a, train-bn? ~a, averaging ~a"
            a interval schedule (object-name norm) train-bn? ema?))

  (define (finetuned s #:callbacks [callbacks '()] #:seed [seed 0] #:ckpt-path [path #f])
    (match-define (setting a interval schedule norm train-bn? ema?) s)
    (fitted (seeded (lambda () (Finetuned #:norm norm #:schedule-interval schedule)) #:seed seed)
            (append (list (backbone-finetuning #:unfreeze-backbone-at-epoch unfreezing-epoch
                                               #:lambda-func (lambda (epoch) (/ epoch 2.0))
                                               #:train-bn? train-bn?))
                    (if ema? (list (ema-weight-averaging #:decay 0.5)) '())
                    callbacks)
            #:epochs (add1 last-epoch) #:accumulate a #:interval interval #:seed seed
            #:ckpt-path path))

  (define (check-resumes s path what straight)
    (define at-start #f)
    (define noting
      (lambda-callback #:on-train-start
                       (lambda (r) (set! at-start (values-under (run-trainer r) "backbone.3")))))
    (define r (finetuned s #:callbacks (list noting) #:seed 777 #:ckpt-path path))
    (define resumed (outcome r))
    (for ([(key value) (in-hash straight)])
      (check-equal? (hash-ref resumed key) value (format "~a: ~a" what key)))
    (for ([(name bytes) (in-hash (values-under (run-trainer r) "backbone.3"))])
      (check-not-equal? bytes (hash-ref at-start name) (format "~a: ~a moves" what name))))

  (define (window-end? batch a)
    (or (not batch) (= batch (sub1 batches-per-epoch)) (~> (add1 batch) (modulo a) zero?)))

  (define (norm-counts-twice? s hook)
    (and (eq? hook '#:on-before-optimizer-step)
         (setting-train-bn? s)
         (eq? (setting-norm s) BatchNorm1d)))

  (for ([s (in-list settings)])
    (define straight (outcome (finetuned s)))
    (define what (described s))
    (test-case (format "B3: a fit resumed from a save in a hook, ~a" what)
      (for* ([epoch (in-list (list 0 (sub1 unfreezing-epoch) unfreezing-epoch
                                   (add1 unfreezing-epoch)))]
             [hook+batch (in-list `((#:on-train-epoch-end #f) (#:on-train-batch-end 0)
                                    (#:on-train-batch-end 3) (#:on-train-batch-end 5)
                                    (#:on-validation-end #f)))]
             #:do [(match-define (list hook batch) hook+batch)]
             #:when (window-end? batch (setting-accumulate s)))
        (with-temporary-directory (dir #:template "finetuned-~a")
          (define path (build-path dir "saved.ckpt"))
          (void (finetuned s #:callbacks (list (saving hook path #:at epoch #:batch batch))))
          (check-resumes s path (format "epoch ~a, ~a ~a, ~a" epoch hook batch what) straight))))
    (test-case (format "B3: a fit resumed from an interrupt inside an epoch, ~a" what)
      (for* ([epoch (in-list (list (sub1 unfreezing-epoch) unfreezing-epoch
                                   (add1 unfreezing-epoch)))]
             [hook+batch (in-list '((#:on-train-batch-end 1) (#:on-before-optimizer-step 5)))]
             #:do [(match-define (list hook batch) hook+batch)]
             #:unless (norm-counts-twice? s hook))
        (with-temporary-directory (dir #:template "finetuned-~a")
          (define failing (failing-at epoch batch #:hook hook))
          (define keep (on-exception-checkpoint #:dirpath dir))
          (check-exn #rx"planned failure"
                     (lambda () (finetuned s #:callbacks (list failing keep))))
          (check-resumes s (build-path dir "on_exception.ckpt")
                         (format "epoch ~a, failing in ~a ~a, ~a" epoch hook batch what)
                         straight)))))

  (test-case "B3: a chain of resumes, before, in and after the unfreezing epoch"
    (define s (car settings))
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define (step path name epoch batch)
        (define next (build-path dir name))
        (void (finetuned s #:seed (if path 777 0) #:ckpt-path path
                         #:callbacks (list (saving '#:on-train-batch-end next #:at epoch
                                                   #:batch batch))))
        next)
      (define path
        (for/fold ([path #f]) ([name (in-list '("a" "b" "c"))] [epoch (in-list '(1 2 3))]
                                                               [batch (in-list '(4 0 2))])
          (step path name epoch batch)))
      (check-resumes s path "chain" (outcome (finetuned s)))))

  (define (head-alone r)
    (~> r run-trainer (child-ref "head") parameters (adamw #:lr 0.05)))

  (test-case "a file saved without the callback, past the epoch: the backbone joins at the next one"
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define path (build-path dir "saved.ckpt"))
      (define (made) (seeded (lambda () (Finetuned #:optimizer-of head-alone))))
      (void (fitted (made) (list (saving '#:on-train-epoch-end path #:at 1))))
      (define rows '())
      (define (note! row r) (set! rows (cons (list (car row) (cadr row)) rows)))
      (define r
        (fitted (made) (list (backbone-finetuning #:unfreeze-backbone-at-epoch 1)
                             (noting-groups note!))
                #:epochs 4 #:ckpt-path path))
      (check-within (reverse rows) '((2 (0.05 0.005)) (3 (0.05 0.01))) 1e-12)
      (check-within (rates (only-optimizer r)) '(0.05 0.01) 1e-12)))

  (test-case "a finished fit resumed for more epochs equals the longer one"
    (define (fit-for epochs path)
      (fitted (seeded Finetuned) (list (backbone-finetuning #:unfreeze-backbone-at-epoch 1))
              #:epochs epochs #:ckpt-path path))
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define path (build-path dir "finished.ckpt"))
      (save-checkpoint! (fit-for 2 #f) path)
      (check-equal? (outcome (fit-for 4 path)) (outcome (fit-for 4 #f)))))

  (define evaluations
    (hash 'validate (lambda (tr cbs path)
                      (validate tr (val) #:logger #f #:callbacks cbs #:ckpt-path path))
          'test (lambda (tr cbs path) (test tr (val) #:logger #f #:callbacks cbs #:ckpt-path path))
          'predict (lambda (tr cbs path) (predict tr (val) #:callbacks cbs #:ckpt-path path))))

  (define (one-epoch-frozen #:train-bn? [train-bn? #t])
    (backbone-finetuning #:unfreeze-backbone-at-epoch 1 #:train-bn? train-bn?))

  (test-case "B7: evaluating a file with a finished fit's callback leaves what the fit saves alone"
    (for ([(name evaluate!) (in-hash evaluations)])
      (with-temporary-directory (dir #:template "finetuned-~a")
        (define early (build-path dir "early.ckpt"))
        (define late (build-path dir "late.ckpt"))
        (define (resumed-after #:with-callback? with-callback?)
          (define cb (one-epoch-frozen))
          (define r
            (fitted (seeded Finetuned) (list cb (saving '#:on-train-epoch-end early #:at 0))))
          (call-with-quiet-stderr
           (lambda () (evaluate! (run-trainer r) (if with-callback? (list cb) '()) early)))
          (save-checkpoint! r late)
          (outcome (fitted (seeded Finetuned) (list (one-epoch-frozen)) #:epochs 4 #:seed 777
                           #:ckpt-path late)))
        (check-equal? (resumed-after #:with-callback? #t) (resumed-after #:with-callback? #f)
                      (format "~a" name)))))

  (test-case "B7: evaluating another trainer inside a fit, with its callback, leaves the fit alone"
    (with-temporary-directory (dir #:template "finetuned-~a")
      (define joined (build-path dir "joined.ckpt"))
      (void (fitted (seeded Finetuned)
                    (list (one-epoch-frozen) (saving '#:on-train-epoch-end joined #:at 1))))
      (for* ([(name evaluate!) (in-hash evaluations)]
             [path (in-list (list #f joined))]
             [train-bn? (in-list '(#t #f))])
        (define (outcome-evaluating #:with-callback? with-callback?)
          (define cb (one-epoch-frozen #:train-bn? train-bn?))
          (define other (Finetuned))
          (define (evaluate-other! r)
            (when (zero? (run-epoch r))
              (void (evaluate! other (if with-callback? (list cb) '()) path))))
          (outcome (fitted (seeded Finetuned)
                           (list cb (lambda-callback #:on-train-epoch-end evaluate-other!)))))
        (check-equal? (outcome-evaluating #:with-callback? #t)
                      (outcome-evaluating #:with-callback? #f)
                      (format "~a, ~a, train-bn? ~a" name (if path "a file" "no file") train-bn?))))))
