#lang racket/base

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/list make-list)
           (only-in racket/match match match-define)
           (only-in racket/path file-name-from-path)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" *)
           (only-in "../nn.rkt" Dropout Linear Sequential adamw mse-loss parameters state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names)
           (only-in "private/comparable.rkt" comparable layer-bytes)
           (only-in "private/resume-harness.rkt" check-resume world)
           (only-in "private/spike-world.rkt"
                    fit-scripted good Scripted scripted-loader spike spike-entry step-parameters)
           (only-in "private/trainer-kit.rkt"
                    callback-state failing-at toy-loader)
           (only-in "private/within.rkt" bounded-test))

  (define ((scripted-world script guards) _dir)
    (define guard (spike-guard #:max-consecutive-skips 4))
    (set-box! guards (cons guard (unbox guards)))
    (match-define (cons first-epoch _) script)
    (world (Scripted script) (~> first-epoch length scripted-loader) #f (list guard) '() (box '())))

  (define (check-spikes-resumed script #:split [split '()] #:split-step [split-step #f])
    (define guards (box '()))
    (check-resume (scripted-world script guards)
                  #:split split #:split-step split-step #:total (length script))
    (match-define (list resumed first straight) (unbox guards))
    (check-equal? (spike-guard-spikes resumed) (spike-guard-spikes straight))
    (check-true (< 0 (length (spike-guard-spikes first)) (length (spike-guard-spikes straight)))))

  (define two-epochs
    (list (list good 1.5 spike good 2.0 spike)
          (list spike 2.0 good spike good 1.25)))

  (bounded-test "T4a-L29: the counts carry over a resume at an epoch end"
    (check-spikes-resumed two-epochs #:split '(1)))

  (bounded-test "T4a-L29: the counts carry over a resume after any batch"
    (for ([step (in-list '(3 6 7 9))])
      (check-spikes-resumed two-epochs #:split-step step)))

  (define (saving-in hook path at)
    (match hook
      ['on-train-batch-end
       (lambda-callback #:on-train-batch-end
                        (lambda (r . _)
                          (when (= (run-batch-index r) at)
                            (save-checkpoint! r path))))]
      ['on-validation-end
       (lambda-callback #:on-validation-end (lambda (r) (save-checkpoint! r path)))]
      ['on-train-epoch-end
       (lambda-callback #:on-train-epoch-end
                        (lambda (r)
                          (when (= (run-epoch r) at)
                            (save-checkpoint! r path))))]))

  (define (record-files dir)
    (for/hash ([name (in-list (directory-names dir))])
      (values name (~> (build-path dir name) spike-entry comparable))))

  (bounded-test "T4a-L29: a resume at an epoch end writes the records the straight fit writes there"
    (with-temporary-directory (root #:template "records-~a")
      (define path (build-path root "epoch-end.ckpt"))
      (define (records name seed callbacks ckpt-path)
        (define dir (build-path root name))
        (define-values (_tr _r)
          (fit-scripted two-epochs (cons (spike-guard #:dirpath dir) callbacks) #:seed seed
                        #:ckpt-path ckpt-path))
        (record-files dir))
      (define straight (records "straight" 0 (list (saving-in 'on-train-epoch-end path 0)) #f))
      (define resumed (records "resumed" 777 '() path))
      (check-equal? (sort (hash-keys straight) string<?)
                    '("spike-epoch=0-batch=2.ckpt" "spike-epoch=0-batch=5.ckpt"
                      "spike-epoch=1-batch=3.ckpt"))
      (define later "spike-epoch=1-batch=3.ckpt")
      (check-equal? resumed (hash later (hash-ref straight later)))))

  (bounded-test "a resume with a smaller window judges its first loss by that window"
    (with-temporary-directory (root #:template "window-~a")
      (define path (build-path root "epoch-end.ckpt"))
      (define falling (for/list ([loss (in-range 10 0 -1)]) (exact->inexact loss)))
      (define script (list falling (cons 4.0 (make-list 9 1.0))))
      (define (spikes window callbacks ckpt-path)
        (define guard (spike-guard #:window window))
        (define-values (_tr _r)
          (fit-scripted script (cons guard callbacks) #:ckpt-path ckpt-path))
        (spike-guard-spikes guard))
      (check-equal? (spikes 10 (list (saving-in 'on-train-epoch-end path 0)) #f) '())
      (check-equal? (spikes 1 '() path) '((1 0 4.0)))
      (check-equal? (spikes 1 '() #f) '((1 0 4.0)))))

  (bounded-test "T4a-L29: a resume inside a window judges the batches after the save"
    (for* ([hook (in-list '(on-train-batch-end on-validation-end))]
           [at (in-list '(4 5))])
      (with-temporary-directory (dir #:template "inside-~a")
        (define path (build-path dir "inside.ckpt"))
        (define script (list (for/list ([i (in-range 6)]) (if (= i at) spike good))))
        (define what (format "~a, a spike at ~a" hook at))
        (define interval (and (eq? hook 'on-validation-end) 5))
        (define (fitted callbacks ckpt-path)
          (fit-scripted script #:accumulate 3 #:val (toy-loader 2) #:val-check-interval interval
                        callbacks #:ckpt-path ckpt-path))
        (define-values (_tr _r) (fitted (list (spike-guard) (saving-in hook path 4)) #f))
        (define guard (spike-guard #:dirpath dir))
        (define-values (tr _resumed) (fitted (list guard) path))
        (define saved (~> path read-checkpoint (hash-ref "state_dict") comparable))
        (define finished (~> tr state-dict make-immutable-hash comparable))
        (cond
          [(= at 5)
           (check-equal? (spike-guard-spikes guard) (list (list 0 5 spike)) what)
           (check-equal? finished saved what)
           (check-equal? (~> guard spike-guard-last-record spike-entry (hash-ref "batch_indices"))
                         '(5)
                         what)]
          [else
           (check-equal? (spike-guard-spikes guard) '() what)
           (check-not-equal? finished saved what)]))))

  (define (fit-until-raise rx script a callbacks #:ckpt-path [ckpt-path #f])
    (check-exn rx (lambda ()
                    (fit-scripted script callbacks #:accumulate a #:ckpt-path ckpt-path))))

  (define (raising-places a window)
    (define end (sub1 (* a (add1 window))))
    (define ((before hook batch) guard) (list (failing-at 0 batch #:hook hook) guard))
    (hash "in a later callback's on-before-optimizer-step"
          (lambda (guard)
            (list guard (failing-at 0 end #:hook '#:on-before-optimizer-step)))
          "in an earlier callback's on-train-batch-start of the next window"
          (before '#:on-train-batch-start (add1 end))
          "in an earlier callback's on-train-batch-end at the window's end"
          (before '#:on-train-batch-end end)))

  (bounded-test "T4a-L31: a window restarted after an exception is judged once"
    (for* ([a (in-list '(1 2))]
           [failing-loss (in-list (list spike 2.0))]
           [(place callbacks-of) (in-hash (raising-places a 2))])
      (with-temporary-directory (dir #:template "judged-~a")
        (define what (format "accumulating ~a, the loss ~a, ~a" a failing-loss place))
        (define script
          (list (append (make-list a good) (make-list (sub1 a) 1.5) (list spike)
                        (make-list (sub1 a) 1.25) (list failing-loss)
                        (make-list a 1.5))))
        (define straight (spike-guard))
        (define-values (straight-net straight-run) (fit-scripted script (list straight)
                                                                 #:accumulate a))
        (fit-until-raise #rx"planned" script a
                         (append (callbacks-of (spike-guard))
                                 (list (on-exception-checkpoint #:dirpath dir))))
        (define resumed (spike-guard))
        (define-values (resumed-net resumed-run)
          (fit-scripted script (list resumed) #:accumulate a
                        #:ckpt-path (build-path dir "on_exception.ckpt")))
        (check-equal? (spike-guard-spikes resumed) (spike-guard-spikes straight) what)
        (check-equal? (callback-state resumed resumed-run) (callback-state straight straight-run)
                      what)
        (check-equal? (layer-bytes resumed-net) (layer-bytes straight-net) what))))

  (bounded-test "T4a-L32: the file saved at the limit's raise holds neither the spike nor the skip"
    (with-temporary-directory (dir #:template "limit-~a")
      (define script (list (list good good spike good)))
      (define path (build-path dir "on_exception.ckpt"))
      (define (guards) (list (spike-guard #:max-consecutive-skips 1)))
      (define saver (on-exception-checkpoint #:dirpath dir))
      (fit-until-raise #rx"^spike-guard: " script 1 (append (guards) (list saver)))
      (define saved (~> path read-checkpoint (hash-ref "callbacks") (hash-ref "SpikeGuard")))
      (check-equal? (hash-ref saved "spikes") '())
      (check-equal? (hash-ref saved "consecutive_skips") 0)
      (check-equal? (hash-ref saved "seen") 2)
      (fit-until-raise #rx"^spike-guard: .*batch index: 2" script 1 (guards) #:ckpt-path path)))

  (define-trainer Dropping (net spike-at)
    (define-init (at)
      (set! net (Sequential (Linear 2 16) (Dropout #:p 0.5) (Linear 16 1)))
      (set! spike-at at))
    (define-optimizers (adamw (parameters net) #:lr 0.01))
    (define-training-step (x y)
      (define loss (mse-loss (net x) y))
      (if (equal? (list (run-epoch run) (run-batch-index run)) spike-at)
          (* 1e6 loss)
          loss)))

  (bounded-test "T4a-L33: a failure after the window drew resumes exactly under a recording guard"
    (for* ([a (in-list '(1 2))]
           [spike-at (in-list '((0 1) (0 5) (1 1)))])
      (with-temporary-directory (root #:template "recording-~a")
        (define what (format "accumulating ~a, a spike at ~a" a spike-at))
        (define script (make-list 2 (make-list 8 good)))
        (define (leg name seed callbacks ckpt-path)
          (define dir (build-path root name))
          (define guard (spike-guard #:rtol 1e3 #:dirpath dir))
          (define-values (tr r)
            (fit-scripted script (cons guard callbacks) #:accumulate a #:seed seed
                          #:trainer (lambda (_script) (Dropping spike-at))
                          #:ckpt-path ckpt-path))
          (define state (callback-state guard r))
          (list (layer-bytes tr)
                (hash-update state "last_record" (lambda (p) (and p (file-name-from-path p))))
                (record-files dir)))
        (define straight (leg "straight" 0 '() #f))
        (check-exn #rx"planned"
                   (lambda ()
                     (leg "resumed" 0
                          (list (failing-at 0 5 #:hook '#:on-before-backward)
                                (on-exception-checkpoint #:dirpath root))
                          #f)))
        (define resumed (leg "resumed" 777 '() (build-path root "on_exception.ckpt")))
        (check-equal? resumed straight what)
        (match-define (list _ _ records) straight)
        (check-equal? (hash-count records) 1 what))))

  (bounded-test "T4a-L34: a second record of one batch gets another name, and both replay"
    (with-temporary-directory (dir #:template "names-~a")
      (define script (list (list good good spike)))
      (define paths
        (for/list ([_ (in-range 2)])
          (define guard (spike-guard #:dirpath dir))
          (define-values (_tr _r) (fit-scripted script (list guard)))
          (spike-guard-last-record guard)))
      (match-define (list first _) paths)
      (define kept (file->bytes first))
      (check-equal? (directory-names dir)
                    '("spike-epoch=0-batch=2-v1.ckpt" "spike-epoch=0-batch=2.ckpt"))
      (for ([path (in-list paths)])
        (check-equal? (replay-spike (load-from-checkpoint Scripted path) path) (list spike)))
      (check-equal? (file->bytes first) kept))))
