#lang racket/base

(module+ test
  (require (only-in racket/file delete-directory/files)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" * + sum)
           (only-in "../nn.rkt" Linear parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names)
           (only-in "private/spike-world.rkt" fit-scripted good spike)
           (only-in "private/trainer-kit.rkt"
                    call-with-logged-warnings failing-at warnings-matching)
           (only-in "private/within.rkt" bounded-test))

  (define-trainer Labelled (net losses)
    (define-init (script)
      (match-define (list given) script)
      (set! net (Linear 2 1))
      (set! losses given))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-hook (on-after-batch-transfer x y) (values x y #\c))
    (define-training-step (x _y _label)
      (~> (net x) sum (* 0.0) (+ (list-ref losses (run-batch-index run))))))

  (define (check-unwritten rx skips fit-once)
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (define-values (_tr r) (fit-once))
         r)))
    (match-define (list warning) (warnings-matching #rx"spike-guard: no record" warnings))
    (check-regexp-match #rx"the loss 50.0 of epoch 0, batch [13]: " warning)
    (check-regexp-match rx warning)
    (check-equal? (length (warnings-matching #rx"takes no step" warnings)) skips))

  (bounded-test "a batch that no checkpoint can hold leaves the skip, the count and a warning"
    (with-temporary-directory (dir #:template "labelled-~a")
      (define guard (spike-guard #:dirpath dir))
      (check-unwritten
       #rx"not a checkpoint-value/c" 1
       (lambda ()
         (fit-scripted (list (list good spike good)) (list guard) #:trainer Labelled)))
      (check-equal? (spike-guard-spikes guard) (list (list 0 1 spike)))
      (check-false (spike-guard-last-record guard))
      (check-equal? (directory-names dir) '())))

  (bounded-test "a directory that cannot be written leaves the last record as it was"
    (with-temporary-directory (root #:template "blocked-~a")
      (define dir (build-path root "records"))
      (define guard (spike-guard #:dirpath dir))
      (define blocking
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-batch-index r) 2)
                             (delete-directory/files dir)
                             (call-with-output-file dir void)))))
      (check-unwritten
       #rx"records" 2
       (lambda ()
         (fit-scripted (list (list good spike good spike good)) (list guard blocking))))
      (check-equal? (spike-guard-spikes guard) (list (list 0 1 spike) (list 0 3 spike)))
      (check-equal? (spike-guard-last-record guard)
                    (path->string (build-path dir "spike-epoch=0-batch=1.ckpt")))))

  (bounded-test "the limit's error calls the file it names the last record written"
    (with-temporary-directory (dir #:template "limit-~a")
      (define guard (spike-guard #:dirpath dir #:max-consecutive-skips 2))
      (check-exn #rx"loss: 50.0.*last record written: .*spike-epoch=0-batch=1.ckpt"
                 (lambda () (fit-scripted (list (list good spike spike)) (list guard))))))

  (define (fit-saving-with on-save dir)
    (fit-scripted (list (list good spike good))
                  (list (spike-guard #:dirpath dir) (lambda-callback #:on-save-checkpoint on-save))))

  (bounded-test "a record keeps an earlier callback's edit of the model"
    (with-temporary-directory (dir #:template "edited-~a")
      (define edit
        (lambda-callback #:on-save-checkpoint
                         (lambda (_r tree) (hash-set! tree "state_dict" (hash "edited" 1)))))
      (for ([averaging (in-list (list '() (list (ema-weight-averaging))))])
        (define guard (spike-guard #:dirpath dir))
        (define-values (_tr _r)
          (fit-scripted (list (list good spike good)) `(,edit ,@averaging ,guard)))
        (check-equal? (~> guard spike-guard-last-record read-checkpoint (hash-ref "state_dict"))
                      (hash "edited" 1)
                      (format "averaging: ~a" (pair? averaging))))))

  (bounded-test "a break while the record is written ends the fit"
    (with-temporary-directory (dir #:template "broken-~a")
      (check-exn exn:break?
                 (lambda ()
                   (fit-saving-with (lambda (_r _tree)
                                      (break-thread (current-thread))
                                      (sleep 0))
                                    dir)))))

  (bounded-test "a native fault while the record is written ends the fit"
    (with-temporary-directory (dir #:template "faulted-~a")
      (define fault "invalid memory reference.  Some debugging context lost")
      (check-exn (regexp (string-append "^" fault))
                 (lambda ()
                   (fit-saving-with
                    (lambda (_r _tree) (raise (exn:fail fault (current-continuation-marks))))
                    dir)))))

  (define (batches-kept callbacks fit-with)
    (define boxes '())
    (define watching
      (lambda-callback #:on-train-batch-start
                       (lambda (_r x _y) (set! boxes (cons (make-weak-box x) boxes)))))
    (fit-with (append callbacks (list watching)))
    (collect-garbage)
    (check-equal? (length boxes) 5)
    (for/sum ([box (in-list boxes)] #:when (weak-box-value box)) 1))

  (bounded-test "a guard keeps no batch of a window the fit left open"
    (define script (list (for/list ([_ (in-range 9)]) good)))
    (define (stopped callbacks)
      (define stopping
        (lambda-callback #:on-train-batch-end
                         (lambda (r . _)
                           (when (= (run-batch-index r) 4)
                             (request-stop! r)))))
      (define-values (_tr _r) (fit-scripted script (cons stopping callbacks) #:accumulate 3))
      (void))
    (define (failed callbacks)
      (check-exn #rx"planned"
                 (lambda ()
                   (fit-scripted script #:accumulate 3
                                 (append callbacks
                                         (list (failing-at 0 4 #:hook '#:on-before-backward)))))))
    (with-temporary-directory (dir #:template "open-~a")
      (for ([fit-with (in-list (list stopped failed))])
        (define guard (spike-guard #:dirpath dir))
        (check-equal? (batches-kept (list guard) fit-with) 0)
        (check-equal? (spike-guard-spikes guard) '())))))
