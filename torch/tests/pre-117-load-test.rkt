#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in torch ones tensor->list with-no-grad zero!)
           (only-in torch/nn load-state! parameters)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/comparable comparable layer-bytes)
           (only-in torch/tests/private/trainer-kit call-with-logged-warnings)
           (only-in torch/train
                    fit lambda-callback load-from-checkpoint model-checkpoint
                    model-checkpoint-best-k-models model-checkpoint-best-model-path
                    model-checkpoint-best-model-score model-checkpoint-last-model-path predict
                    run-epoch run-global-step save-checkpoint! trainer-hparams)
           (only-in "private/pre-117-models.rkt"
                    Observed Renamed Saved callback-states callbacks-path epoch-at-load fit-saved
                    host-independent-directory layer-path loss-saver numbered! observed-rows
                    saved-layers saved-rows saved-trainer saving-at-end stateful-callbacks
                    trainer-path))

  (test-case "L3: load-state! reads the layers' file strictly, each tensor under its name"
    (define loaded (saved-layers))
    (load-state! loaded layer-path #:strict? #t)
    (check-equal? (layer-bytes loaded) (~> (saved-layers) numbered! layer-bytes)))

  (define (fitted trainer callbacks #:ckpt-path [from #f])
    (define run (fit-saved trainer callbacks #:epochs 3 #:ckpt-path from))
    (list (layer-bytes trainer) (trainer-hparams trainer) (run-epoch run) (run-global-step run)))

  (define probe (ones 2 3))
  (define best-path (string-append host-independent-directory "/epoch=0-step=2.ckpt"))
  (define best-score 3.98876953125)

  (define (forgetful trainer)
    (with-no-grad (for-each zero! (parameters trainer)))
    trainer)

  (define trainers
    (list (list "the trainer that wrote it" Saved saved-trainer)
          (list "a trainer with its arguments renamed" Renamed
                (lambda () (Renamed 3 #:gain 2.0)))))

  (for ([row (in-list trainers)])
    (match-define (list label constructor make) row)
    (test-case (format "L3: load-from-checkpoint restores the file into ~a" label)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define one-epoch (saved-trainer))
        (define run (fit-saved one-epoch (list (loss-saver dir)) #:epochs 1))
        (set-box! epoch-at-load #f)
        (define loaded (load-from-checkpoint constructor trainer-path))
        (check-equal? (layer-bytes loaded) (layer-bytes one-epoch) "parameters and buffer")
        (check-equal? (trainer-hparams loaded) (trainer-hparams one-epoch))
        (check-equal? (trainer-hparams loaded) (hasheq 'scale 0.5) "hyper-parameters")
        (check-equal? (unbox epoch-at-load) (run-epoch run) "epoch")
        (check-equal? (tensor->list (loaded probe)) (tensor->list (one-epoch probe)) "forward")))

    (test-case (format "L3: fit resumes the file with ~a as if never stopped" label)
      (with-temporary-directory (dir #:template "pre-117-~a")
        (define straight (fitted (saved-trainer) (list (loss-saver (build-path dir "straight")))))
        (define saver (loss-saver (build-path dir "resumed")))
        (define best-path-at-start (box #f))
        (define noting-best-path
          (lambda-callback
           #:on-train-start
           (lambda (_r) (set-box! best-path-at-start (model-checkpoint-best-model-path saver)))))
        (define-values (resumed warnings)
          (call-with-logged-warnings
           (lambda ()
             (fitted (forgetful (make)) (list saver noting-best-path) #:ckpt-path trainer-path))))
        (check-equal? resumed straight)
        (check-equal? (unbox best-path-at-start) best-path "best model path")
        (check-match warnings (list (regexp #rx"dirpath has changed from \"/pre-117\""))))))

  (define (saving-at-start path)
    (lambda-callback #:on-predict-start (lambda (r) (save-checkpoint! r path))))

  (test-case "L3: a model-checkpoint on the file's directory takes its whole state back"
    (with-temporary-directory (dir #:template "pre-117-~a")
      (define saver (loss-saver host-independent-directory))
      (define saved-again (build-path dir "saved-again.ckpt"))
      (predict (saved-trainer) (saved-rows)
               #:callbacks (list saver (saving-at-start saved-again)) #:ckpt-path trainer-path)
      (check-equal? (model-checkpoint-best-model-path saver) best-path)
      (check-equal? (model-checkpoint-best-model-score saver) best-score)
      (check-equal? (model-checkpoint-best-k-models saver) (hash best-path best-score))
      (check-equal? (model-checkpoint-last-model-path saver) #f)
      (check-equal? (callback-states saved-again) (callback-states trainer-path))))

  (define (checked-states path [kept values])
    (~> path callback-states kept comparable))

  (test-case "L3: each other callback that saves state takes its whole state back"
    (with-temporary-directory (dir #:template "pre-117-~a")
      (define saved-again (build-path dir "saved-again.ckpt"))
      (define-values (_ warnings)
        (call-with-logged-warnings
         (lambda ()
           (predict (Observed) (observed-rows)
                    #:callbacks (cons (saving-at-start saved-again) (stateful-callbacks))
                    #:ckpt-path callbacks-path))))
      (check-equal? warnings '())
      (define (read-in-predict states) (hash-remove states "BackboneFinetuning"))
      (check-equal? (checked-states saved-again read-in-predict)
                    (checked-states callbacks-path read-in-predict))))

  (test-case "L3: backbone-finetuning, which reads its state only in fit, takes it back there"
    (with-temporary-directory (dir #:template "pre-117-~a")
      (define saved-again (build-path dir "saved-again.ckpt"))
      (define-values (resumed warnings)
        (call-with-logged-warnings
         (lambda ()
           (fit (Observed) (observed-rows) #:max-epochs 1 #:logger #f
                #:callbacks (stateful-callbacks) #:ckpt-path callbacks-path))))
      (save-checkpoint! resumed saved-again)
      (check-equal? warnings '())
      (check-equal? (checked-states saved-again) (checked-states callbacks-path))))

  (test-case "a model-checkpoint saves a relative #:dirpath as an absolute one"
    (with-temporary-directory (dir #:template "pre-117-~a")
      (parameterize ([current-directory dir])
        (fit-saved (saved-trainer) (list (loss-saver "best") (saving-at-end "trained.ckpt"))
                   #:epochs 1)
        (check-equal? (for/list ([state (in-hash-values (callback-states "trained.ckpt"))])
                        (hash-ref state "dirpath"))
                      (list (~> dir (build-path "best") simplify-path path->string)))))))
