#lang racket/base

(module+ test
  (require (only-in racket/list append-map)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" ones tensor->list with-no-grad zero!)
           (only-in "../nn.rkt" load-state! parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train.rkt"
                    lambda-callback load-from-checkpoint model-checkpoint
                    model-checkpoint-best-k-models model-checkpoint-best-model-path
                    model-checkpoint-best-model-score model-checkpoint-last-model-path predict
                    read-checkpoint run-epoch run-global-step save-checkpoint!
                    trainer-hparams)
           (only-in "private/comparable.rkt" comparable layer-bytes)
           (only-in "private/layer-keys.rkt" recorded-cases)
           (only-in "private/pre-117-models.rkt"
                    Observed Renamed Saved callbacks-path epoch-at-load fit-saved
                    host-independent-directory layer-path loss-saver numbered! observed-rows
                    saved-layers saved-rows saved-trainer stateful-callbacks trainer-path)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings))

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
        (check-equal? (trainer-hparams loaded) (hasheq 'scale 0.5) "one epoch halved it once")
        (check-equal? (unbox epoch-at-load) (run-epoch run) "epoch")
        (check-equal? (tensor->list (loaded probe)) (tensor->list (one-epoch probe))
                      "the forward, which the keyword argument scales")))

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

  (define (callback-states path)
    (hash-ref (read-checkpoint path) "callbacks"))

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
      (check-equal? (comparable (callback-states saved-again))
                    (comparable (callback-states callbacks-path)))))

  (test-case "L3: every callback that saves state has its state in a file"
    (define keys-in-files
      (append-map (lambda (path) (hash-keys (callback-states path)))
                  (list trainer-path callbacks-path)))
    (define keys-by-constructor
      (for/fold ([table (hasheq)]) ([recorded (in-list (recorded-cases))]
                                    #:when (eq? 'torch/train (car recorded)))
        (match-define (list* _ (cons constructor _) fields) recorded)
        (hash-update table constructor
                     (lambda (keys) (append (map car (cdr (assq 'callbacks fields))) keys))
                     '())))
    (for ([(constructor keys) (in-hash keys-by-constructor)] #:when (pair? keys))
      (check-not-false (ormap (lambda (key) (member key keys-in-files)) keys)
                       (symbol->string constructor)))))
