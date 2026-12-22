#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../main.rkt" ones tensor->list with-no-grad zero!)
           (only-in "../nn.rkt" load-state! parameters)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "../train.rkt"
                    load-from-checkpoint run-epoch run-global-step trainer-hparams)
           (only-in "private/comparable.rkt" layer-bytes)
           (only-in "private/pre-117-models.rkt"
                    Renamed Saved epoch-at-load fit-saved layer-path numbered! saved-layers
                    saved-trainer trainer-path)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings))

  (test-case "L3: load-state! reads the layers' file strictly, each tensor under its name"
    (define loaded (saved-layers))
    (load-state! loaded layer-path #:strict? #t)
    (check-equal? (layer-bytes loaded) (layer-bytes (numbered! (saved-layers)))))

  (define (fitted trainer dir epochs #:ckpt-path [from #f])
    (define-values (run warnings)
      (call-with-logged-warnings
       (lambda () (fit-saved trainer dir #:epochs epochs #:ckpt-path from))))
    (values (list (layer-bytes trainer) (trainer-hparams trainer) (run-epoch run)
                  (run-global-step run))
            warnings))

  (define probe (ones 2 3))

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
        (define run (fit-saved one-epoch dir #:epochs 1))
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
        (define-values (straight _) (fitted (saved-trainer) (build-path dir "straight") 3))
        (define-values (resumed warnings)
          (fitted (forgetful (make)) (build-path dir "resumed") 3 #:ckpt-path trainer-path))
        (check-equal? resumed straight)
        (check-equal? (length warnings) 1)
        (check-regexp-match #rx"dirpath has changed from \"/pre-117\"" (car warnings))))))
