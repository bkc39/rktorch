#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" make-generator manual-seed! randn)
           (only-in "../nn.rkt" Linear mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/checkpoint-kit.rkt" directory-names)
           (only-in "private/trainer-kit.rkt" call-with-logged-warnings))

  (define-trainer Plain (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define-callback checkpoint-tagger ()
    #:kind checkpoint
    (define-hook (on-train-epoch-end)
      (log! 'tag (exact->inexact (run-epoch run)))))

  (define (stale-save-warnings warnings)
    (filter (lambda (w) (regexp-match? #rx"logged in on-train-epoch-end" w)) warnings))

  (define (go dir callbacks-of max-epochs ckpt)
    (manual-seed! 0)
    (define tags (box '()))
    (define g (make-generator 1))
    (define data (tensor-dataset (randn 4 2 #:generator g) (randn 4 1 #:generator g)))
    (define reader
      (lambda-callback #:on-train-epoch-start
                       (lambda (r) (set-box! tags (cons (run-metric r 'tag) (unbox tags))))))
    (define-values (_r warnings)
      (call-with-logged-warnings
       (lambda ()
         (parameterize ([current-error-port (open-output-nowhere)])
           (fit (Plain) (dataloader data #:batch-size 2) #:max-epochs max-epochs
                #:logger #f #:ckpt-path ckpt #:callbacks (cons reader (callbacks-of dir)))))))
    (list (reverse (unbox tags)) warnings))

  (define (saver dir)
    (model-checkpoint #:dirpath dir #:monitor 'tag #:mode 'max #:save-top-k 2 #:save-last #t))

  (test-case "a model-checkpoint listed before a callback that logs warns once while saving"
    (with-temporary-directory (dir #:template "mc-first-~a")
      (match-define (list _ warnings)
        (go dir (lambda (d) (list (saver d) (checkpoint-tagger))) 3 #f))
      (match-define (list warning) (stale-save-warnings warnings))
      (check-regexp-match #rx"tagger[0-9]* callback logged in on-train-epoch-end after a checkpoint"
                          warning)
      (check-regexp-match #rx"list the saving callback last" warning)))

  (test-case "a model-checkpoint listed last saves twice an epoch, warns of no stale file, is exact"
    (with-temporary-directory (root #:template "mc-last-~a")
      (define (leg-dir name) (define d (build-path root name)) (make-directory d) d)
      (define (callbacks-of d)
        (list (checkpoint-tagger) (saver d)))
      (match-define (list straight straight-warnings) (go (leg-dir "straight") callbacks-of 4 #f))
      (define split (leg-dir "split"))
      (match-define (list first saving) (go split callbacks-of 2 #f))
      (check-equal? (directory-names split)
                    '("epoch=0-step=2.ckpt" "epoch=1-step=4.ckpt" "last.ckpt"))
      (match-define (list later resuming) (go split callbacks-of 4 'last))
      (check-equal? straight '(#f 0.0 1.0 2.0))
      (check-equal? (append first later) straight)
      (check-equal? (append straight-warnings saving) '())
      (match-define (list kept-directory) resuming)
      (check-regexp-match #rx"checkpoint directory .* exists and is not empty" kept-directory)))

  (test-case "a model-checkpoint that keeps no top-k file does not warn of a directory with files"
    (with-temporary-directory (dir #:template "mc-none-~a")
      (void (go dir (lambda (d) (list (checkpoint-tagger) (saver d))) 2 #f))
      (check-not-equal? (directory-list dir) '())
      (match-define (list _ warnings)
        (go dir (lambda (d) (list (model-checkpoint #:dirpath d #:save-top-k 0))) 2 #f))
      (check-equal? warnings '()))))
