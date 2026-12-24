#lang racket/base

(require (only-in threading ~>)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt" cpu-device make-generator manual-seed! randn)
         (only-in "../../nn.rkt"
                  BatchNorm1d Dropout Linear Sequential adamw mse-loss parameters step-lr)
         (only-in "../../private/util.rkt" with-temporary-directory)
         "../../train.rkt"
         (only-in "comparable.rkt" comparable layer-bytes)
         (only-in "trainer-kit.rkt" apply-keywords at? call-with-quiet-stderr))

(provide Averaged
         batches-per-epoch
         fitted
         noting-weights
         outcome
         raising-at
         saving
         seeded
         train
         val
         weights-of)

(define batches-per-epoch 6)

(define-trainer Averaged (net failing-epoch fail)
  (define-init (#:fail-validation-at [epoch #f] #:fail! [fail! void] #:norm [norm BatchNorm1d])
    (set! net (Sequential (Linear 4 8) (norm 8) (Dropout #:p 0.5) (Linear 8 1)))
    (set! failing-epoch epoch)
    (set! fail fail!))
  (define-optimizers
    (define opt (adamw (parameters net) #:lr 0.05))
    (values opt (scheduler-config (step-lr opt #:step-size 4 #:gamma 0.5) #:interval 'step)))
  (define-training-step (x y)
    (define loss (mse-loss (net x) y))
    (log! 'train-loss loss)
    loss)
  (define-validation-step (x y)
    (log! 'val-loss (mse-loss (net x) y))
    (when (and (equal? (run-epoch run) failing-epoch) (= 1 (run-batch-index run)))
      (fail))))

(define (rows n generator)
  (tensor-dataset (randn n 4 #:generator generator) (randn n 1 #:generator generator)))

(define (train)
  (dataloader (rows (* 4 batches-per-epoch) (make-generator 3))
              #:batch-size 4 #:shuffle? #t #:generator (make-generator 11)))

(define (val)
  (dataloader (rows 8 (make-generator 5)) #:batch-size 4))

(define (fitted tr callbacks #:epochs [epochs 3] #:accumulate [accumulate 1]
                #:interval [interval #f] #:seed [seed 0] #:ckpt-path [ckpt-path #f]
                #:logger [logger #f] #:device [device (cpu-device)])
  (manual-seed! seed)
  (random-seed seed)
  (call-with-quiet-stderr
   (lambda ()
     (fit tr (train) #:val (val) #:max-epochs epochs #:logger logger #:callbacks callbacks
          #:accumulate-grad-batches accumulate #:val-check-interval interval
          #:log-every-n-steps 1 #:ckpt-path ckpt-path #:device device))))

(define (seeded make #:seed [seed 0])
  (manual-seed! seed)
  (make))

(define (weights-of tr)
  (make-immutable-hash (layer-bytes tr)))

(define (noting-weights note!)
  (lambda-callback #:on-train-batch-end (lambda (r . _) (~> r run-trainer weights-of note!))))

(define (raising-at point occurrence)
  (define left #f)
  (define (raise-here! name _run)
    (when (and left (eq? name point))
      (define now left)
      (set! left (and (positive? now) (sub1 now)))
      (unless left
        (error "planned failure in the swap"))))
  (define (arm! r . _)
    (when (at? r 1 (sub1 batches-per-epoch))
      (set! left occurrence)))
  (values raise-here! (lambda-callback #:on-train-batch-end arm!)))

(define (saving hook path #:at [epoch 1] #:batch [batch #f])
  (define (save! r . _)
    (when (and (equal? (run-epoch r) epoch) (or (not batch) (equal? (run-batch-index r) batch)))
      (save-checkpoint! r path)))
  (apply-keywords lambda-callback (list (cons hook save!))))

(define (outcome r)
  (with-temporary-directory (dir #:template "averaged-~a")
    (define path (build-path dir "outcome.ckpt"))
    (save-checkpoint! r path)
    (define tree (read-checkpoint path))
    (define averaged
      (for/hash ([key (in-list '("state_dict" "current_model_state" "averaging_state"
                                              "optimizer_states" "lr_schedulers" "global_step"))])
        (values key (comparable (hash-ref tree key #f)))))
    (~> averaged
        (hash-set "trainer" (~> r run-trainer weights-of))
        (hash-set "callback" (~> tree (hash-ref "callbacks") (hash-ref "EMAWeightAveraging" #f))))))
