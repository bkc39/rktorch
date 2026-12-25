#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list remove-duplicates)
           (only-in racket/match match match-define)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../main.rkt" make-generator randn)
           (only-in "../nn.rkt"
                    Linear adam add-param-group! mse-loss named-parameters optimizer-state-dict
                    param-group param-group-count parameters step-lr)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/comparable.rkt" comparable layer-bytes)
           (only-in "private/monitor-world.rkt" monitor-row single)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-steps)
           (only-in "private/within.rkt" bounded-test))

  (define g (make-generator 7))
  (define data (tensor-dataset (randn 8 4 #:generator g) (randn 8 2 #:generator g)))

  (define (batches) (dataloader data #:batch-size 4))

  (define (thaw! opt backbone)
    (add-param-group! opt (param-group backbone #:lr 0.01)))

  (define-trainer Thawing (backbone head groups)
    (define-init (g)
      (set! backbone (Linear 4 4))
      (set! head (Linear 4 2))
      (set! groups g))
    (define-optimizers
      (define opt
        (adam (match groups
                ['declared (list (param-group (parameters head))
                                 (param-group (parameters backbone) #:lr 0.01))]
                [_ (parameters head)])
              #:lr 0.1))
      (define schedule (step-lr opt #:step-size 1 #:gamma 0.5))
      (when (eq? groups 'joined) (thaw! opt (parameters backbone)))
      (values opt (scheduler-config schedule #:interval 'epoch)))
    (define-training-step (x y) (~> x backbone head (mse-loss y))))

  (define (backbone-of tr)
    (for/list ([(name p) (in-dict (named-parameters tr))]
               #:when (string-prefix? name "backbone."))
      p))

  (define (thaw-at epoch)
    (lambda-callback
     #:on-train-epoch-start
     (lambda (r)
       (match-define (list opt) (run-optimizers r))
       (when (and (= (run-epoch r) epoch) (= (param-group-count opt) 1))
         (thaw! opt (backbone-of (run-trainer r)))))))

  (bounded-test "hparam-monitor names a joined group from the epoch it joins"
    (define l (collecting-logger))
    (void (fit (Thawing 'head) (batches) #:max-epochs 2 #:logger l
               #:callbacks (list (thaw-at 1) (hparam-monitor #:logging-interval 'epoch))))
    (define rows
      (for*/list ([(_ metrics) (in-dict (collecting-steps l))]
                  [row (in-value (monitor-row metrics "lr-"))]
                  #:unless (hash-empty? row))
        row))
    (check-equal? (remove-duplicates rows)
                  (list (hasheq 'lr-Adam (single 0.1))
                        (hasheq 'lr-Adam/pg1 (single 0.05) 'lr-Adam/pg2 (single 0.01)))))

  (bounded-test "a fit resumed after a group joined equals the uninterrupted one"
    (with-temporary-directory (dir #:template "thaw-~a")
      (define path (build-path dir "thaw.ckpt"))
      (define (finished groups ckpt callbacks)
        (define tr (Thawing groups))
        (define state (box #f))
        (define keep
          (lambda-callback
           #:on-train-end
           (lambda (r)
             (match-define (list opt) (run-optimizers r))
             (set-box! state (comparable (optimizer-state-dict opt tr))))))
        (void (fit tr (batches) #:max-epochs 4 #:logger #f #:ckpt-path ckpt
                   #:gradient-clip-val 0.05
                   #:callbacks (cons keep callbacks)))
        (list (layer-bytes tr) (unbox state)))
      (define save
        (lambda-callback
         #:on-train-epoch-end
         (lambda (r) (when (= (run-epoch r) 2) (save-checkpoint! r path)))))
      (define straight (finished 'head #f (list (thaw-at 1) save)))
      (for ([groups (in-list '(joined declared))])
        (check-equal? (finished groups path '()) straight (symbol->string groups))))))
