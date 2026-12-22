#lang racket/base

(module+ test
  (require (only-in json jsexpr->string)
           (only-in racket/list remove-duplicates)
           (only-in racket/match match-define)
           (only-in threading ~>)
           rackunit
           (only-in "../main.rkt" accelerator-if-available cpu-device numel ones zeros-like)
           (only-in "../nn.rkt"
                    Linear Sequential adam learning-rate mse-loss one-cycle-lr parameters sgd
                    state-dict)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "../train/private/format.rkt" write-checkpoint!)
           (only-in "private/checkpoint-kit.rkt" check-exn/contract)
           (only-in "private/comparable.rkt" comparable host-bytes)
           (only-in "private/heap-allocation.rkt" peak-growth)
           (only-in "private/trainer-kit.rkt" toy-loader))

  (define-trainer Moving (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (adam (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define (bias-moment tree)
    (define opt (car (hash-ref tree "optimizer_states")))
    (hash-ref (hash-ref (hash-ref opt "state") "net.bias") "exp_avg"))

  (test-case "on-save-checkpoint sees the optimizer's own moments, and the file holds them as saved"
    (for ([on (in-list (remove-duplicates (list (cpu-device) (accelerator-if-available))))])
      (with-temporary-directory (dir #:template "live-~a")
        (define path (build-path dir "m.ckpt"))
        (define seen (box #f))
        (define (save-first-epoch r)
          (when (zero? (run-epoch r))
            (save-checkpoint! r path)))
        (define (note-moment _r tree)
          (define m (bias-moment tree))
          (set-box! seen (cons m (host-bytes m))))
        (void (fit (Moving) (toy-loader 4) #:max-epochs 2 #:logger #f #:device on
                   #:callbacks (list (lambda-callback #:on-train-epoch-end save-first-epoch
                                                      #:on-save-checkpoint note-moment))))
        (match-define (cons m at-save) (unbox seen))
        (check-not-equal? (host-bytes m) at-save
                          (format "~a: the second epoch moved the moment the hook saw" on))
        (check-equal? (host-bytes (bias-moment (read-checkpoint path))) at-save
                      (format "~a: the file holds the moment as it was saved" on)))))

  (define-trainer Cycling (net peak)
    (define-init (p) (set! net (Linear 2 1)) (set! peak p))
    (define-optimizers
      (define opt (sgd (parameters net) #:lr 0.1))
      (values opt (scheduler-config (one-cycle-lr opt #:max-lr peak #:total-steps 8)
                                    #:interval 'step)))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "#623: a one-cycle resumed with another max-lr follows the saved rates"
    (with-temporary-directory (dir #:template "cycle-~a")
      (define path (build-path dir "cycle.ckpt"))
      (define (rates-of tr #:save? [save? #f] #:ckpt-path [ckpt #f])
        (define seen (box '()))
        (define recorder
          (lambda-callback
           #:on-train-batch-end
           (lambda (r . _)
             (set-box! seen (cons (~> (run-optimizers r) car learning-rate) (unbox seen)))
             (when (and save? (= (run-global-step r) 3)) (save-checkpoint! r path)))))
        (void (fit tr (toy-loader 8) #:max-epochs 2 #:logger #f #:ckpt-path ckpt
                   #:callbacks (list recorder)))
        (reverse (unbox seen)))
      (define straight (rates-of (Cycling 0.1) #:save? #t))
      (define resumed (rates-of (Cycling 0.5) #:ckpt-path path))
      (check-equal? resumed (list-tail straight 3))
      (check-equal? (for/list ([g (in-list (~> (read-checkpoint path) (hash-ref "optimizer_states")
                                               car (hash-ref "param_groups")))])
                      (hash-ref g "max_lr"))
                    '(0.1))))

  (define layers 16)

  (define-trainer Wide (net)
    (define-init ()
      (set! net (apply Sequential (for/list ([_ (in-range layers)]) (Linear 512 512)))))
    (define-optimizers (adam (parameters net)))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define (model-tree tr)
    (for/hash ([e (in-list (state-dict tr))])
      (values (car e) (cdr e))))

  (define (adam-states model)
    (list (hash "state" (for/hash ([(name t) (in-hash model)])
                          (values name (hash "exp_avg" (zeros-like t)
                                             "exp_avg_sq" (zeros-like t)
                                             "step" 1))))))

  (test-case "load-from-checkpoint does not read the optimizer state a trainer without the hook never sees"
    (with-temporary-directory (dir #:template "lazy-~a")
      (define path (build-path dir "wide.ckpt"))
      (define model (model-tree (Wide)))
      (write-checkpoint! 'test path (hash "init_formals" '()
                                          "state_dict" model
                                          "optimizer_states" (adam-states model)))
      (define model-bytes (* 4 (for/sum ([t (in-hash-values model)]) (numel t))))
      (define growth (peak-growth (lambda () (load-from-checkpoint Wide path))))
      (check-true (< growth (* 3 model-bytes))
                  (format (string-append "the load grew the heap by ~a bytes; the model is ~a,"
                                         " its optimizer state twice that")
                          growth model-bytes))))

  (define seen (box #f))

  (define-trainer Plain (net)
    (define-init () (set! net (Linear 2 2)))
    (define-optimizers (adam (parameters net)))
    (define-training-step (x y) (mse-loss (net x) y)))

  (define-trainer Hooked (net)
    (define-init () (set! net (Linear 2 2)))
    (define-optimizers (adam (parameters net)))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-load-checkpoint tree) (set-box! seen tree)))

  (test-case "a trainer with on-load-checkpoint sees every entry, and a tensor under two names is one"
    (with-temporary-directory (dir #:template "hooked-~a")
      (define path (build-path dir "hooked.ckpt"))
      (define model (model-tree (Hooked)))
      (define moment (zeros-like (hash-ref model "net.weight")))
      (write-checkpoint! 'test path
                         (hash "init_formals" '()
                               "state_dict" model
                               "optimizer_states"
                               (list (hash "state" (hash "net.weight" (hash "exp_avg" moment
                                                                            "exp_avg_sq" moment))))
                               "ema" (list (hash-ref model "net.weight"))))
      (void (load-from-checkpoint Hooked path))
      (define tree (unbox seen))
      (check-equal? (comparable tree) (comparable (read-checkpoint path)))
      (match-define (hash-table ("exp_avg" avg) ("exp_avg_sq" avg-sq))
        (hash-ref (hash-ref (car (hash-ref tree "optimizer_states")) "state") "net.weight"))
      (check-eq? avg avg-sq "a tensor under two names in the optimizer state")
      (check-eq? (car (hash-ref tree "ema")) (hash-ref (hash-ref tree "state_dict") "net.weight")
                 "a tensor under a state_dict name and one read later")))

  (define-trainer Weighted (net weights)
    (define-init (w) (set! net (Linear 2 2)) (set! weights w))
    (define-optimizers (adam (parameters net)))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-hook (on-load-checkpoint tree)
      (set-box! seen (cons weights (hash-ref (hash-ref tree "hyper_parameters") "w")))))

  (test-case "the hook's tree shares the tensors the trainer was made from"
    (with-temporary-directory (dir #:template "shared-~a")
      (define path (build-path dir "weighted.ckpt"))
      (void (fit (Weighted (ones 3)) (toy-loader 4) #:max-epochs 1 #:logger #f
                 #:callbacks (list (lambda-callback
                                    #:on-train-end (lambda (r) (save-checkpoint! r path))))))
      (void (load-from-checkpoint Weighted path))
      (match-define (cons field entry) (unbox seen))
      (check-eq? field entry "one tensor, though the file was read in two parts")))

  (define (hand-built path text entries)
    (define meta (hasheq 'format "rktorch-checkpoint" 'version "1" 'checkpoint text))
    (define header (string->bytes/utf-8 (jsexpr->string (hash-set entries '__metadata__ meta))))
    (call-with-output-file path #:exists 'truncate
      (lambda (o)
        (write-bytes (integer->integer-bytes (bytes-length header) 8 #f #f) o)
        (write-bytes header o)
        (write-bytes (make-bytes 4 0) o))))

  (test-case "a missing or malformed optimizer entry is refused before the trainer is made"
    (with-temporary-directory (dir #:template "refused-~a")
      (define text "{\"init_formals\":[],\"optimizer_states\":[{\"$tensor\":\"$0\"}]}")
      (define cases
        (list (list "missing" (hasheq) #rx"^load-from-checkpoint: the checkpoint names a missing")
              (list "malformed"
                    (hasheq '$0 (hasheq 'dtype "F32" 'shape '(2) 'data_offsets '(0 4)))
                    #rx"^load-from-checkpoint: not a rktorch checkpoint")))
      (for* ([c (in-list cases)] [trainer (in-list (list (cons "plain" Plain) (cons "hooked" Hooked)))])
        (match-define (list label entries rx) c)
        (match-define (cons kind make) trainer)
        (define path (build-path dir (format "~a.ckpt" label)))
        (hand-built path text entries)
        (define made (box 0))
        (define (counted) (set-box! made (add1 (unbox made))) (make))
        (check-exn/contract rx
                            (lambda () (load-from-checkpoint counted path))
                            (format "~a, ~a" label kind))
        (check-equal? (unbox made) 0 (format "~a, ~a: no trainer made" label kind))))))
