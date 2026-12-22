#lang racket/base

(require (only-in racket/match == match match-define)
         (only-in racket/string string-contains? string-join)
         (only-in "../../data/loader.rkt" dataloader tensor-dataset)
         (only-in "../../main.rkt" generator-state make-generator manual-seed! randn rng-state)
         (only-in "../../nn.rkt" Dropout Linear Sequential mse-loss parameters sgd)
         (only-in "../../private/util.rkt" with-temporary-directory)
         "../../train.rkt"
         (only-in "comparable.rkt" host-bytes layer-bytes)
         (only-in rackunit
                  check-equal? check-exn define-check fail-check test-case with-check-info)
         (only-in "trainer-kit.rkt" call-with-logged-warnings call-with-quiet-stderr toy-loader)
         (only-in "wedge.rkt" call-with-process-deadline))

(provide call-with-live-run
         check-exn/contract
         check-malformed-refused
         check-refused-before-any-hook
         directory-names
         edit-at
         fit-draws
         fit-resumed
         loop-edit
         mid-epoch-file
         removed
         reshaping
         Small
         saving-callback
         step-saving-callback
         stored)

(define (reshaping key edit)
  (lambda-callback #:state-key (format "reshape-~a" key)
                   #:on-save-checkpoint (lambda (_r tree) (edit tree))))

(define removed (string->uninterned-symbol "removed"))

(define (path-set h keys v)
  (match keys
    ['() v]
    [(list k) #:when (eq? v removed) (hash-remove h k)]
    [(cons k more) (hash-set h k (path-set (hash-ref h k #f) more v))]))

(define ((edit-at keys v) tree)
  (match-define (cons k more) keys)
  (match (path-set (hash-ref tree k #f) more v)
    [(== removed eq?) (hash-remove! tree k)]
    [edited (hash-set! tree k edited)]))

(define (loop-edit key v)
  (reshaping key (edit-at (list "loops" "fit_loop" key) v)))

(define (directory-names dir)
  (if (directory-exists? dir) (map path->string (directory-list dir)) '()))

(define-trainer Small (net lr)
  (define-init () (set! net (Linear 2 1)) (set! lr 0.1))
  (define-hparams lr)
  (define-optimizers (sgd (parameters net) #:lr lr))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

(define-trainer Drawing (net)
  (define-init () (set! net (Sequential (Linear 2 4) (Dropout #:p 0.5) (Linear 4 1))))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))

(define (fit-draws callbacks #:epochs [epochs 3])
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (manual-seed! 0)
    (random-seed 0)
    (define seeded (host-bytes (rng-state)))
    (define source (make-generator 3))
    (define shuffle (make-generator 5))
    (define (data n) (tensor-dataset (randn n 2 #:generator source) (randn n 1 #:generator source)))
    (define tr (Drawing))
    (void (fit tr (dataloader (data 8) #:batch-size 2 #:shuffle? #t #:generator shuffle)
               #:val (dataloader (data 4) #:batch-size 2 #:shuffle? #t)
               #:max-epochs epochs #:logger #f #:callbacks callbacks))
    (hasheq 'parameters (layer-bytes tr)
            'seeded-rng seeded
            'cpu-rng (host-bytes (rng-state))
            'racket-rng (pseudo-random-generator->vector (current-pseudo-random-generator))
            'loader-generator (host-bytes (generator-state shuffle)))))

(define-check (check-exn/contract rx thunk)
  (define raised (with-handlers ([exn:fail:contract? values]) (thunk) #f))
  (unless raised
    (fail-check "no exn:fail:contract was raised"))
  (unless (regexp-match? rx (exn-message raised))
    (with-check-info (['exn-message (exn-message raised)])
      (fail-check "the exn:fail:contract's message does not match"))))

(define (call-with-live-run proc #:trainer [trainer (Small)] #:callbacks [callbacks '()]
                            #:max-epochs [epochs 1])
  (fit trainer (toy-loader 4) #:val (toy-loader 2) #:max-epochs epochs #:logger #f
       #:callbacks (append callbacks (list (lambda-callback #:on-train-end proc)))))

(define (stored value-box)
  (lambda-callback #:state-key "stored"
                   #:on-save-checkpoint
                   (lambda (_r ckpt) (hash-set! ckpt "probe" (unbox value-box)))))

(define-callback saving-callback (path-of weights-only?)
  #:kind checkpoint
  (define-init (p #:weights-only? [w? #f]) (set! path-of p) (set! weights-only? w?))
  (define-state-key "saving")
  (define-hook (on-train-epoch-end)
    (save-checkpoint! run (path-of run) #:weights-only? weights-only?)))

(define (step-saving-callback path step)
  (lambda-callback #:on-train-batch-end
                   (lambda (r . _)
                     (when (and (= (run-global-step r) step) (not (file-exists? path)))
                       (save-checkpoint! r path)))))

(define (mid-epoch-file dir name #:step [step 1] #:edits [edits '()]
                        #:loader [loader (toy-loader 8)])
  (define path (build-path dir name))
  (void (fit (Small) loader #:max-epochs 1 #:logger #f #:accumulate-grad-batches 2
             #:callbacks (append edits (list (step-saving-callback path step)))))
  path)

(define (fit-resumed path loader #:accumulate [accumulate 2] #:callbacks [callbacks '()])
  (call-with-logged-warnings
   (lambda ()
     (call-with-quiet-stderr
      (lambda ()
        (fit (Small) loader #:max-epochs 2 #:logger #f #:ckpt-path path
             #:accumulate-grad-batches accumulate #:callbacks callbacks))))))

(define (check-refused-before-any-hook rx path loader what)
  (define seen (box '()))
  (check-exn (lambda (e)
               (and (regexp-match? rx (exn-message e))
                    (string-contains? (exn-message e) (path->string path))))
             (lambda ()
               (fit-resumed path loader
                            #:callbacks (list (lambda-callback
                                               #:setup
                                               (lambda (_r _s) (set-box! seen '(setup)))))))
             what)
  (check-equal? (unbox seen) '() (format "~a: no hook ran" what)))

(define (check-malformed-refused entries make-loader #:template template #:law [law #f]
                                 #:phase [phase #f])
  (define phase-edits
    (if phase
        (list (reshaping 'phase (edit-at '("loops" "fit_loop" "phase") phase)))
        '()))
  (with-temporary-directory (dir #:template template)
    (for ([malformed (in-list entries)] [i (in-naturals)])
      (match-define (list keys v) malformed)
      (define key (string-join keys "."))
      (test-case (format "~a~a as ~e is refused before any hook, naming the path and the key"
                         (if law (format "~a: " law) "") key v)
        (call-with-process-deadline
         60
         #:what (format "refusing a malformed ~a" key)
         (lambda ()
           (define loader (make-loader))
           (define path (mid-epoch-file dir (format "~a.ckpt" i) #:loader loader
                                        #:edits (cons (reshaping i (edit-at keys v)) phase-edits)))
           (check-refused-before-any-hook (regexp (string-append "cannot be resumed.*key: \""
                                                                 (regexp-quote key)))
                                          path loader key)))))))
