#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/match match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt"
                    * + backward! cuda-available? device dtype make-generator ones randn sum
                    tensor to)
           (only-in "../nn.rkt"
                    Linear Parameter Sequential adam adamw add-param-group! chained-scheduler
                    cosine-annealing-lr cosine-annealing-warm-restarts exponential-lr grad-scaler
                    grad-scaler-scale grad-scaler-scale-loss grad-scaler-step! grad-scaler-update!
                    lambda-lr layer-copy learning-rate load-optimizer-state! load-scheduler-state!
                    mse-loss one-cycle-lr optimizer-param-groups optimizer-state-dict param-group
                    param-group-count param-group-hyperparameters param-group-params
                    param-group-set! parameters rmsprop scheduler-rate scheduler-state-dict
                    scheduler-step-count sequential-lr set-learning-rate! sgd step! step-lr
                    zero-grads!)
           (only-in (submod "../nn/optim-state.rkt" private) live-optimizer-state-dict)
           (only-in "private/blame.rkt" blamed contract-violation?)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/plain-sgd.rkt" plain-sgd)
           (only-in "private/trainer-kit.rkt" apply-keywords)
           (only-in "private/within.rkt" bounded-test))

  (define configs
    `(("sgd" ,sgd ((#:lr . 0.1) (#:momentum . 0.9)) ((#:weight-decay . 0.1)) (loop foreach fused))
      ("adam" ,adam ((#:lr . 0.02) (#:weight-decay . 0.01)) ((#:beta1 . 0.8)) (loop foreach fused))
      ("adamw" ,adamw ((#:lr . 0.02)) ((#:lr . 0.001)) (loop foreach fused))
      ("rmsprop" ,rmsprop ((#:lr . 0.01) (#:momentum . 0.5)) ((#:alpha . 0.9)) (loop foreach))))

  (define (mode-keywords mode)
    (match mode
      ['loop '((#:foreach? . #f))]
      ['foreach '()]
      ['fused '((#:fused? . #t))]))

  (define g (make-generator 5))
  (define x (randn 6 4 #:generator g))
  (define y (randn 6 2 #:generator g))

  (define (fresh-net) (Sequential (Linear 4 8) (Linear 8 2)))

  (define (halves net)
    (match-define (list w1 b1 w2 b2) (parameters net))
    (values (list w1 b1) (list w2 b2)))

  (define (steps! opt net n)
    (define everything (sgd (parameters net) #:lr 0.0))
    (for ([_ (in-range n)])
      (zero-grads! everything)
      (~> x net (mse-loss y) backward!)
      (step! opt)))

  (define (check-same-run opt net twin-opt twin label)
    (check-equal? (layer-bytes twin) (layer-bytes net) (format "~a: parameters" label))
    (check-equal? (comparable (optimizer-state-dict twin-opt twin))
                  (comparable (optimizer-state-dict opt net))
                  (format "~a: state" label)))

  (define (rates-of opt)
    (for/list ([i (in-range (param-group-count opt))])
      (learning-rate opt #:group i)))

  (define (group-params opt)
    (map param-group-params (optimizer-param-groups opt)))

  (for* ([c (in-list configs)]
         #:do [(match-define (list name make options group-options modes) c)]
         [mode (in-list modes)])
    (define label (format "~a, ~a" name mode))
    (define (optimizer-over params)
      (apply-keywords make (append options (mode-keywords mode)) params))
    (define (joining params)
      (apply-keywords param-group group-options params))
    (define (grown net)
      (define-values (front back) (halves net))
      (define opt (optimizer-over front))
      (add-param-group! opt (joining back))
      opt)
    (define (built net)
      (define-values (front back) (halves net))
      (optimizer-over (list (param-group front) (joining back))))

    (bounded-test (format "A3: ~a: a group added before the first step is one built in" label)
      (define net (fresh-net))
      (define twin (layer-copy net))
      (define opt (built net))
      (define twin-opt (grown twin))
      (check-equal? (map param-group-hyperparameters (optimizer-param-groups twin-opt))
                    (map param-group-hyperparameters (optimizer-param-groups opt)))
      (steps! opt net 5)
      (steps! twin-opt twin 5)
      (check-same-run opt net twin-opt twin label))

    (bounded-test (format "A4: ~a: a state with an added group loads, built in or added" label)
      (define net (fresh-net))
      (define-values (front back) (halves net))
      (define opt (optimizer-over front))
      (steps! opt net 2)
      (add-param-group! opt (joining back))
      (steps! opt net 2)
      (define saved (optimizer-state-dict opt net))
      (check-equal? (map (lambda (h) (hash-ref h "params")) (hash-ref saved "param_groups"))
                    '(("0.weight" "0.bias") ("1.weight" "1.bias")))
      (check-equal? (comparable (live-optimizer-state-dict opt net)) (comparable saved))
      (define twins
        (for/list ([rebuild (in-list (list built grown))])
          (define twin (layer-copy net))
          (define twin-opt (rebuild twin))
          (load-optimizer-state! twin-opt twin saved)
          (check-equal? (comparable (optimizer-state-dict twin-opt twin)) (comparable saved))
          (cons twin-opt twin)))
      (steps! opt net 3)
      (for ([(twin-opt twin) (in-dict twins)])
        (steps! twin-opt twin 3)
        (check-same-run opt net twin-opt twin label)))

    (bounded-test (format "A3: ~a: a joined group steps as an optimizer of its own" label)
      (define net (fresh-net))
      (define twin (layer-copy net))
      (define-values (front back) (halves net))
      (define-values (twin-front twin-back) (halves twin))
      (define opt (optimizer-over front))
      (steps! opt net 2)
      (define first-opt (optimizer-over twin-front))
      (steps! first-opt twin 2)
      (add-param-group! opt (joining back))
      (define second-opt (optimizer-over (list (joining twin-back))))
      (steps! opt net 3)
      (define everything (sgd (parameters twin) #:lr 0.0))
      (for ([_ (in-range 3)])
        (zero-grads! everything)
        (~> x twin (mse-loss y) backward!)
        (step! first-opt)
        (step! second-opt))
      (check-equal? (layer-bytes twin) (layer-bytes net)))

    (define (check-elsewhere what place)
      (bounded-test (format "~a: a group on another ~a steps as an optimizer of its own" label what)
        (define (leaves)
          (values (Parameter (tensor '(0.5 -0.25))) (~> (tensor '(1.5 2.0)) place Parameter)))
        (define-values (near far) (leaves))
        (define-values (twin-near twin-far) (leaves))
        (define opt (optimizer-over (list near)))
        (add-param-group! opt (joining (list far)))
        (define alone (list (optimizer-over (list twin-near))
                            (optimizer-over (list (joining (list twin-far))))))
        (for ([_ (in-range 3)])
          (for ([o (in-list (cons opt alone))]) (zero-grads! o))
          (for ([p (in-list (list near far twin-near twin-far))])
            (~> (* p p) sum backward!))
          (for-each step! (cons opt alone)))
        (check-equal? (map host-bytes (list near far)) (map host-bytes (list twin-near twin-far)))
        (check-equal? (list (dtype far) (device far)) (list (dtype twin-far) (device twin-far)))))

    (check-elsewhere "dtype" (lambda (t) (to t 'float64)))
    (when (cuda-available?)
      (check-elsewhere "device" (lambda (t) (to t 'cuda)))))

  (test-case "A3: an omitted hyperparameter is the keyword, whatever group 0 holds by then"
    (define-values (front back) (halves (fresh-net)))
    (define opt (sgd front #:lr 0.1 #:momentum 0.9 #:nesterov? #t #:weight-decay 0.01))
    (set-learning-rate! opt 0.5)
    (param-group-set! opt 0 'momentum 0.3)
    (param-group-set! opt 0 'nesterov? #f)
    (param-group-set! opt 0 'weight-decay 0.7)
    (add-param-group! opt (param-group back))
    (check-equal? (map param-group-hyperparameters (optimizer-param-groups opt))
                  (list (hasheq 'lr 0.5 'momentum 0.3 'nesterov? #f 'weight-decay 0.7)
                        (hasheq 'lr 0.1 'momentum 0.9 'nesterov? #t 'weight-decay 0.01))))

  (test-case "A3: groups join last, in order, an empty one included"
    (match-define (and ps (list a b c d)) (parameters (fresh-net)))
    (define opt (sgd (list (param-group (list b)) (param-group (list a))) #:lr 0.1))
    (add-param-group! opt (param-group (list d) #:lr 0.2))
    (add-param-group! opt (param-group '() #:lr 0.3))
    (add-param-group! opt (param-group (list c) #:lr 1/2))
    (check-equal? (map (lambda (group) (map (lambda (p) (length (memq p ps))) group))
                       (group-params opt))
                  '((3) (4) (1) () (2)))
    (check-equal? (rates-of opt) '(0.1 0.1 0.2 0.3 0.5)))

  (test-case "B6: a parameter equal to one the optimizer has still joins"
    (define (leaf) (Parameter (ones 2)))
    (define opt (sgd (list (leaf)) #:lr 0.1))
    (add-param-group! opt (param-group (list (leaf) (leaf))))
    (check-equal? (map length (group-params opt)) '(1 2)))

  (define (refused-with rx)
    (contract-violation? (blamed "add-param-group-test")
                         (regexp (string-append "^add-param-group!: .*" (regexp-quote rx)))))

  (test-case "A5: a violated precondition names add-param-group!, and the optimizer is unchanged"
    (define net (fresh-net))
    (define-values (front back) (halves net))
    (match-define (list w b) back)
    (define integers (tensor '(1 2) #:dtype 'int64))
    (for* ([c (in-list configs)])
      (match-define (list name make options _ _) c)
      (define opt (apply-keywords make options front))
      (steps! opt net 2)
      (define groups (optimizer-param-groups opt))
      (define before (comparable (optimizer-state-dict opt net)))
      (define foreign (if (eq? make rmsprop) '(#:beta1 . 0.5) '(#:alpha . 0.5)))
      (for ([(why group)
             (in-dict
              (list (cons "already in one of the optimizer's groups"
                          (param-group (list w (car front) b)))
                    (cons "a parameter appears twice in the group" (param-group (list w b w)))
                    (cons "not floating-point" (param-group (list w integers)))
                    (cons "a hyperparameter this optimizer does not have"
                          (apply-keywords param-group (list foreign) back))))])
        (check-exn (refused-with why) (lambda () (add-param-group! opt group))
                   (format "~a: ~a" name why))
        (check-eq? (optimizer-param-groups opt) groups)
        (check-equal? (comparable (optimizer-state-dict opt net)) before))
      (add-param-group! opt (param-group back))
      (check-exn (refused-with "already in") (lambda ()
                                               (add-param-group! opt (param-group (list b)))))
      (check-equal? (param-group-count opt) 2)))

  (test-case "A5: an optimizer without groups of this library's, and a group that is none"
    (define ps (parameters (Linear 2 1)))
    (check-exn (refused-with "lr-optimizer/c")
               (lambda () (add-param-group! (plain-sgd ps 0.1) (param-group '()))))
    (check-exn (refused-with "param-group?")
               (lambda () (add-param-group! (sgd ps #:lr 0.1) (parameters (Linear 2 1))))))

  (define (scheduled make)
    (define-values (front back) (halves (fresh-net)))
    (define opt (sgd front #:lr 1.0))
    (define schedule (make opt))
    (for ([_ (in-range 2)]) (step! schedule))
    (add-param-group! schedule (param-group back #:lr 0.5))
    (values opt schedule))

  (define (step-of o) (step-lr o #:step-size 2 #:gamma 0.5))
  (define (lambda-of o) (lambda-lr o (lambda (t) (expt 0.5 t))))
  (define (restarts-of o) (cosine-annealing-warm-restarts o #:t-0 3))
  (define (cycle-of o) (one-cycle-lr o #:max-lr 1.0 #:total-steps 12))
  (define (exponential-of o) (exponential-lr o #:gamma 0.5))

  (define ((sequence milestone . makes) o)
    (sequential-lr o (map (lambda (make) (make o)) makes) #:milestones (list milestone)))

  (test-case "A2: a schedule that cannot take a group raises, naming itself, and stays as it was"
    (for ([(who make)
           (in-dict
            (list (cons "lambda-lr" lambda-of)
                  (cons "cosine-annealing-warm-restarts" restarts-of)
                  (cons "one-cycle-lr" cycle-of)
                  (cons "cosine-annealing-lr" (lambda (o) (cosine-annealing-lr o #:t-max 2)))
                  (cons "sequential-lr" (sequence 3 exponential-of step-of))
                  (cons "sequential-lr" (sequence 3 step-of restarts-of))
                  (cons "sequential-lr" (sequence 3 step-of cycle-of))))])
      (define-values (opt schedule) (scheduled make))
      (define rates (rates-of opt))
      (define state (scheduler-state-dict schedule))
      (define named (regexp (string-append "^" who ": .*joined")))
      (for ([_ (in-range 2)])
        (check-exn named (lambda () (step! schedule)) who)
        (check-equal? (rates-of opt) rates who)
        (check-equal? (scheduler-state-dict schedule) state who))))

  (test-case "A2: schedules a group joined after cannot start a sequence"
    (define-values (front back) (halves (fresh-net)))
    (define opt (sgd front #:lr 1.0))
    (define early (list (step-of opt) (exponential-of opt)))
    (add-param-group! opt (param-group back #:lr 0.5))
    (check-exn (contract-violation? (blamed "add-param-group-test") #rx"^sequential-lr: .*joined")
               (lambda () (sequential-lr opt early #:milestones '(2))))
    (check-equal? (rates-of opt) '(1.0 0.5))
    (define chain (chained-scheduler early))
    (step! chain)
    (check-equal? (rates-of opt) '(0.5 0.25)))

  (test-case "A2: a schedule built after the group joined covers it"
    (define-values (opt early) (scheduled lambda-of))
    (define late (lambda-of opt))
    (step! late)
    (check-equal? (rates-of opt) '(0.5 0.25))
    (check-exn #rx"^lambda-lr: " (lambda () (step! early))))

  (test-case "A2: scheduler-rate has a joined group's rate from the next step!"
    (define-values (_opt schedule) (scheduled exponential-of))
    (check-exn (contract-violation? (blamed "add-param-group-test") #rx"^scheduler-rate: ")
               (lambda () (scheduler-rate schedule #:group 1)))
    (step! schedule)
    (check-equal? (scheduler-rate schedule #:group 1) 0.25))

  (test-case "A4: a schedule's state resumes once the group is back"
    (for ([make (in-list (list step-of exponential-of
                               (lambda (o) (cosine-annealing-lr o #:t-max 12))
                               (sequence 1 exponential-of step-of)
                               (lambda (o)
                                 (chained-scheduler (list (step-of o) (exponential-of o))))))]
          [after (in-range 2)])
      (define-values (opt schedule) (scheduled make))
      (for ([_ (in-range after)]) (step! schedule))
      (define saved (scheduler-state-dict schedule))
      (define-values (front back) (halves (fresh-net)))
      (define rebuilt-opt (sgd front #:lr 1.0))
      (define rebuilt (make rebuilt-opt))
      (add-param-group! rebuilt-opt (param-group back #:lr 0.5))
      (load-scheduler-state! rebuilt saved)
      (for ([rate (in-list (rates-of opt))] [i (in-naturals)])
        (set-learning-rate! rebuilt-opt rate #:group i))
      (check-equal? (scheduler-state-dict rebuilt) saved)
      (for ([_ (in-range 4)])
        (step! schedule)
        (step! rebuilt)
        (check-equal? (rates-of rebuilt-opt) (rates-of opt)))
      (check-equal? (scheduler-step-count rebuilt) (scheduler-step-count schedule))))

  (test-case "A4: a schedule's state from before a join does not fit one built after it"
    (define-values (_early-opt early) (scheduled exponential-of))
    (define-values (late-opt _) (scheduled exponential-of))
    (define late (exponential-of late-opt))
    (define state (scheduler-state-dict late))
    (check-exn #rx"base_lrs" (lambda () (load-scheduler-state! late (scheduler-state-dict early))))
    (check-equal? (scheduler-state-dict late) state)
    (check-exn #rx"base_lrs" (lambda () (load-scheduler-state! early state))))

  (define (scaled-run make mode factors #:scaled? scaled?)
    (define front (Parameter (tensor '(0.5 -0.25))))
    (define back (Parameter (tensor '(1.5 2.0))))
    (define opt (apply-keywords make (cons '(#:lr . 0.1) (mode-keywords mode)) (list front)))
    (define s (grad-scaler #:device 'cpu #:init-scale 8))
    (define (square p) (~> (* p p) sum))
    (for ([f (in-list factors)] [n (in-naturals)])
      (when (= n 1) (add-param-group! opt (param-group (list back))))
      (zero-grads! opt)
      (define loss
        (if (zero? n) (square front) (+ (square front) (* (square back) f))))
      (cond
        [scaled?
         (backward! (grad-scaler-scale-loss s loss))
         (grad-scaler-step! s opt)
         (grad-scaler-update! s)]
        [else
         (backward! loss)
         (when (< f +inf.0) (step! opt))]))
    (cons (grad-scaler-scale s) (map host-bytes (list front back))))

  (bounded-test "the grad scaler unscales a joined group, and its inf skips the step"
    (for* ([make (in-list (list sgd adam rmsprop))]
           [mode (in-list (if (eq? make rmsprop) '(loop foreach) '(loop foreach fused)))])
      (match-define (cons scale scaled) (scaled-run make mode '(1.0 1.0 +inf.0 1.0) #:scaled? #t))
      (match-define (cons _ plain) (scaled-run make mode '(1.0 1.0 +inf.0 1.0) #:scaled? #f))
      (check-equal? scale 4.0)
      (check-equal? scaled plain))))
