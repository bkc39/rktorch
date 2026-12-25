#lang racket/base

(module+ test
  (require (only-in racket/dict in-dict)
           (only-in racket/list list-update)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt"
                    * + backward! cuda-available? device dtype make-generator ones randn sum
                    tensor to)
           (only-in "../foreign/raw/regions.rkt" with-cleanup)
           (only-in (submod "../foreign/raw/cas.rkt" private) site-cas)
           (only-in "../nn.rkt"
                    Linear Parameter adam adamw add-param-group! chained-scheduler
                    cosine-annealing-lr grad-scaler grad-scaler-scale grad-scaler-scale-loss
                    grad-scaler-step! grad-scaler-update! layer-copy load-optimizer-state!
                    load-scheduler-state! mse-loss optimizer-param-groups optimizer-state-dict
                    param-group param-group-count param-group-hyperparameters
                    param-group-params param-group-set! parameters rmsprop scheduler-rate
                    scheduler-state-dict scheduler-step-count sequential-lr set-learning-rate!
                    sgd step! zero-grads!)
           (only-in (submod "../nn/optim-state.rkt" private) live-optimizer-state-dict)
           (only-in "private/blame.rkt" blamed contract-violation?)
           (only-in "private/comparable.rkt" comparable host-bytes layer-bytes)
           (only-in "private/joining-groups.rkt"
                    chained cosine-of cycle-of exponential-of fresh-net halves lambda-of
                    load-without! mode-keywords rates-of restarts-of schedule-then-join
                    schedule-together sequential step-and-exponential step-of)
           (only-in "private/plain-sgd.rkt" plain-sgd)
           (only-in "private/trainer-kit.rkt" apply-keywords)
           (only-in "private/within.rkt" bounded-test))

  (define configs
    `(("sgd" ,sgd ((#:lr . 0.1) (#:momentum . 0.9)) ((#:weight-decay . 0.1)) (loop foreach fused))
      ("adam" ,adam ((#:lr . 0.02) (#:weight-decay . 0.01)) ((#:beta1 . 0.8)) (loop foreach fused))
      ("adamw" ,adamw ((#:lr . 0.02)) ((#:lr . 0.001)) (loop foreach fused))
      ("rmsprop" ,rmsprop ((#:lr . 0.01) (#:momentum . 0.5)) ((#:alpha . 0.9)) (loop foreach))))

  (define g (make-generator 5))
  (define x (randn 6 4 #:generator g))
  (define y (randn 6 2 #:generator g))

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
    (match-define (list taken _) front)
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
                          (param-group (list w taken b)))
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

  (test-case "A5: a joining group's values are refused as the constructor refuses them"
    (define (verdict thunk)
      (with-handlers ([exn:fail:contract?
                       (lambda (e)
                         (regexp-match #rx"a parameter group's [^\n;]*" (exn-message e)))])
        (thunk)
        'accepted))
    (define-values (front back) (halves (fresh-net)))
    (for* ([c (in-list configs)]
           #:do [(match-define (list name make options _ _) c)
                 (match-define (list (app param-group-hyperparameters held))
                   (optimizer-param-groups (apply-keywords make options front)))]
           [(keyword value)
            (in-dict '((#:eps . -1.0) (#:eps . +nan.0) (#:eps . 0.0) (#:beta1 . -1.0)
                       (#:beta2 . 2.0) (#:nesterov? . #t) (#:momentum . 0.0) (#:lr . 0.0)
                       (#:alpha . 2.0) (#:weight-decay . 0.0)))]
           #:when (hash-has-key? held (~> keyword keyword->string string->symbol)))
      (define group (apply-keywords param-group (list (cons keyword value)) back))
      (define opt (apply-keywords make options front))
      (define built (verdict (lambda ()
                               (apply-keywords make options (list (param-group front) group)))))
      (define joined (verdict (lambda () (add-param-group! opt group))))
      (check-equal? joined built (format "~a: ~a ~a" name keyword value))
      (check-equal? (param-group-count opt) (if (eq? joined 'accepted) 2 1)))
    (define opt (rmsprop front))
    (check-exn (refused-with "a parameter group's eps is negative")
               (lambda () (add-param-group! opt (param-group back #:eps -1.0)))))

  (test-case "A5: an optimizer without groups of this library's, and a group that is none"
    (define ps (parameters (Linear 2 1)))
    (check-exn (refused-with "lr-optimizer/c")
               (lambda () (add-param-group! (plain-sgd ps 0.1) (param-group '()))))
    (check-exn (refused-with "param-group?")
               (lambda () (add-param-group! (sgd ps #:lr 0.1) (parameters (Linear 2 1))))))

  (test-case "A2: a schedule that cannot take a group raises, naming itself, and stays as it was"
    (define joined "a parameter group joined the optimizer after the schedule was built")
    (define no-cycle "a parameter group has no cycle\n  groups: '(1)")
    (for ([c (in-list
              `(("lambda-lr" ,joined ,lambda-of)
                ("cosine-annealing-warm-restarts" ,joined ,restarts-of)
                ("one-cycle-lr" ,no-cycle ,cycle-of)
                ("cosine-annealing-lr" ,joined ,(lambda (o) (cosine-annealing-lr o #:t-max 2)))
                ("sequential-lr" ,joined ,(sequential 3 exponential-of step-of))
                ("sequential-lr" ,joined ,(sequential 3 step-of restarts-of))
                ("sequential-lr" ,no-cycle ,(sequential 3 step-of cycle-of))))])
      (match-define (list who why make) c)
      (define-values (_net opt schedule) (schedule-then-join make 2))
      (define rates (rates-of opt))
      (define state (scheduler-state-dict schedule))
      (define named (regexp (string-append "^" who ": " (regexp-quote why))))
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
    (define-values (_net opt early) (schedule-then-join lambda-of 2))
    (define late (lambda-of opt))
    (step! late)
    (check-equal? (rates-of opt) '(0.5 0.25))
    (check-exn #rx"^lambda-lr: " (lambda () (step! early))))

  (test-case "A2: scheduler-rate has a joined group's rate from the next step!"
    (define-values (_net _opt schedule) (schedule-then-join exponential-of 2))
    (check-exn (contract-violation? (blamed "add-param-group-test") #rx"^scheduler-rate: ")
               (lambda () (scheduler-rate schedule #:group 1)))
    (step! schedule)
    (check-equal? (scheduler-rate schedule #:group 1) 0.25))

  (define (resume source rebuild make after)
    (define-values (_net opt schedule) (source make 2))
    (for ([_ (in-range after)]) (step! schedule))
    (define-values (_twin-net twin-opt twin) (rebuild make))
    (define saved (scheduler-state-dict schedule))
    (load-scheduler-state! twin saved)
    (for ([rate (in-list (rates-of opt))] [i (in-naturals)])
      (set-learning-rate! twin-opt rate #:group i))
    (check-equal? (scheduler-state-dict twin) saved)
    (values opt schedule twin-opt twin))

  (define (check-resumes source rebuild make after)
    (define-values (opt schedule twin-opt twin) (resume source rebuild make after))
    (for ([_ (in-range 4)])
      (step! schedule)
      (step! twin)
      (check-equal? (rates-of twin-opt) (rates-of opt))
      (check-equal? (hash-ref (scheduler-state-dict twin) "_last_lr")
                    (hash-ref (scheduler-state-dict schedule) "_last_lr")))
    (check-equal? (scheduler-step-count twin) (scheduler-step-count schedule)))

  (test-case "A4: a schedule's state resumes, its groups joined or declared"
    (for* ([make (in-list (list step-of exponential-of cosine-of
                                (sequential 1 exponential-of step-of)
                                (chained step-of exponential-of)))]
           [source (in-list (list schedule-then-join schedule-together))]
           [rebuild (in-list (list schedule-then-join schedule-together))]
           [after (in-range 2)])
      (check-resumes source rebuild make after)))

  (test-case "A4: a warm restart resumes once its state has every group's rate"
    (for ([rebuild (in-list (list schedule-then-join schedule-together))])
      (check-resumes schedule-together rebuild restarts-of 0)))

  (test-case "A4: a state that lacks a group loads, and the step that reads the group raises"
    (define (cosine-to-2 o) (cosine-annealing-lr o #:t-max 2))
    (for ([c (in-list
              `(("lambda-lr" ,lambda-of ,schedule-then-join ,schedule-together)
                ("lambda-lr" ,lambda-of ,schedule-together ,schedule-then-join)
                ("cosine-annealing-warm-restarts" ,restarts-of ,schedule-then-join
                                                  ,schedule-together)
                ("cosine-annealing-lr" ,cosine-to-2 ,schedule-then-join ,schedule-together)
                ("sequential-lr" ,(sequential 3 exponential-of step-of) ,schedule-then-join
                                 ,schedule-together)))])
      (match-define (list who make source rebuild) c)
      (define-values (opt _schedule twin-opt twin) (resume source rebuild make 0))
      (define state (scheduler-state-dict twin))
      (check-exn (regexp (string-append "^" who ": .*joined")) (lambda () (step! twin)) who)
      (check-equal? (rates-of twin-opt) (rates-of opt) who)
      (check-equal? (scheduler-state-dict twin) state who)))

  (test-case "A4: a state with no rates, or more than the optimizer has groups, is refused"
    (define (alone make)
      (define opt (~> (Linear 2 1) parameters (sgd #:lr 1.0)))
      (values opt (make opt)))
    (define (check-refused rx make state)
      (define-values (opt schedule) (alone make))
      (define before (scheduler-state-dict schedule))
      (define rates (rates-of opt))
      (check-exn rx (lambda () (load-scheduler-state! schedule state)))
      (check-equal? (scheduler-state-dict schedule) before)
      (check-equal? (rates-of opt) rates))
    (for ([make (in-list (list step-of exponential-of cosine-of lambda-of restarts-of cycle-of))])
      (define-values (_opt schedule) (alone make))
      (define fits (scheduler-state-dict schedule))
      (for* ([key (in-list '("base_lrs" "_last_lr"))]
             [rates (in-list '(() (1.0 0.5)))])
        (check-refused (regexp (string-append key " has " (number->string (length rates))))
                       make (hash-set fits key rates))))
    (define make (chained step-of exponential-of))
    (define-values (_net _opt chain) (schedule-together make))
    (check-refused #rx"_schedulers\\[1\\].*base_lrs has 2" make (scheduler-state-dict chain)))

  (test-case "A2: a later one-cycle gives a joined group the cycle an earlier one reads"
    (define-values (_net opt early) (schedule-then-join cycle-of))
    (void (cycle-of opt))
    (define-values (_twin-net twin-opt twin) (schedule-together cycle-of))
    (for ([_ (in-range 12)])
      (step! early)
      (step! twin)
      (check-equal? (rates-of opt) (rates-of twin-opt))))

  (define (check-no-cycle opt schedule)
    (define rates (rates-of opt))
    (check-exn #rx"^one-cycle-lr: a parameter group has no cycle\n  groups: '\\(1\\)$"
               (lambda () (step! schedule)))
    (check-equal? (rates-of opt) rates))

  (test-case "A4: a one-cycle's state loads, and the step raises for a group without a cycle"
    (define-values (_opt _schedule twin-opt twin)
      (resume schedule-together schedule-then-join cycle-of 0))
    (define state (scheduler-state-dict twin))
    (check-no-cycle twin-opt twin)
    (check-equal? (scheduler-state-dict twin) state))

  (test-case "A2: a declared group loaded without its cycle raises while another has one"
    (define-values (net opt schedule) (schedule-together cycle-of 2))
    (define (without-bounds h) (~> h (hash-remove "max_lr") (hash-remove "min_lr")))
    (load-optimizer-state! opt net
                           (hash-update (optimizer-state-dict opt net) "param_groups"
                                        (lambda (gs) (list-update gs 1 without-bounds))))
    (check-no-cycle opt schedule))

  (test-case "A2: a group without a cycle raises when another has one, or it joined since"
    (define-values (net opt _early) (schedule-then-join cycle-of))
    (define-values (twin-net twin-opt twin) (schedule-together cycle-of))
    (load-optimizer-state! twin-opt twin-net (optimizer-state-dict opt net))
    (check-no-cycle twin-opt twin)
    (define-values (old-net old-opt old) (schedule-then-join cycle-of))
    (load-without! old-opt old-net "initial_lr" "max_lr" "min_lr")
    (check-no-cycle old-opt old))

  (test-case "A2: a schedule built since records the rates a sequence of earlier ones needs"
    (define-values (_net opt early) (schedule-then-join step-and-exponential))
    (void (exponential-of opt))
    (define schedule (sequential-lr opt early #:milestones '(3)))
    (check-equal? (rates-of opt) '(1.0 0.5))
    (for ([_ (in-range 2)]) (step! schedule))
    (check-equal? (rates-of opt) '(0.5 0.25))
    (check-exn #rx"^sequential-lr: .*joined" (lambda () (step! schedule))))

  (test-case "A2: after a load without initial_lr, a sequence needs a schedule of every group"
    (define-values (net opt schedules) (schedule-together step-and-exponential))
    (load-without! opt net "initial_lr")
    (define schedule (sequential-lr opt schedules #:milestones '(3)))
    (for ([_ (in-range 2)]) (step! schedule))
    (check-equal? (rates-of opt) '(0.5 0.25))
    (define-values (joined-net joined-opt early) (schedule-then-join step-and-exponential))
    (load-without! joined-opt joined-net "initial_lr")
    (for ([early-schedule (in-list early)] [schedule (in-list schedules)])
      (load-scheduler-state! early-schedule (scheduler-state-dict schedule)))
    (check-exn #rx"^sequential-lr: .*joined"
               (lambda () (sequential-lr joined-opt early #:milestones '(3))))
    (define (sequenced schedules-of milestones)
      (define-values (net opt early) (schedule-then-join step-of))
      (define late (exponential-of opt))
      (load-without! opt net "initial_lr")
      (define schedule (sequential-lr opt (schedules-of early late) #:milestones milestones))
      (for ([_ (in-range 2)]) (step! schedule))
      (rates-of opt))
    (check-equal? (sequenced list '(3)) '(0.5 0.25))
    (check-equal? (sequenced (lambda schedules (list (chained-scheduler schedules))) '())
                  '(0.0625 0.03125)))

  (test-case "a break during a join arrives once the group is in"
    (define real (unbox site-cas))
    (define joining (current-thread))
    (for ([nth (in-range 3)])
      (define net (fresh-net))
      (define-values (front back) (halves net))
      (define opt (adam front))
      (define schedule (step-of opt))
      (define updates 0)
      (define (breaking site target old new)
        (begin0 (real site target old new)
                (when (eq? (current-thread) joining)
                  (when (= updates nth) (break-thread joining))
                  (set! updates (add1 updates)))))
      (check-exn exn:break?
                 (lambda ()
                   (set-box! site-cas breaking)
                   (with-cleanup (add-param-group! opt (param-group back #:lr 0.5))
                     #:finally (set-box! site-cas real))))
      (check-equal? updates 3)
      (check-equal? (group-params opt) (list front back))
      (check-exn (refused-with "already in") (lambda () (add-param-group! opt (param-group back))))
      (steps! opt net 1)
      (step! schedule)
      (check-equal? (length (hash-ref (optimizer-state-dict opt net) "param_groups")) 2)))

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
