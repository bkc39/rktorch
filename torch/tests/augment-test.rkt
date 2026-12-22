#lang racket/base

(module+ test
  (require rackunit
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list flatten make-list)
           (only-in racket/math nan?)
           (only-in racket/match match-define)
           (only-in threading ~>)
           (only-in "../foreign/raw/device-queries.rkt" allocator-reading)
           (only-in "../foreign/raw/device.rkt" tr-cuda-is-available/raw)
           (only-in "../main.rkt"
                    * + - < cuda-available? cuda-device cuda-memory-stats
                    cuda-reset-peak-stats! current-generator device dtype flip
                    make-generator mps-available? mps-device narrow
                    native-memory-limit native-memory-use numel rand
                    reclaim-native-memory! reshape select shape stack tensor
                    tensor->list to to-dtype where zeros-like)
           (only-in "../vision/augment.rkt"
                    adjust-brightness adjust-contrast adjust-hue
                    adjust-saturation crop-view crop-view? multi-crop
                    random-affine-crop random-color-jitter random-grayscale
                    random-solarize resized-crop rgb->grayscale solarize)
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/op-calls.rkt" op-calls-of)
           (only-in "private/within.rkt" bounded-test))

  (define mps-devices
    (if (mps-available?) (list (mps-device)) '()))

  (define accelerators
    (append (if (cuda-available?) (list (cuda-device)) '()) mps-devices))

  (define devices (cons 'cpu accelerators))

  (define (values-of t)
    (tensor->list (to t 'cpu)))

  (define (same? a b)
    (and (equal? (shape a) (shape b))
         (equal? (values-of a) (values-of b))))

  (define (close? a b tolerance)
    (and (equal? (shape a) (shape b))
         (for/and ([u (in-list (flatten (values-of a)))]
                   [v (in-list (flatten (values-of b)))])
           (~> (- u v) abs (<= tolerance)))))

  (define (largest-difference a b)
    (for/fold ([largest 0.0])
              ([u (in-list (flatten (values-of a)))]
               [v (in-list (flatten (values-of b)))])
      (max largest (abs (- u v)))))

  (define (images n on #:side [side 12])
    (to (rand n 3 side side) on))

  (define (bytes-images n on #:side [side 32])
    (~> (rand n 3 side side) (* 255) (to-dtype 'uint8) (to on)))

  (define (dino-global #:solarize-p [solarize-p 0.0])
    (crop-view #:size 32 #:scale '(0.4 1.0) #:solarize-p solarize-p
               #:mean '(0.4914 0.4822 0.4465) #:std '(0.2470 0.2435 0.2616)))

  (define (dino-local)
    (crop-view #:size 16 #:scale '(0.05 0.4)
               #:mean '(0.4914 0.4822 0.4465) #:std '(0.2470 0.2435 0.2616)))

  (define (dino-crop x g)
    (multi-crop x
                (list (dino-global) (dino-global #:solarize-p 0.2))
                (make-list 6 (dino-local))
                #:generator g))

  (define (batch-size x)
    (match-define (cons n _) (shape x))
    n)

  (define (boxes-for x [box '(1.0 2.0 7.5 6.0)])
    (~> (batch-size x) (make-list box) tensor (to (device x))))

  (define (factors-for x lo hi)
    (+ lo (* (- hi lo) (rand (batch-size x) #:device (device x)))))

  (define (flips-for x)
    (< (rand (batch-size x) #:device (device x)) 0.5))

  (define ((staged op setup) x g)
    (define args (setup x))
    (lambda () (apply op x args)))

  (define ((plain op) x g)
    (lambda () (op x g)))

  (define cases
    (list
     (list "resized-crop" 'float
           (staged (lambda (x boxes flips) (resized-crop x boxes 8 #:flip flips))
                   (lambda (x) (list (boxes-for x) (flips-for x)))))
     (list "adjust-brightness" 'float
           (staged adjust-brightness (lambda (x) (list (factors-for x 0.5 1.5)))))
     (list "adjust-contrast" 'float
           (staged adjust-contrast (lambda (x) (list (factors-for x 0.5 1.5)))))
     (list "adjust-saturation" 'float
           (staged adjust-saturation (lambda (x) (list (factors-for x 0.5 1.5)))))
     (list "adjust-hue" 'float
           (staged adjust-hue (lambda (x) (list (factors-for x -0.3 0.3)))))
     (list "rgb->grayscale" 'float
           (plain (lambda (x g) (rgb->grayscale x #:channels 3))))
     (list "solarize" 'float
           (staged solarize (lambda (x) (list (factors-for x 0.3 0.7)))))
     (list "random-affine-crop" 'float
           (plain (lambda (x g) (random-affine-crop x 8 #:flip-p 0.5 #:generator g))))
     (list "random-color-jitter" 'float
           (plain (lambda (x g)
                    (random-color-jitter x #:brightness 0.4 #:contrast 0.4
                                         #:saturation 0.2 #:hue 0.1 #:p 0.8
                                         #:generator g))))
     (list "random-grayscale" 'float
           (plain (lambda (x g) (random-grayscale x #:p 0.2 #:generator g))))
     (list "random-solarize" 'float
           (plain (lambda (x g) (random-solarize x 0.5 #:p 0.2 #:generator g))))
     (list "crop-view global" 'uint8
           (plain (lambda (x g) ((dino-global #:solarize-p 0.2) x #:generator g))))
     (list "crop-view local" 'uint8
           (plain (lambda (x g) ((dino-local) x #:generator g))))
     (list "multi-crop 2+6" 'uint8
           (plain (lambda (x g)
                    (define-values (big small) (dino-crop x g))
                    (list big small))))))

  (define golden-op-calls
    (hash "resized-crop" 87
          "adjust-brightness" 16
          "adjust-contrast" 55
          "adjust-saturation" 52
          "adjust-hue" 297
          "rgb->grayscale" 28
          "solarize" 23
          "random-affine-crop" 136
          "random-color-jitter" 470
          "random-grayscale" 45
          "random-solarize" 39
          "crop-view global" 700
          "crop-view local" 667
          "multi-crop 2+6" 5381))

  (define (input kind n on)
    (if (eq? kind 'uint8) (bytes-images n on) (images n on)))

  (define (op-calls kind run n on)
    (define once (run (input kind n on) (make-generator 1 #:device on)))
    (once)
    (op-calls-of once))

  (bounded-test "A1: every op makes as many native calls at 128 images as at 2"
    (for* ([on (in-list devices)]
           [c (in-list cases)])
      (match-define (list name kind run) c)
      (define small (op-calls kind run 2 on))
      (define large (op-calls kind run 128 on))
      (check-equal? large small (format "~a [~a]: ~a at 2, ~a at 128"
                                        name on small large))
      (check-true (<= small (hash-ref golden-op-calls name))
                  (format "~a [~a]: ~a calls" name on small))))

  (define ((crossing reading samples) dev)
    (set-box! samples (add1 (unbox samples)))
    (tr-cuda-is-available/raw)
    (reading dev))

  (define (sampled-op-calls kind run n on)
    (define samples (box 0))
    (define calls
      (parameterize ([allocator-reading (crossing (allocator-reading) samples)])
        (define once (run (input kind n on) (make-generator 1 #:device on)))
        (once)
        (set-box! samples 0)
        (op-calls-of once)))
    (values calls (unbox samples)))

  (bounded-test "A1: the backstop's allocator samples are not the op's native calls"
    (match-define (list _ kind run) (assoc "multi-crop 2+6" cases))
    (parameterize ([native-memory-limit (* 8 1024 1024)])
      (for ([on (in-list devices)])
        (define-values (small small-samples) (sampled-op-calls kind run 2 on))
        (define-values (large large-samples) (sampled-op-calls kind run 8 on))
        (check-true (> small-samples 0) (format "[~a]: no samples at 2" on))
        (define scales? (> large-samples small-samples))
        (define scaling (format "[~a]: ~a samples at 2, ~a at 8"
                                on small-samples large-samples))
        (cond
          [(not (member on mps-devices)) (check-true scales? scaling)]
          [scales? (fail (format "#498 looks fixed (~a): make this an ordinary check" scaling))]
          [else (printf "known failure (#498), skipped: ~a\n" scaling)])
        (check-equal? large small (format "[~a]: ~a at 2, ~a at 8"
                                          on small large)))))

  (define (draws-after run n on)
    (define g (make-generator 9 #:device on))
    (run (images n on) g)
    (values-of (rand 1 #:device on #:generator g)))

  (define (draws-of k n on)
    (define g (make-generator 9 #:device on))
    (for ([_ (in-range k)])
      (rand n #:device on #:generator g))
    (values-of (rand 1 #:device on #:generator g)))

  (define draw-table
    (list
     (list "random-affine-crop flip-p 0" 4
           (lambda (x g) (random-affine-crop x 8 #:generator g)))
     (list "random-affine-crop flip-p 0.5" 5
           (lambda (x g) (random-affine-crop x 8 #:flip-p 0.5 #:generator g)))
     (list "random-color-jitter" 5
           (lambda (x g) (random-color-jitter x #:brightness 0.4 #:p 0.8
                                              #:generator g)))
     (list "random-color-jitter p 0" 0
           (lambda (x g) (random-color-jitter x #:brightness 0.4 #:p 0
                                              #:generator g)))
     (list "random-grayscale" 1
           (lambda (x g) (random-grayscale x #:generator g)))
     (list "random-grayscale p 0" 0
           (lambda (x g) (random-grayscale x #:p 0 #:generator g)))
     (list "random-solarize" 1
           (lambda (x g) (random-solarize x 0.5 #:generator g)))
     (list "random-solarize p 0" 0
           (lambda (x g) (random-solarize x 0.5 #:p 0 #:generator g)))
     (list "crop-view default" 11
           (lambda (x g) ((crop-view #:size 8) x #:generator g)))
     (list "crop-view without colour" 5
           (lambda (x g) ((crop-view #:size 8 #:jitter-p 0 #:gray-p 0) x
                                                                       #:generator g)))
     (list "crop-view solarized" 12
           (lambda (x g) ((crop-view #:size 8 #:solarize-p 0.2) x #:generator g)))
     (list "multi-crop 1+2" 33
           (lambda (x g)
             (multi-crop x (list (crop-view #:size 8))
                         (list (crop-view #:size 4) (crop-view #:size 4))
                         #:generator g)))))

  (bounded-test "A2: each op advances its generator by the draw table's count"
    (for* ([on (in-list devices)]
           [c (in-list draw-table)])
      (match-define (list name k run) c)
      (check-equal? (draws-after run 5 on) (draws-of k 5 on)
                    (format "~a [~a]" name on))))

  (bounded-test "A3: a seed replays an op bitwise and another seed changes it"
    (for* ([on (in-list devices)]
           [c (in-list (list-tail cases 7))])
      (match-define (list name kind run) c)
      (define x (input kind 6 on))
      (define (with-seed s) ((run x (make-generator s #:device on))))
      (define (flat-out v) (if (list? v) (map values-of v) (values-of v)))
      (check-equal? (flat-out (with-seed 0)) (flat-out (with-seed 0))
                    (format "~a [~a]" name on))
      (check-not-equal? (flat-out (with-seed 0)) (flat-out (with-seed 1))
                        (format "~a [~a]" name on))))

  (define (uniform-from g n on lo hi)
    (+ lo (* (- hi lo) (rand n #:device on #:generator g))))

  (bounded-test "A4: a random op at p 0 is the identity and at p 1 the functional op"
    (for ([on (in-list devices)])
      (define x (images 5 on))
      (define (g) (make-generator 3 #:device on))
      (check-true (same? (random-grayscale x #:p 0 #:generator (g)) x))
      (check-true (same? (random-solarize x 0.5 #:p 0 #:generator (g)) x))
      (check-true (same? (random-color-jitter x #:brightness 0.4 #:hue 0.1 #:p 0
                                              #:generator (g))
                         x))
      (check-true (same? (random-grayscale x #:p 1 #:generator (g))
                         (rgb->grayscale x #:channels 3)))
      (check-true (same? (random-solarize x 0.5 #:p 1 #:generator (g))
                         (solarize x 0.5)))
      (define twin (g))
      (rand 5 #:device on #:generator twin)
      (define fb (uniform-from twin 5 on 0.6 1.4))
      (define fc (uniform-from twin 5 on 0.7 1.3))
      (define fs (uniform-from twin 5 on 0.8 1.2))
      (define fh (uniform-from twin 5 on -0.1 0.1))
      (check-true
       (same? (random-color-jitter x #:brightness 0.4 #:contrast 0.3
                                   #:saturation 0.2 #:hue 0.1 #:p 1
                                   #:generator (g))
              (adjust-hue (adjust-saturation (adjust-contrast
                                              (adjust-brightness x fb) fc)
                                             fs)
                          fh))
       (format "jitter [~a]" on))
      (check-true (close? (random-affine-crop x 12 #:scale '(1 1) #:ratio '(1 1)
                                              #:generator (g))
                          x 1e-6)
                  (format "affine crop [~a]" on))))

  (bounded-test "A4: the functional ops at their neutral and extreme parameters"
    (for ([on (in-list devices)])
      (define x (images 4 on))
      (check-true (same? (adjust-brightness x 1) x))
      (check-true (same? (adjust-contrast x 1) x))
      (check-true (same? (adjust-saturation x 1) x))
      (check-true (same? (solarize x 1.01) x))
      (check-true (same? (solarize x 0) (- 1 x)))))

  (define (per-image op x factors)
    (stack (for/list ([i (in-naturals)] [f (in-list factors)])
             (~> (list (select x 0 i)) (stack 0) (op f) (select 0 0)))
           0))

  (bounded-test "A5: a factor per image equals the images adjusted one at a time"
    (for ([on (in-list devices)])
      (define x (images 4 on))
      (for ([op (in-list (list adjust-brightness adjust-contrast adjust-saturation
                               adjust-hue solarize))]
            [factors (in-list '((0.5 1.0 1.3 2.0) (0.2 1.0 1.5 0.7)
                                (0.0 0.6 1.0 1.8) (-0.4 0.0 0.2 0.45)
                                (0.1 0.5 0.9 0.3)))])
        (define column (to (tensor factors) on))
        (define batched (op x column))
        (define one-at-a-time (per-image op x factors))
        (check-true (if (and (eq? op adjust-contrast) (memq on mps-devices))
                        (close? batched one-at-a-time 1e-6)
                        (same? batched one-at-a-time))
                    (format "~a [~a]: largest difference ~a"
                            (object-name op) on (largest-difference batched one-at-a-time))))))

  (bounded-test "A6: hue by h then -h, and 0.5 twice, returns the image"
    (for ([on (in-list devices)])
      (define x (images 4 on))
      (for ([h (in-list '(0.1 -0.3 0.45))])
        (check-true (close? (adjust-hue (adjust-hue x h) (- h)) x 1e-5)
                    (format "~a [~a]" h on)))
      (check-true (close? (adjust-hue (adjust-hue x 0.5) 0.5) x 1e-5))))

  (define (pixel-pairs n)
    (tensor (make-list n '(((0.2 0.8)) ((0.2 0.8)) ((0.2 0.8))))))

  (bounded-test "A4: a contrast strength above 1 never reverses two pixels' order"
    (for ([on (in-list devices)])
      (define out (random-color-jitter (to (pixel-pairs 256) on) #:contrast 1.5 #:p 1
                                       #:generator (make-generator 6 #:device on)))
      (check-true (for/and ([dark (in-list (flatten (values-of (narrow out 3 0 1))))]
                            [light (in-list (flatten (values-of (narrow out 3 1 1))))])
                    (<= dark light))
                  (format "~a" on))))

  (bounded-test "A6: a hue factor tensor below -1 turns by its fractional part"
    (for ([on (in-list devices)])
      (define x (images 4 on))
      (check-true (close? (adjust-hue x (to (tensor '(-1.2 -1.2 -1.2 -1.2)) on))
                          (adjust-hue x -0.2)
                          1e-5)
                  (format "~a" on))))

  (bounded-test "A6: hue turns a NaN pixel NaN in every channel and leaves its neighbour alone"
    (for ([on (in-list devices)])
      (define x (~> '(+nan.0 0.2 0.3 0.5 0.4 +nan.0 0.6 0.25 0.7 0.8 +nan.0 0.75)
                    tensor (reshape 1 3 1 4) (to on)))
      (define clean (narrow x 3 3 1))
      (for ([h (in-list '(0.0 0.1))])
        (define out (adjust-hue x h))
        (check-true (andmap nan? (flatten (values-of (narrow out 3 0 3)))) (format "~a [~a]" h on))
        (check-true (close? (narrow out 3 3 1) (adjust-hue clean h) 1e-6) (format "~a [~a]" h on)))
      (check-true (close? (narrow (adjust-hue x 0.0) 3 3 1) clean 1e-6) (format "~a" on))))

  (define (index-image rows cols)
    (define (grid value)
      (for/list ([i (in-range rows)])
        (for/list ([j (in-range cols)])
          (exact->inexact (value i j)))))
    (tensor (list (list (grid (lambda (i j) j))
                        (grid (lambda (i j) i))
                        (grid (lambda (i j) 0))))))

  (define (interior-steps out channel axis)
    (define across (- 5 axis))
    (~> (- (narrow out axis 1 7) (narrow out axis 0 7))
        (narrow 1 channel 1)
        (narrow axis 2 3)
        (narrow across 2 4)
        values-of
        flatten))

  (bounded-test "A4: random-affine-crop of a non-square image keeps the drawn area and ratio"
    (for ([on (in-list devices)])
      (define out (random-affine-crop (to (index-image 8 16) on) 8
                                      #:scale '(1/4 1/4) #:ratio '(2 2)
                                      #:generator (make-generator 5 #:device on)))
      (for ([column-step (in-list (interior-steps out 0 3))])
        (check-= column-step 1.0 1e-4 (format "8 columns over 8 samples [~a]" on)))
      (for ([row-step (in-list (interior-steps out 1 2))])
        (check-= row-step 0.5 1e-4 (format "4 rows over 8 samples [~a]" on)))))

  (bounded-test "A4: resized-crop mirrors the images #:flip marks; 'zeros pads outside"
    (for ([on (in-list devices)])
      (define x (images 6 on))
      (define boxes (boxes-for x))
      (define marks (flips-for x))
      (define plain (resized-crop x boxes 8))
      (check-true (close? (resized-crop x boxes 8 #:flip marks)
                          (where (reshape marks -1 1 1 1) (flip plain 3) plain)
                          1e-6)
                  (format "flip [~a]" on))
      (define outside (resized-crop x (boxes-for x '(20.0 20.0 4.0 4.0)) 4
                                    #:padding-mode 'zeros))
      (check-true (same? outside (zeros-like outside)) (format "zeros [~a]" on))))

  (bounded-test "A7: results stay on the input's device as float32"
    (for* ([on (in-list devices)]
           [c (in-list cases)])
      (match-define (list name kind run) c)
      (define x (input kind 3 on))
      (define out ((run x (make-generator 2 #:device on))))
      (for ([t (in-list (if (list? out) out (list out)))])
        (check-equal? (device t) (device x) name)
        (check-eq? (dtype t) 'float32 name))))

  (define blames-this-test (blames-caller? "augment-test"))

  (bounded-test "A8: malformed arguments are blamed on the caller"
    (define x (images 2 'cpu))
    (define u8 (bytes-images 2 'cpu))
    (check-true (crop-view? (dino-local)))
    (check-exn blames-this-test (lambda () (adjust-brightness u8 1.2)))
    (check-exn blames-this-test (lambda () (adjust-contrast u8 1.2)))
    (check-exn blames-this-test (lambda () (rgb->grayscale u8)))
    (check-exn blames-this-test
               (lambda () (random-color-jitter (rand 2 1 8 8) #:brightness 0.4)))
    (check-exn blames-this-test
               (lambda () (resized-crop x (tensor '((0.0 0.0 4.0) (0.0 0.0 4.0))) 4)))
    (check-exn blames-this-test
               (lambda () (adjust-saturation x (tensor '(1.0 1.0 1.0)))))
    (check-exn blames-this-test
               (lambda () (random-affine-crop x 4 #:scale '(0.9 0.1))))
    (check-exn blames-this-test
               (lambda () (random-color-jitter x #:hue 0.6)))
    (check-exn blames-this-test (lambda () (adjust-hue x 0.7)))
    (check-exn #rx"expected: per-sample-factor" (lambda () (adjust-hue x 0.7)))
    (check-exn #rx"expected: per-sample-factor" (lambda () (adjust-brightness x -0.1)))
    (check-exn #rx"expected: per-sample-mask-or-false"
               (lambda () (resized-crop x (boxes-for x) 4 #:flip 'yes)))
    (check-exn #rx"expected: rgb-float-image-batch" (lambda () (random-grayscale u8)))
    (check-exn blames-this-test
               (lambda () (multi-crop u8 (list (crop-view #:size 8)
                                               (crop-view #:size 6))
                                      '())))
    (check-exn blames-this-test
               (lambda () (multi-crop u8 (list (crop-view #:size 8))
                                      (list (crop-view #:size 4)
                                            (crop-view #:size '(4 6))))))
    (check-exn blames-this-test (lambda () (multi-crop (rand 3 8 8) (list (dino-local)) '())))
    (check-exn blames-this-test (lambda () (crop-view #:size 0)))
    (check-exn blames-this-test (lambda () (adjust-brightness x -0.1)))
    (check-exn blames-this-test (lambda () (adjust-contrast x -0.1)))
    (check-exn blames-this-test (lambda () (adjust-saturation x -0.1)))
    (check-exn (blames-caller? "caller")
               (lambda () ((dino-local) (rand 3 8 8))))
    (for ([on (in-list accelerators)])
      (define there (images 2 on))
      (check-exn blames-this-test
                 (lambda () (random-grayscale there #:generator (make-generator 1))))
      (check-exn blames-this-test
                 (lambda () (random-solarize x 0.5 #:generator (make-generator 1 #:device on))))
      (check-exn blames-this-test
                 (lambda () (resized-crop there (boxes-for x) 4)))
      (check-exn blames-this-test
                 (lambda () (adjust-brightness there (tensor '(1.0 1.0)))))
      (check-exn blames-this-test
                 (lambda () (multi-crop (to u8 on) (list (dino-local)) '()
                                        #:generator (make-generator 1))))
      (check-exn (blames-caller? "caller")
                 (lambda () ((dino-local) (to u8 on) #:generator (make-generator 1))))
      (parameterize ([current-generator (make-generator 1)])
        (check-exn blames-this-test (lambda () (random-affine-crop there 4)))
        (check-exn blames-this-test (lambda () (random-color-jitter there)))
        (check-exn blames-this-test (lambda () (random-grayscale there)))
        (check-exn blames-this-test (lambda () (random-solarize there 0.5)))
        (check-exn blames-this-test
                   (lambda () (multi-crop (to u8 on) (list (dino-local)) '())))
        (check-exn (blames-caller? "caller") (lambda () ((dino-local) (to u8 on)))))))

  (define (bytes-on on)
    (for/sum ([(place bytes) (in-dict (native-memory-use))]
              #:when (equal? place on))
      bytes))

  (define (peak-above on thunk)
    (define (stat key) (dict-ref (cuda-memory-stats on) key))
    (reclaim-native-memory!)
    (define before (stat 'allocated))
    (cuda-reset-peak-stats! on)
    (define out (parameterize ([native-memory-limit (+ before (expt 2 20))]) (thunk)))
    (- (stat 'peak-allocated) before (* 4 (numel out))))

  (bounded-test "A9: multi-crop leaves no native memory behind"
    (for ([on (in-list devices)])
      (define x (bytes-images 256 on))
      (dino-crop x (make-generator 4 #:device on))
      (reclaim-native-memory!)
      (define before (bytes-on (device x)))
      (dino-crop x (make-generator 4 #:device on))
      (reclaim-native-memory!)
      (check-equal? (bytes-on (device x)) before (format "~a" on))))

  (when (cuda-available?)
    (bounded-test "A9: multi-crop runs its views in turn"
      (define on (cuda-device))
      (define x (bytes-images 256 on))
      (define (seeded) (make-generator 4 #:device on))
      (dino-crop x (seeded))
      (define (over-budget name views)
        (define group
          (peak-above on (lambda ()
                           (define-values (out _) (multi-crop x views '() #:generator (seeded)))
                           out)))
        (define one
          (for/fold ([most 0]) ([view (in-list views)])
            (max most (peak-above on (lambda () (view x #:generator (seeded)))))))
        (and (> group (+ one (expt 2 20)))
             (format "~a: ~a bytes above their output, the largest view ~a"
                     name group one)))
      (check-equal?
       (filter values
               (list (over-budget "globals" (list (dino-global) (dino-global #:solarize-p 0.2)))
                     (over-budget "locals" (make-list 6 (dino-local)))))
       '()))))
