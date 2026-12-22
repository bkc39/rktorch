#lang racket/base

(module+ test
  (require (only-in racket/contract/base contract-name value-contract)
           (only-in racket/list append-map filter-map take)
           (only-in racket/match == match match* match-define match-lambda)
           (only-in racket/path path-has-extension?)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-suffix?)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "private/layer-keys.rkt"
                    constructor-signature exported-procedures keys keys-call keys-module
                    layer-keys recorded-keys recorded-signatures)
           (only-in "private/record-layer-keys.rkt" recorded-cases recorded-constructors))

  (define element-tolerance 1e-6)

  (define (sum-tolerance-of-elements-within-tolerance shape)
    (* element-tolerance (apply * shape)))

  (define (tensor-kind entry) (take entry 3))

  (define (check-seeded-values rebuilt recorded)
    (match* (rebuilt recorded)
      [((list name shape _ first-values sum last-values)
        (list _ _ _ recorded-first-values (? flonum? recorded-sum) recorded-last-values))
       (check-within first-values recorded-first-values element-tolerance name)
       (check-within last-values recorded-last-values element-tolerance name)
       (check-within sum recorded-sum (sum-tolerance-of-elements-within-tolerance shape) name)]
      [(_ _) (check-equal? rebuilt recorded)]))

  (define recorded (recorded-keys))
  (define signatures (recorded-signatures))

  (for ([k (in-list recorded)])
    (match-define (keys module call next-draw hparams descendants parameters state) k)
    (test-case (format "L1: ~a ~s" module call)
      (match-define (keys _ _ rebuilt-next-draw rebuilt-hparams rebuilt-descendants
                          rebuilt-parameters rebuilt-state)
        (layer-keys module call))
      (check-equal? rebuilt-hparams hparams "hparams")
      (check-equal? rebuilt-descendants descendants "descendants")
      (check-equal? rebuilt-parameters parameters "parameters")
      (check-equal? (map tensor-kind rebuilt-state) (map tensor-kind state) "state")
      (for-each check-seeded-values rebuilt-state state)
      (check-within rebuilt-next-draw next-draw element-tolerance
                    "the generator's next draw")))

  (for ([signature (in-list signatures)])
    (match-define (list 'constructor module name _ ...) signature)
    (test-case (format "L1: the arity and keywords of ~a's ~a" module name)
      (check-equal? (constructor-signature module name) signature)))

  (test-case "L1: the file holds the recorder's cases and their constructors"
    (check-equal? (for/list ([k (in-list recorded)]) (list (keys-module k) (keys-call k)))
                  recorded-cases)
    (check-equal? (for/list ([signature (in-list signatures)])
                    (match-define (list 'constructor module name _ ...) signature)
                    (list module name))
                  recorded-constructors))

  (define-runtime-path vision-dir "../vision")
  (define-runtime-path chapters-dir "../scribblings/examples")

  (define (modules-in dir collection)
    (for/list ([file (in-list (directory-list dir))] #:when (path-has-extension? file #".rkt"))
      (~>> (path-replace-extension file #"") (format "~a/~a" collection) string->symbol)))

  (define library-modules (cons 'torch/nn (modules-in vision-dir "torch/vision")))
  (define chapter-modules (modules-in chapters-dir "torch/scribblings/examples"))

  (define predicates-of-no-layer
    '(Buffer? Parameter? Children? Parameters? adam? adamw? rmsprop? sgd? param-group?
      scheduler? grad-scaler? ema? metric? schedule? crop-view? image-folder?))

  (define procedures-on-a-given-layer
    '(ema-average eval! train! set-mode! layer-copy layer-rebuild))

  (define chapter-procedures-constructing-no-layer
    '(activations asr-loader augment-batch classify collate-digits decode dino-curves dino-views
      encoded-digits epoch-result epoch-result-accuracy epoch-result-loss
      epoch-result-seconds epoch-result-workers epoch-result? evaluate finetune first-batch
      first-labels fit-dino generate gram-matrix greedy-decode head-parameters
      hybrid-batch-loss jitter jitter-draws load-excerpt load-image load-train load-val
      mel-frames pgm-decode pgm-encode photos->batch pick-device run-example sample
      set-frozen! split-pairs style-transfer test-accuracy token-error-rate top-k
      train-batch train-cifar10 train-dcgan train-dino train-excerpt train-fashion-mnist
      train-librispeech train-mnist train-novel train-pairs train-phase train-step
      train-translator train-vae train-workers transcribe translate utterance-features
      vae-loss validation-accuracy warmup-steps))

  (define (ends-as-predicate? name)
    (string-suffix? (symbol->string name) "?"))

  (define (promised-predicate v)
    (match (contract-name (value-contract v))
      [(or `(->i ,_ ... (,_ ,(? symbol? name)))
           `(,(or '-> '->*) ,_ ... ,(? symbol? name)))
       #:when (ends-as-predicate? name)
       name]
      [_ #f]))

  (define (constructor-name? name)
    (and (~> name symbol->string (string-ref 0) char-upper-case?)
         (not (ends-as-predicate? name))))

  (define (promises-layer? name v exports)
    (cond
      [(value-contract v)
       (define predicate (promised-predicate v))
       (or (eq? predicate 'layer?) (hash-has-key? exports predicate))]
      [else (constructor-name? name)]))

  (define (exports-promising-layers module)
    (define exports (exported-procedures module))
    (for/hasheq ([(name v) (in-hash exports)]
                 #:when (promises-layer? name v exports))
      (values name (and (value-contract v) (promised-predicate v)))))

  (define promising (map exports-promising-layers library-modules))
  (define chapter-procedures
    (for/list ([module (in-list chapter-modules)]) (hash-keys (exported-procedures module))))

  (define (check-every-layer-has-a-case module layers)
    (test-case (format "L1: the layer constructors ~a exports are the ones with cases" module)
      (check-equal? (sort layers symbol<?)
                    (sort (filter-map (match-lambda
                                        [(list (== module) name) name]
                                        [_ #f])
                                      recorded-constructors)
                          symbol<?))))

  (for ([module (in-list library-modules)] [exports (in-list promising)])
    (check-every-layer-has-a-case
     module
     (for/list ([(name predicate) (in-hash exports)]
                #:unless (memq name procedures-on-a-given-layer)
                #:unless (memq predicate predicates-of-no-layer))
       name)))

  (for ([module (in-list chapter-modules)] [procedures (in-list chapter-procedures)])
    (check-every-layer-has-a-case
     module
     (remq* chapter-procedures-constructing-no-layer procedures)))

  (test-case "L1: every exclusion still excludes an export"
    (check-equal? (remq* (append-map hash-keys promising) procedures-on-a-given-layer) '())
    (check-equal? (remq* (append-map hash-values promising) predicates-of-no-layer) '())
    (check-equal? (remq* (apply append chapter-procedures)
                         chapter-procedures-constructing-no-layer)
                  '())))
