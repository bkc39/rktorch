#lang racket/base

(module+ test
  (require (only-in racket/contract/base contract-name value-contract)
           (only-in racket/file display-to-file file->string)
           (only-in racket/list append-map remove-duplicates)
           (only-in racket/match match match*)
           (only-in racket/path path-has-extension?)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-suffix?)
           rackunit
           (only-in threading ~>>)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/frozen-files.rkt" write-frozen!)
           (only-in "private/layer-keys.rkt"
                    exported-procedures keys-call keys-children keys-module keys-parameters
                    keys-state layer-keys recorded-keys)
           (only-in "private/record-layer-keys.rkt" recorded-cases))

  (define value-tolerance 1e-6)

  (define (tensor-kind entry)
    (match entry
      [(list* name shape dtype _) (list name shape dtype)]))

  (define (check-seeded-values recorded rebuilt)
    (match* (recorded rebuilt)
      [((list name shape _ values sum) (list _ _ _ rebuilt-values rebuilt-sum))
       (for ([v (in-list values)] [r (in-list rebuilt-values)] [i (in-naturals)])
         (check-= r v value-tolerance (format "~a: value ~a" name i)))
       (check-= rebuilt-sum sum (* value-tolerance (max 1 (apply * shape)))
                (format "~a: sum" name))]
      [(_ _) (void)]))

  (define recorded (recorded-keys))

  (for ([k (in-list recorded)])
    (test-case (format "L1: ~a ~s" (keys-module k) (keys-call k))
      (define rebuilt (layer-keys (keys-module k) (keys-call k)))
      (check-equal? (keys-children rebuilt) (keys-children k) "children")
      (check-equal? (keys-parameters rebuilt) (keys-parameters k) "parameters")
      (check-equal? (map tensor-kind (keys-state rebuilt)) (map tensor-kind (keys-state k))
                    "state")
      (for-each check-seeded-values (keys-state k) (keys-state rebuilt))))

  (test-case "L1: the file holds the recorder's cases"
    (check-equal? (for/list ([k (in-list recorded)]) (cons (keys-module k) (keys-call k)))
                  (for*/list ([calls (in-list recorded-cases)] [call (in-list (cdr calls))])
                    (cons (car calls) call))))

  (define-runtime-path vision-dir "../vision")

  (define public-modules
    (cons 'torch/nn
          (for/list ([file (in-list (directory-list vision-dir))]
                     #:when (path-has-extension? file #".rkt"))
            (string->symbol
             (format "torch/vision/~a" (path-replace-extension file #""))))))

  (define predicates-of-no-layer
    (hasheq 'Buffer? "a tensor a layer field holds"
            'Parameter? "a tensor a layer field holds"
            'Children? "the layers one field holds, named by the layer that holds it"
            'Parameters? "the tensors one field holds, named by the layer that holds it"
            'adam? "an optimizer"
            'adamw? "an optimizer"
            'rmsprop? "an optimizer"
            'sgd? "an optimizer"
            'param-group? "an optimizer's parameters and rates"
            'scheduler? "a learning-rate schedule"
            'grad-scaler? "a loss scale"
            'ema? "an average over a layer its caller built"
            'metric? "a running metric"
            'schedule? "a diffusion noise schedule"
            'crop-view? "an image augmentation"
            'image-folder? "a dataset"))

  (define procedures-on-a-given-layer
    (hasheq 'ema-average "answers the layer ema was given"
            'eval! "answers its argument"
            'train! "answers its argument"
            'set-mode! "answers its argument"
            'layer-copy "copies its argument"
            'layer-rebuild "rebuilds its argument, the method layer-copy calls"))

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
    (and (char-upper-case? (string-ref (symbol->string name) 0))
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

  (define promising (map exports-promising-layers public-modules))

  (define (sorted names) (sort names symbol<?))

  (for ([module (in-list public-modules)] [exports (in-list promising)])
    (test-case (format "L1: the layer constructors ~a exports are the ones with cases" module)
      (check-equal? (for*/list ([name (in-list (sorted (hash-keys exports)))]
                                #:unless (hash-has-key? procedures-on-a-given-layer name)
                                #:unless (hash-has-key? predicates-of-no-layer
                                                        (hash-ref exports name)))
                      name)
                    (~>> recorded
                         (filter (lambda (k) (eq? (keys-module k) module)))
                         (map (lambda (k) (car (keys-call k))))
                         remove-duplicates
                         sorted))))

  (test-case "L1: every exclusion still excludes an export"
    (define names (append-map hash-keys promising))
    (define predicates (append-map hash-values promising))
    (check-equal? (remq* names (hash-keys procedures-on-a-given-layer)) '())
    (check-equal? (remq* predicates (hash-keys predicates-of-no-layer)) '()))

  (test-case "a committed file is replaced only with --force"
    (with-temporary-directory (dir #:template "frozen-~a")
      (define path (build-path dir "keys.rktd"))
      (define ((write-keys! text)) (display-to-file text path #:exists 'truncate))
      (write-frozen! "record" (list path) (write-keys! "first") #:arguments '#())
      (check-exn #rx"refusing to overwrite .*keys.rktd"
                 (lambda ()
                   (write-frozen! "record" (list path) (write-keys! "second") #:arguments '#())))
      (check-equal? (file->string path) "first")
      (write-frozen! "record" (list path) (write-keys! "third") #:arguments '#("--force"))
      (check-equal? (file->string path) "third"))))
