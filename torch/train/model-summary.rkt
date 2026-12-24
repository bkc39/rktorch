#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~r)
         (only-in racket/list append* append-map partition)
         (only-in racket/match match-define)
         (only-in racket/string string-join)
         (only-in threading ~>)
         (only-in "../foreign.rkt" dtype numel requires-grad?)
         (only-in "../nn/layer.rkt" children named-children parameters)
         (only-in "../nn/mode.rkt" layer-training?)
         (only-in "private/optimizer-names.rkt" struct-name)
         (only-in "run.rkt" run-trainer)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init run))

(struct settings (depth out))

(struct entry (name depth layer))

(define (entries-under root)
  (define seen (make-hasheq (list (cons root #t))))
  (let walk ([parent root] [prefix ""] [depth 1])
    (append*
     (for/list ([(name layer) (in-dict (named-children parent))]
                #:unless (hash-ref seen layer #f))
       (hash-set! seen layer #t)
       (define path (string-append prefix name))
       (cons (entry path depth layer)
             (walk layer (string-append path ".") (add1 depth)))))))

(define (entries-to-depth root depth)
  (case depth
    [(-1) (entries-under root)]
    [(1) (for/list ([(name layer) (in-dict (named-children root))])
           (entry name 1 layer))]
    [else (filter (lambda (e) (<= (entry-depth e) depth)) (entries-under root))]))

(define (count-of params)
  (for/sum ([p (in-list params)]) (numel p)))

(define bytes-per-element
  (hasheq 'bool 1 'uint8 1 'float16 2 'bfloat16 2 'float32 4 'float64 8 'int64 8))

(define (bytes-of params)
  (for/sum ([p (in-list params)])
    (* (numel p) (hash-ref bytes-per-element (dtype p)))))

(define (grouped x precision)
  (~r x #:precision precision #:groups '(3) #:group-sep ","))

(define (to-decimals x decimals)
  (define unit (expt 10 decimals))
  (define scaled (* unit (inexact->exact x)))
  (grouped (/ (round scaled) unit) (list '= decimals)))

(define (abbreviated n)
  (define thousands (~> n number->string string-length sub1 (quotient 3) (min 4)))
  (define scaled (* n (expt 10.0 (* -3 thousands))))
  (format "~a ~a"
          (if (or (zero? thousands) (>= scaled 100))
              (grouped (truncate scaled) 0)
              (to-decimals scaled 1))
          (string-ref " KMBT" thousands)))

(define (count-text params)
  (abbreviated (count-of params)))

(define (entry-row e index)
  (match-define (entry name _ layer) e)
  (list (~a index) name (struct-name layer) (count-text (parameters layer))
        (if (layer-training? layer) "train" "eval")))

(define (layer-rows root depth)
  (define other (remq* (append-map parameters (children root)) (parameters root)))
  (append (for/list ([e (in-list (entries-to-depth root depth))] [i (in-naturals)])
            (entry-row e i))
          (if (zero? (count-of other))
              '()
              (list (list " " "other params" "n/a" (count-text other) "n/a")))))

(define (total-line value label)
  (string-append (~a value #:min-width 10) label))

(define (total-lines root)
  (define all (parameters root))
  (define-values (trainable frozen) (partition requires-grad? all))
  (define-values (training evaluating)
    (partition layer-training? (map entry-layer (entries-under root))))
  (define megabytes (* (bytes-of all) 1e-6))
  (list (total-line (count-text trainable) "Trainable params")
        (total-line (count-text frozen) "Non-trainable params")
        (total-line (count-text all) "Total params")
        (total-line (to-decimals megabytes 3) "Total estimated model params size (MB)")
        (total-line (length training) "Modules in train mode")
        (total-line (length evaluating) "Modules in eval mode")))

(define (summary root depth)
  (define rows (cons '(" " "Name" "Type" "Params" "Mode") (layer-rows root depth)))
  (define widths (apply map (lambda column (apply max (map string-length column))) rows))
  (define (line row)
    (string-join (for/list ([cell (in-list row)] [width (in-list widths)])
                   (~a cell #:min-width width))
                 " | "))
  (define rule (make-string (+ (apply + widths) 18) #\-))
  (string-join `(,(line (car rows)) ,rule ,@(map line (cdr rows)) ,rule ,@(total-lines root))
               "\n"))

(define-callback model-summary (config)
  #:contract
  (->* ()
       (#:max-depth (and/c exact-integer? (>=/c -1))
        #:out (or/c #f output-port?))
       callback?)
  #:kind plain
  (define-init (#:max-depth [depth 1] #:out [out #f])
    (set! config (settings depth out)))
  (define-hook (on-fit-start)
    (match-define (settings depth out) config)
    (unless (zero? depth)
      (displayln (summary (run-trainer run) depth) (or out (current-output-port))))))
