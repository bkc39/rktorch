#lang racket/base

(require (only-in racket/match match match*)
         (only-in threading ~>)
         (only-in (submod "../../data/loader.rkt" private) dataloader-generator)
         (only-in "../../foreign.rkt" cpu-device device device-index device-type tensor?)
         (only-in "../../foreign/generator.rkt"
                  current-generator generator? generator-device generator-state make-generator
                  rng-state set-generator-state! set-rng-state!)
         (only-in "dispatch.rkt" warn-train!))

(provide check-current-generator!
         generator-accepts?
         loader-generator
         restore-rng-bundle!
         rng-bundle
         saved-generator)

(define (loader-generator loader)
  (and loader (dataloader-generator loader)))

(define ((generator-accepts? device) v)
  (with-handlers ([exn:fail? (lambda (_) #f)])
    (set-generator-state! (make-generator 0 #:device device) v)
    #t))

(define (device-form d)
  (match (device-type d)
    ['cuda (list 'cuda (device-index d))]
    [type type]))

(define (saved-generator bundle)
  (match (hash-ref bundle "current_generator" #f)
    [#f #f]
    [(hash-table ("device" (list kind index)))
     (make-generator 0 #:device (device kind index))]
    [(hash-table ("device" kind)) (make-generator 0 #:device (device kind))]))

(define (loader-states loaders)
  (for/hash ([(name loader) (in-hash loaders)])
    (values name (match (loader-generator loader)
                   [#f #f]
                   [g (generator-state g)]))))

(define (rng-bundle [device (cpu-device)] #:loaders [loaders #f])
  (define streams
    (hash "cpu" (rng-state)
          "current_generator" (match (current-generator)
                                [#f #f]
                                [g (hash "device" (device-form (generator-device g))
                                         "state" (generator-state g))])
          "racket" (vector->list
                    (pseudo-random-generator->vector (current-pseudo-random-generator)))))
  (define with-loaders
    (if loaders (hash-set streams "loaders" (loader-states loaders)) streams))
  (match (device-type device)
    ['cpu with-loaders]
    [type (hash-set with-loaders (symbol->string type) (rng-state #:device device))]))

(define (check-current-generator! saved path)
  (define (refuse message . fields)
    (apply raise-arguments-error 'fit message (append fields (list "path" path))))
  (match* (saved (current-generator))
    [(#f _) (void)]
    [((hash-table ("device" form)) #f)
     (refuse "the checkpoint was saved under a current-generator, and this fit has none"
             "saved generator's device" form)]
    [((hash-table ("device" form)) g)
     (define here (~> g generator-device device-form))
     (unless (equal? here form)
       (refuse "the checkpoint's current-generator is on another device"
               "saved generator's device" form
               "current-generator's device" here))]))

(define (restore-current-generator! saved)
  (match* (saved (current-generator))
    [(#f _) (void)]
    [((hash-table ("state" state)) (? generator? g)) (set-generator-state! g state)]
    [(_ #f)
     (warn-train! (string-append "fit: the checkpoint's current-generator state is not restored:"
                                 " a hook left this fit without a current-generator, so the"
                                 " resume is not exact"))]))

(define (restore-loader-generators! saved loaders)
  (for ([(name loader) (in-hash loaders)])
    (match* ((loader-generator loader) (and saved (hash-ref saved name #f)))
      [((? generator? g) (? tensor? state)) (set-generator-state! g state)]
      [(_ _) (void)])))

(define (restore-rng-bundle! bundle [device (cpu-device)] #:loaders [loaders #f])
  (define type (device-type device))
  (define device-state (and (not (eq? type 'cpu)) (hash-ref bundle (symbol->string type) #f)))
  (when device-state
    (set-rng-state! device-state #:device device))
  (set-rng-state! (hash-ref bundle "cpu"))
  (restore-current-generator! (hash-ref bundle "current_generator" #f))
  (vector->pseudo-random-generator! (current-pseudo-random-generator)
                                    (list->vector (hash-ref bundle "racket")))
  (when loaders
    (restore-loader-generators! (hash-ref bundle "loaders" #f) loaders)))
