#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           rackunit
           (only-in "../foreign.rkt" mps-available?)
           (only-in "private/wedge.rkt" status-and-stderr-of))

  (define (exit-over-garbage-program #:load-torch load-torch
                                     #:release-ms release-ms
                                     #:backlog backlog
                                     #:dead-during-exit dead-during-exit)
    `(begin
       (module run racket/base
         (require (only-in ffi/unsafe _bytes _fun _int _intptr _pointer _void get-ffi-obj)
                  (only-in torch/foreign/raw/cas cas-add!))
         ,load-torch
         (define-values (reap-when-dead! reaped wake-reapers!)
           (apply values
                  (for/list ([name (in-list '(reap-when-dead! reaped wake-reapers!))])
                    (dynamic-require 'torch/runtime/reaper name))))
         (define (spin ms)
           (define end (+ (current-inexact-milliseconds) ms))
           (let loop ()
             (when (< (current-inexact-milliseconds) end)
               (loop))))
         (define begun (box 0))
         (define finished (box 0))
         (define kind (reaped 'slow (lambda (_v)
                                      (cas-add! begun 1)
                                      (spin ,release-ms)
                                      (cas-add! finished 1))))
         (define (registered n)
           (for/list ([i (in-range n)])
             (define v (make-vector 1 i))
             (reap-when-dead! kind v)
             v))
         (define live-until-exit (box (registered ,dead-during-exit)))
         (define c-write (get-ffi-obj "write" #f (_fun _int _bytes _intptr -> _intptr)))
         (define (report-releases-during-exit _)
           (define begun-before (unbox begun))
           (define unfinished (- begun-before (unbox finished)))
           (set-box! live-until-exit #f)
           (collect-garbage)
           (wake-reapers!)
           (spin 200)
           (define line
             (string->bytes/utf-8
              (format "~s\n" (list (positive? begun-before)
                                   unfinished
                                   (- (unbox begun) begun-before)))))
           (void (c-write 2 line (bytes-length line))))
         (define kept (box #f))
         (define at-c-exit
           (get-ffi-obj "__cxa_atexit" #f
                        (_fun (_fun #:atomic? #t #:keep kept _pointer -> _void)
                              _pointer _pointer -> _int)))
         (void (at-c-exit report-releases-during-exit #f #f))
         (void (registered ,backlog))
         (collect-garbage)
         (wake-reapers!)
         (let wait () (when (zero? (unbox begun)) (wait)))
         (exit 7))
       (require 'run)))

  (define load-plainly '(dynamic-require 'torch/runtime/reaper #f))
  (define load-under-another-plumber
    '(parameterize ([current-plumber (make-plumber)])
       (dynamic-require 'torch/runtime/reaper #f)))

  (define some-begun-none-unfinished-none-late "(#t 0 0)\n")

  (for ([row (in-list `(("exit waits for the batches in flight, and no release begins after it"
                         ,load-plainly)
                        ("the same holds with torch loaded under another plumber"
                         ,load-under-another-plumber)))])
    (match-define (list name load-torch) row)
    (test-case name
      (define-values (status stderr)
        (status-and-stderr-of
         (exit-over-garbage-program #:load-torch load-torch
                                    #:release-ms 0.05 #:backlog 2000 #:dead-during-exit 1000)
         #:within 60))
      (check-equal? (list status stderr) (list 7 some-begun-none-unfinished-none-late))))

  (define stuck-release-program
    '(begin
       (module run racket/base
         (require (only-in ffi/unsafe _fun _uint get-ffi-obj)
                  (only-in torch/runtime/reaper reap-when-dead! reaped wake-reapers!))
         (define c-sleep (get-ffi-obj "sleep" #f (_fun _uint -> _uint)))
         (define stuck? (box #f))
         (define kind (reaped 'stuck (lambda (_v)
                                       (set-box! stuck? #t)
                                       (c-sleep 30))))
         (reap-when-dead! kind (make-vector 1 0))
         (collect-garbage)
         (wake-reapers!)
         (let wait () (unless (unbox stuck?) (sleep 0.001) (wait)))
         (eprintf "exiting at ~a\n" (current-inexact-milliseconds))
         (exit 7))
       (require 'run)))

  (test-case "a release stuck in C holds exit up for the drain deadline, not until it returns"
    (define-values (status stderr) (status-and-stderr-of stuck-release-program #:within 60))
    (define ended (current-inexact-milliseconds))
    (check-equal? status 7 stderr)
    (match (regexp-match #px"^exiting at ([0-9.]+)\n$" stderr)
      [(list _ began)
       (define waited (- ended (string->number began)))
       (check-true (<= 1900 waited 10000) (format "exit took ~a ms" waited))]
      [_ (fail stderr)]))

  (define break-during-exit-program
    '(begin
       (module run racket/base
         (require (only-in ffi/unsafe _fun _int _uint get-ffi-obj)
                  (only-in ffi/unsafe/os-thread call-in-os-thread)
                  (only-in racket/os getpid)
                  (only-in torch/runtime/reaper reap-when-dead! reaped wake-reapers!))
         (define usleep (get-ffi-obj "usleep" #f (_fun #:blocking? #t _uint -> _int)))
         (define kill (get-ffi-obj "kill" #f (_fun _int _int -> _int)))
         (define sigint 2)
         (define pid (getpid))
         (define holding? (box #f))
         (define kind (reaped 'held (lambda (_v)
                                      (set-box! holding? #t)
                                      (for ([_ (in-range 100)]) (usleep 10000)))))
         (reap-when-dead! kind (make-vector 1 0))
         (collect-garbage)
         (wake-reapers!)
         (let wait () (unless (unbox holding?) (wait)))
         (with-handlers ([exn:break? (lambda (_e) (eprintf "the break cancelled the exit\n"))])
           (call-in-os-thread (lambda () (usleep 300000) (kill pid sigint)))
           (exit 7)))
       (require 'run)))

  (test-case "a break that arrives while exit waits for a batch does not cancel the exit"
    (define-values (status stderr) (status-and-stderr-of break-during-exit-program #:within 60))
    (check-equal? (list status stderr) (list 7 "")))

  (define (exit-over-mps-garbage-program young)
    `(begin
       (require (only-in torch mps-device tensor to))
       (define (mps-tensors n)
         (for/list ([i (in-range n)]) (to (tensor (list i)) (mps-device))))
       (define kept (mps-tensors 5000))
       (eprintf "made ~a\n" (length kept))
       (set! kept #f)
       (collect-garbage)
       (void (mps-tensors ,young))
       (exit 7)))

  (test-case "smoke: a process that exits over collected and young MPS tensors exits cleanly"
    (cond
      [(mps-available?)
       (for ([young (in-list '(0 200 1000 5000))])
         (define-values (status stderr)
           (status-and-stderr-of (exit-over-mps-garbage-program young) #:within 120))
         (check-equal? (list status stderr) (list 7 "made 5000\n")
                       (format "with ~a young tensors" young)))]
      [else (displayln "skipped: no MPS on this host")])))
