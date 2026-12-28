#lang racket/base

(module+ test
  (require (only-in ffi/unsafe _intptr cast)
           (only-in ffi/unsafe/atomic in-atomic-mode?)
           (only-in ffi/unsafe/vm vm-eval)
           (only-in racket/match match-define)
           rackunit
           (only-in "../foreign/raw/fault.rkt"
                    native-faulted note-native-fault! reset-native-fault-latch!
                    with-crossing-hook)
           (only-in "../foreign/raw/syntax.rkt" _Tensor)
           (only-in "../foreign/structs.rkt"
                    tensor-free! tensor-handle tensor-impl tensor-impl-shape)
           (prefix-in g: (only-in "../generated.rkt"
                                  as-strided! detach! positive squeeze! squeeze-dim!
                                  squeeze-dims! swapaxes! swapdims! t! transpose!
                                  unsqueeze!))
           (only-in "../main.rkt"
                    * backward! detach grad ones shape sum tensor tensor->list
                    tensor->repr with-no-grad)
           (only-in "../nn/buffer.rkt" Buffer Buffer?)
           (only-in "../nn/parameter.rkt" Parameter Parameter?)
           (only-in "private/op-calls.rkt" crossings-of)
           (only-in "private/race-harness.rkt"
                    await-flag join labelled make-gate pools release-gate! spawn stop!
                    wait-for-arrival with-parked with-race-hook))

  (define (counted)
    (tensor '((1 2 3) (4 5 6))))

  (define (check-counted t)
    (check-equal? (shape t) '(2 3))
    (check-equal? (tensor->list t) '(1 2 3 4 5 6)))

  (define reshapes
    `((,g:squeeze! (1 3 1) () (3))
      (,g:squeeze-dim! (1 3 1) (0) (3 1))
      (,g:squeeze-dims! (1 3 1) ((0 2)) (3))
      (,g:unsqueeze! (2 3) (1) (2 1 3))
      (,g:t! (2 3) () (3 2))
      (,g:transpose! (2 3 4) (0 2) (4 3 2))
      (,g:swapaxes! (2 3 4) (1 2) (2 4 3))
      (,g:swapdims! (2 3 4) (0 1) (3 2 4))
      (,g:as-strided! (2 3) ((3) (2) 1) (3))
      (,g:detach! (2 3) () (2 3))))

  (define (check-reshapes receiver-of)
    (for ([row (in-list reshapes)])
      (match-define (list op dims arguments after) row)
      (define receiver (receiver-of (apply ones dims)))
      (define answer (with-no-grad (apply op receiver arguments)))
      (check-eq? answer receiver)
      (check-equal? (shape receiver) after (format "~a" op))
      (check-equal? (shape (detach receiver)) after (format "~a" op))))

  (test-case "the receiver has its new shape after an in-place view op"
    (check-reshapes values))

  (test-case "so has a Parameter or a Buffer, and the tensor it was made from keeps its own"
    (check-reshapes Parameter)
    (check-reshapes Buffer)
    (for ([row (in-list `((,Parameter ,Parameter?) (,Buffer ,Buffer?)))])
      (match-define (list wrapped kind?) row)
      (define source (ones 2 3))
      (define receiver (wrapped source))
      (with-no-grad (g:t! receiver))
      (check-true (kind? receiver))
      (check-equal? (list (shape receiver) (shape source)) '((3 2) (2 3)))))

  (test-case "a refreshed receiver prints and reads out in its new shape"
    (define receiver (counted))
    (g:t! receiver)
    (check-equal? (format "~a" receiver) "tensor([[1, 4],\n        [2, 5],\n        [3, 6]])")
    (check-equal? (tensor->list receiver) '(1 4 2 5 3 6)))

  (test-case "a refused op leaves the shape as it was"
    (define receiver (counted))
    (for ([refused (in-list (list (lambda () (g:unsqueeze! receiver 7))
                                  (lambda () (g:transpose! receiver 0 5))
                                  (lambda () (g:as-strided! receiver '(9 9) '(1 1) #f))))])
      (check-exn exn:fail? refused)
      (check-counted receiver)))

  (test-case "a break between the native call and the refresh waits for the refresh"
    (define receiver (counted))
    (define broken?
      (with-handlers ([exn:break? (lambda (_) #t)])
        (with-race-hook (lambda (site _)
                          (when (eq? 'receiver-reshaped site)
                            (break-thread (current-thread))))
          (g:t! receiver))
        #f))
    (check-true broken?)
    (check-equal? (shape receiver) '(3 2)))

  (define transposed "tensor([[1, 4],\n        [2, 5],\n        [3, 6]])")

  (define (check-counted-transposed t)
    (check-equal? (shape t) '(3 2))
    (check-equal? (tensor->list t) '(1 4 2 5 3 6))
    (check-equal? (tensor->repr t) transposed)
    (check-equal? (format "~a" t) transposed))

  (test-case "wrappers of one native tensor agree whichever of them was reshaped"
    (define reshaped-alias (counted))
    (g:t! (g:positive reshaped-alias))
    (check-counted-transposed reshaped-alias)
    (define source (counted))
    (define alias (g:positive source))
    (g:t! source)
    (check-counted-transposed alias))

  (test-case "a wrapper follows a reshape that changes how many elements it has"
    (for ([row (in-list '(((2) (1) (2) "tensor([1, 2])")
                          ((3 3) (1 1) (3 3)
                           "tensor([[1, 2, 3],\n        [2, 3, 4],\n        [3, 4, 5]])")))])
      (match-define (list size stride after printed) row)
      (define source (counted))
      (g:as-strided! (g:positive source) size stride #f)
      (check-equal? (shape source) after)
      (check-equal? (length (tensor->list source)) (apply * after))
      (check-equal? (format "~a" source) printed)))

  (test-case "a Parameter or a Buffer follows a reshape through its alias"
    (for ([wrapped (in-list (list Parameter Buffer))])
      (define p (wrapped (ones 2 3)))
      (with-no-grad (g:t! (g:positive p)))
      (check-equal? (shape p) '(3 2))))

  (test-case "a wrapper reads the native shape once after a reshape, and not again"
    (define source (counted))
    (define alias (g:positive source))
    (g:t! source)
    (check-true (positive? (crossings-of (lambda () (shape alias)))))
    (check-equal? (crossings-of (lambda () (shape alias))) 0)
    (define newer (counted))
    (check-equal? (crossings-of (lambda () (shape newer))) 0))

  (test-case "a refused reshape advances the count too"
    (define other (counted))
    (define receiver (counted))
    (check-equal? (crossings-of (lambda () (shape other))) 0)
    (check-exn exn:fail? (lambda () (g:unsqueeze! receiver 7)))
    (check-true (positive? (crossings-of (lambda () (shape other)))))
    (check-counted other)
    (check-true (positive? (crossings-of (lambda () (shape receiver)))))
    (check-equal? (crossings-of (lambda () (shape other))) 0))

  (test-case "a freed wrapper keeps the last shape it knew, and makes no native call"
    (define source (counted))
    (define alias (g:positive source))
    (tensor-free! source)
    (g:t! alias)
    (check-equal? (crossings-of (lambda () (check-equal? (tensor-impl-shape source) '(2 3))))
                  0)
    (check-exn exn:fail:contract? (lambda () (shape source)))
    (check-equal? (format "~a" source) "#<tensor (freed)>")
    (check-equal? (shape alias) '(3 2)))

  (define (spin-for ms)
    (define end (+ (current-inexact-monotonic-milliseconds) ms))
    (let spin ()
      (when (< (current-inexact-monotonic-milliseconds) end)
        (spin))))

  (define ((spin-once-reshaped arrived) site _subject)
    (when (eq? site 'receiver-reshaped)
      (set-box! arrived (if (in-atomic-mode?) 'in-region 'outside))
      (spin-for 50)))

  (test-case "a kill between the native call and its record waits for the record"
    (for ([pool (in-list pools)])
      (define source (counted))
      (define alias (g:positive source))
      (define arrived (box #f))
      (with-race-hook (spin-once-reshaped arrived)
        (define w (spawn (lambda () (g:t! alias)) #:pool pool))
        (define where (await-flag w arrived))
        (stop! w)
        (check-counted-transposed alias)
        (check-counted-transposed source)
        (check-eq? where 'in-region))))

  (define (spin-until b seconds)
    (define end (+ (current-inexact-monotonic-milliseconds) (* 1000 seconds)))
    (let spin ()
      (unless (or (unbox b) (> (current-inexact-monotonic-milliseconds) end))
        (spin))))

  (define (read-beside-a-reshape call-with-hook)
    (define source (counted))
    (define alias (g:positive source))
    (g:unsqueeze! source 0)
    (define arrived (box #f))
    (define seen (box #f))
    (define (stop-here!)
      (when ((labelled 'reshaping) #f)
        (unless (unbox arrived)
          (set-box! arrived #t)
          (spin-until seen 30))))
    (define w
      (spawn (lambda () (call-with-hook stop-here! (lambda () (g:squeeze! source))))
             #:pool 'own #:label 'reshaping))
    (await-flag w arrived)
    (set-box! seen (shape alias))
    (join w)
    (check-counted alias)
    (unbox seen))

  (test-case "a parallel thread that reads just before or just after the native call reads again"
    (check-equal? (read-beside-a-reshape
                   (lambda (stop-here! reshape!)
                     (with-crossing-hook stop-here! (reshape!))))
                  '(1 2 3))
    (check-equal? (read-beside-a-reshape
                   (lambda (stop-here! reshape!)
                     (with-race-hook (lambda (site _)
                                       (when (eq? site 'receiver-reshaped)
                                         (stop-here!)))
                       (reshape!))))
                  '(2 3)))

  (test-case "a shape read before a reshape is not taken for current after it"
    (for ([pool (in-list pools)])
      (define source (counted))
      (define alias (g:positive source))
      (g:t! source)
      (define h (tensor-handle alias))
      (define g (make-gate 'shape-read #:when (lambda (subject) (eq? subject h))))
      (with-parked [reader (spawn (lambda () (shape alias)) #:pool pool) #:at g]
        (check-eq? (wait-for-arrival g) 'parked)
        (g:unsqueeze! source 0)
        (release-gate! g)
        (check-equal? (join reader) '(3 2)))
      (check-equal? (shape alias) '(1 3 2))))

  (test-case "a new wrapper whose shape was read before a reshape reads it again"
    (define source (counted))
    (define g (make-gate 'shape-read #:when (labelled 'wrapping)))
    (with-parked [wrapping (spawn (lambda () (g:positive source)) #:label 'wrapping) #:at g]
      (check-eq? (wait-for-arrival g) 'parked)
      (g:t! source)
      (release-gate! g)
      (check-counted-transposed (join wrapping))))

  (define interrupt-depth
    (vm-eval '(lambda () (let ([n (disable-interrupts)]) (enable-interrupts) n))))

  (define bad (tensor-impl (cast 8 _intptr _Tensor) '(2 2)))

  (define (failing-reshapes)
    (define receiver (counted))
    `((,(lambda () (g:unsqueeze! receiver 7)) #rx"^unsqueeze!: .*Dimension out of range")
      (,(lambda () (g:t! 5)) #rx"Tensor")
      (,(lambda () (g:t! bad)) #rx"^invalid memory reference")
      (,(lambda ()
          (dynamic-wind (lambda () (note-native-fault! "testing a reshape"))
                        (lambda () (g:t! receiver))
                        reset-native-fault-latch!))
       #rx"while testing a reshape")))

  (define (raised-by thunk)
    (let/ec escape
      (call-with-exception-handler
       (lambda (e) (escape (list (in-atomic-mode?) (exn-message e))))
       thunk)))

  (test-case "a reshape that fails raises outside its region, with interrupts as they were"
    (define depth (interrupt-depth))
    (for ([row (in-list (failing-reshapes))])
      (match-define (list reshape! message) row)
      (match-define (list raised-in-region? raised) (raised-by reshape!))
      (check-regexp-match message raised)
      (check-false raised-in-region? raised)
      (check-false (in-atomic-mode?))
      (check-equal? (interrupt-depth) depth)
      (check-false (native-faulted))))

  (test-case "a gradient made before its parameter was reshaped keeps its own shape"
    (define p (Parameter (ones 2 3)))
    (backward! (sum (* p 2.0)))
    (with-no-grad (g:unsqueeze! p 0))
    (check-equal? (shape p) '(1 2 3))
    (check-equal? (shape (grad p)) '(2 3))))
