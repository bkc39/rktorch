#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../foreign/autograd-ops.rkt" with-gradients)
           (prefix-in g: (only-in "../generated.rkt"
                                  as-strided! detach! squeeze! squeeze-dim! squeeze-dims!
                                  swapaxes! swapdims! t! transpose! unsqueeze!))
           (only-in "../main.rkt"
                    * backward! detach grad ones shape sum tensor tensor->list
                    with-no-grad)
           (only-in "../nn/buffer.rkt" Buffer Buffer?)
           (only-in "../nn/parameter.rkt" Parameter Parameter?)
           (only-in "private/race-harness.rkt" with-race-hook))

  (define (counted)
    (tensor '((1 2 3) (4 5 6))))

  (define reshapes
    (list (list g:squeeze! '(1 3 1) '() '(3))
          (list g:squeeze-dim! '(1 3 1) '(0) '(3 1))
          (list g:squeeze-dims! '(1 3 1) '((0 2)) '(3))
          (list g:unsqueeze! '(2 3) '(1) '(2 1 3))
          (list g:t! '(2 3) '() '(3 2))
          (list g:transpose! '(2 3 4) '(0 2) '(4 3 2))
          (list g:swapaxes! '(2 3 4) '(1 2) '(2 4 3))
          (list g:swapdims! '(2 3 4) '(0 1) '(3 2 4))
          (list g:as-strided! '(2 3) '((3) (2) 1) '(3))
          (list g:detach! '(2 3) '() '(2 3))))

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
    (for ([wrapped (in-list (list Parameter Buffer))]
          [kind? (in-list (list Parameter? Buffer?))])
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
      (check-equal? (shape receiver) '(2 3))
      (check-equal? (tensor->list receiver) '(1 2 3 4 5 6))))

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

  (test-case "a gradient made before its parameter was reshaped keeps its own shape"
    (define p (Parameter (ones 2 3)))
    (backward! (sum (* p 2.0)))
    (with-no-grad (g:unsqueeze! p 0))
    (check-equal? (shape p) '(1 2 3))
    (check-equal? (shape (grad p)) '(2 3))
    (with-gradients (gs (list p))
      (match-define (list g) gs)
      (check-equal? (shape g) '(2 3)))))
