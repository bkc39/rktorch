#lang racket/base

(require (only-in racket/match match-define)
         (only-in torch length)
         (only-in torch/nn child-ref parameters)
         (prefix-in diffusion: (only-in torch/vision/diffusion
                                        UNet linear-schedule q-sample
                                        schedule-alpha-bars schedule-steps
                                        unet-classes unet?))
         (prefix-in resnet: (only-in torch/vision/resnet ResNet)))

(provide ResNet
         UNet
         linear-schedule
         q-sample
         resnet-maker
         schedule-alpha-bars
         schedule-steps
         unet-classes
         unet-maker)

(define resnet-maker (make-parameter resnet:ResNet))
(define unet-maker (make-parameter diffusion:UNet))

(define (made-by maker)
  (make-keyword-procedure
   (lambda (keywords arguments . rest)
     (keyword-apply (maker) keywords arguments rest))))

(define ResNet (made-by resnet-maker))
(define UNet (made-by unet-maker))

(define (linear-schedule)
  (diffusion:linear-schedule))

(define (q-sample schedule xs t noise)
  (diffusion:q-sample schedule xs t noise))

(define (schedule-alpha-bars schedule)
  (diffusion:schedule-alpha-bars schedule))

(define (schedule-steps schedule)
  (diffusion:schedule-steps schedule))

(define (unet-classes net)
  (cond
    [(diffusion:unet? net) (diffusion:unet-classes net)]
    [else
     (match-define (list embedding-weight) (parameters (child-ref net "classes")))
     (sub1 (length embedding-weight))]))
