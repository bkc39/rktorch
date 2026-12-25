#lang racket/base

(require (prefix-in diffusion: (only-in torch/vision/diffusion
                                        UNet linear-schedule q-sample
                                        schedule-steps unet-classes))
         (prefix-in resnet: (only-in torch/vision/resnet ResNet)))

(provide ResNet
         UNet
         linear-schedule
         q-sample
         resnet-maker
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

(define (schedule-steps schedule)
  (diffusion:schedule-steps schedule))

(define (unet-classes net)
  (diffusion:unet-classes net))
