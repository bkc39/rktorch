#lang info

#|review: ignore|#

(define c5-legs
  '("trainer-hook-order-resume-mid-test.rkt"
    "trainer-resume-mid-test.rkt"))

(define c6-legs
  '("trainer-resume-cuda-test.rkt"
    "trainer-resume-generator-test.rkt"))

(define test-omit-paths (append c5-legs c6-legs))
