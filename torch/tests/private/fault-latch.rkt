#lang racket/base

(require (for-syntax (only-in syntax/parse/pre ...+ expr))
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../../foreign/raw/fault.rkt" note-native-fault! reset-native-fault-latch!))

(provide with-native-fault-noted)

(define (call-with-native-fault-noted message thunk)
  (dynamic-wind (lambda () (note-native-fault! message))
                thunk
                reset-native-fault-latch!))

(define-syntax-parse-rule (with-native-fault-noted message:expr body:expr ...+)
  (call-with-native-fault-noted message (lambda () body ...)))
