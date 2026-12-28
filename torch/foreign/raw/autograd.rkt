#lang racket/base

(require (only-in ffi/unsafe
                  _bool _double _fun _int _int64 _list _pointer _ptr _string/utf-8 cast)
         (only-in "gradients.rkt" fetched-gradient gradients-allocator)
         (only-in "memory.rkt" _tr-device-type tensor-allocator tensor-allocator/gradient)
         (only-in "race-points.rkt" race-point)
         (only-in "regions.rkt" with-uninterruptible)
         (only-in "scalar.rkt" scalar-integer scalar-kind scalar-real)
         (only-in "syntax.rkt" _Tensor _Tensor/null define-torch))

(provide tr-tensor-requires-grad!/raw
         tr-tensor-requires-grad/raw
         tr-tensor-has-grad/raw
         tr-tensor-grad-fn-name/raw
         tr-tensor-backward/raw
         tr-tensor-backward-with/raw
         tr-tensor-grad/raw
         tr-tensors-grad/raw
         tr-tensor-detach/raw
         tr-set-grad-enabled/raw
         tr-is-grad-enabled/raw
         tr-tensor-sub!/raw
         tr-tensor-zero!/raw
         tr-tensor-mul!/raw
         tr-tensors-reset-grad/raw)

(define-torch tr-tensor-requires-grad!/raw
  (_fun (t : _Tensor) (requires? : _bool) -> _int)
  #:c-id tr_tensor_requires_grad_)

(define-torch tr-tensor-requires-grad/raw
  (_fun (t : _Tensor)
        (out : (_ptr o _int))
        -> (rc : _int)
        -> (values rc (not (zero? out))))
  #:c-id tr_tensor_requires_grad)

(define-torch tr-tensor-has-grad/raw
  (_fun (t : _Tensor)
        (out : (_ptr o _int))
        -> (rc : _int)
        -> (values rc (not (zero? out))))
  #:c-id tr_tensor_has_grad)

(define ((undivided raw-fn) . args)
  (with-uninterruptible (apply raw-fn args)))

(define (copy-name t lent)
  (race-point grad-fn-lent t)
  (cast lent _pointer _string/utf-8))

(define-torch tr-tensor-grad-fn-name/raw
  (_fun (t : _Tensor)
        (lent : (_ptr o _pointer))
        -> (rc : _int)
        -> (values rc (copy-name t lent)))
  #:c-id tr_tensor_grad_fn_name
  #:wrap undivided)

(define-torch tr-tensor-backward/raw
  (_fun (t : _Tensor) -> _int)
  #:c-id tr_tensor_backward)

(define-torch tr-tensor-backward-with/raw
  (_fun (t : _Tensor) (gradient : _Tensor/null) (retain-graph? : _bool) -> _int)
  #:c-id tr_tensor_backward_with)

(define-torch tr-tensor-grad/raw
  (_fun (t : _Tensor) -> _Tensor/null)
  #:c-id tr_tensor_grad
  #:wrap tensor-allocator/gradient)

(define-torch tr-tensors-grad/raw
  (_fun (ts : (_list i _Tensor))
        (n : _int64 = (length ts))
        (grads : (_list o _Tensor/null n))
        (nbytes : (_list o _int64 n))
        (types : (_list o _tr-device-type n))
        (indices : (_list o _int64 n))
        -> (rc : _int)
        -> (and (zero? rc) (map fetched-gradient grads nbytes types indices)))
  #:c-id tr_tensors_grad
  #:wrap gradients-allocator)

(define-torch tr-tensor-detach/raw
  (_fun (t : _Tensor) -> _Tensor/null)
  #:c-id tr_tensor_detach
  #:wrap tensor-allocator)

(define-torch tr-set-grad-enabled/raw
  (_fun (enabled? : _bool) -> _int)
  #:c-id tr_set_grad_enabled)

(define-torch tr-is-grad-enabled/raw
  (_fun (out : (_ptr o _int))
        -> (rc : _int)
        -> (values rc (not (zero? out))))
  #:c-id tr_is_grad_enabled)

(define-torch sub-tensor!/raw
  (_fun _Tensor _Tensor _double _int64 _int64 -> _int)
  #:c-id tr_gen_sub__tensor)

(define (tr-tensor-sub!/raw who t other alpha)
  (sub-tensor!/raw t other (scalar-real alpha) (scalar-integer alpha) (scalar-kind who alpha)))

(define-torch tr-tensor-zero!/raw
  (_fun (t : _Tensor) -> _int)
  #:c-id tr_tensor_zero_)

(define-torch mul-scalar!/raw
  (_fun _Tensor _double _int64 _int64 -> _int)
  #:c-id tr_gen_mul__scalar)

(define (tr-tensor-mul!/raw who t value)
  (mul-scalar!/raw t (scalar-real value) (scalar-integer value) (scalar-kind who value)))

(define-torch tr-tensors-reset-grad/raw
  (_fun (ts : (_list i _Tensor)) (n : _int64) -> _int)
  #:c-id tr_tensors_reset_grad)
