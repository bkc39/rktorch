#lang racket/base

(require (for-template racket/base
                       (only-in "body-forms.rkt" define-forward define-on-move)
                       (only-in "constructor-body.rkt" constructor-body on-instance)
                       (only-in "field-walk.rkt" rebuilt-layer)
                       (only-in "layer-core.rkt"
                                prop:on-move prop:rebuilder registry registry-forward)
                       (only-in "layer-fields.rkt" assemble))
         (only-in racket/list append-map)
         (only-in racket/match match)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" contract-export entry-formals)
         (only-in "definer-forms.rkt"
                  check-body-forms check-options-first constructor-form
                  constructor-form-definitions constructor-form? constructor-header
                  declared-fields definer-options find-later-body later-body
                  later-body-contents parse-constructor-form)
         (only-in "entry-syntax.rkt" entry))

(provide layer-definition)

(define (parse-layer-form form arguments)
  (syntax-parse form
    #:literals (define-forward define-on-move)
    [(define-forward ~! (~and formals (~var _ (entry-formals "forward"))) body:expr ...+)
     (later-body 'define-forward #'(formals body ...) form)]
    [(define-on-move ~! body:expr ...+)
     (later-body 'define-on-move #'(body ...) form)]
    [_ (parse-constructor-form form arguments)]))

(define (accessors sid slots)
  (for/list ([slot (in-list slots)])
    (format-id sid "~a-~a" sid slot)))

(define (mutators sid slots)
  (for/list ([slot (in-list slots)])
    (format-id sid "set-~a-~a!" sid slot)))

(define (moved-method moved)
  (match moved
    [(later-body _ contents _)
     #`([moved moved-makers define-on-move
         (lambda (self) (on-instance moved self moved-makers (let () . #,contents)))])]
    [#f #'()]))

(define (layer-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header option:definer-options form ...)
     #:do [(check-options-first stx (attribute form) '(#:contract #:predicate))
           (define forms
             (for/list ([form (in-list (attribute form))])
               (parse-layer-form form (attribute header.id))))
           (check-body-forms stx forms #:required '(define-forward))]
     #:with name #'header.name
     #:with name? (format-id #'name "~a?" #'name)
     #:with (field ...) (declared-fields forms)
     #:with (field-name ...) (for/list ([field (in-list (attribute field))])
                               (symbol->string (syntax-e field)))
     #:with sid (generate-temporary #'name)
     #:with sid? (format-id #'sid "~a?" #'sid)
     #:with (slot ...) (generate-temporaries #'(field ...))
     #:with (captured names methods) (generate-temporaries '(captured names methods))
     #:with (read ...) (accessors #'sid (attribute slot))
     #:with (write! ...) (mutators #'sid (attribute slot))
     #:with (captured-ref names-of methods-of) (accessors #'sid (list #'captured #'names #'methods))
     #:with (set-captured!) (mutators #'sid (list #'captured))
     #:with (region makers) (generate-temporaries '(region makers))
     #:with (~var fe (entry (lambda (self body)
                              #`(on-instance region #,self makers #,body))))
     #`(0 name . #,(later-body-contents (find-later-body 'define-forward forms)))
     #:with (method ...) (moved-method (find-later-body 'define-on-move forms))
     #:with (moved-property ...)
     (if (null? (attribute method))
         #'()
         #'(#:property prop:on-move
            (lambda (self) ((hash-ref (methods-of self) 'define-on-move) self))))
     #:with ([_ _ method-name _] ...) #'(method ...)
     #:with (made ...) (generate-temporaries #'(method ...))
     #:with (definition ...)
     (append-map constructor-form-definitions (filter constructor-form? forms))
     #:with export (contract-export stx #'name #'name? (attribute option.ctc)
                                    (attribute option.pred))
     #'(begin
         (struct sid registry ([slot #:mutable] ... [captured #:mutable] names methods)
           #:reflection-name 'name
           #:property prop:rebuilder
           (lambda (self child tensor seen) (rebuild self child tensor seen))
           moved-property ...)
         (define name? sid?)
         fe.checker-def ...
         (define (rebuild self child tensor seen)
           (rebuilt-layer
            self
            #:memo seen #:child child #:tensor tensor #:who 'name
            #:make (lambda (forward params buffers children mode slot ...)
                     (sid forward params buffers children mode slot ...
                          (vector) (names-of self) (methods-of self)))
            #:forward (registry-forward self)
            #:names '(field-name ...)
            #:values (list (read self) ...)
            #:fill (lambda (copy slot ...) (write! copy slot) ... (void))
            #:captured-names (names-of self)
            #:captured (captured-ref self)
            #:recapture set-captured!))
         (define (name . header.formals)
           (constructor-body
            #:definer define-layer
            #:owner name
            #:arguments (header.id ...)
            #:fields ([field read write!] ...)
            #:captured captured-ref
            #:later-bodies ([region makers define-forward fe.proc] method ...)
            #:build (lambda (names captured forward made ... slot ...)
                      (define methods (hasheq (~@ 'method-name made) ...))
                      (define (make forward params buffers children mode slot ...)
                        (sid forward params buffers children mode slot ...
                             captured names methods))
                      (assemble 'name make forward 'train '(field-name ...) (list slot ...)))
            definition ...))
         export)]))
