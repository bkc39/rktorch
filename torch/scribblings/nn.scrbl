#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label (only-in torch/data/loader in-dataloader)))

@title{Layers}

@defmodule[torch/nn]

@defform[(define-layer name (field ...) clause ... #:forward forward-formals body ...+)
         #:grammar
         ([field id
                 [id default-expr]
                 (code:line keyword id)
                 (code:line keyword [id default-expr])]
          [clause (code:line #:init (formal ...) init-body ...)
                  (code:line #:init (formal ... #:rest rest-id) init-body ...)
                  (code:line #:init (formal ... . rest-id) init-body ...)
                  (code:line #:reflection-name expr)
                  (code:line #:contract contract-expr)
                  (code:line #:predicate id)
                  (code:line #:on-move moved-body ...+)]
          [forward-formals (input ...)
                           (input ... . rest-id)]
          [formal id
                  [id default-expr]
                  (code:line keyword id)
                  (code:line keyword [id default-expr])]
          [input id
                 [id : input-contract-expr]
                 (code:line keyword id)
                 (code:line keyword [id default-expr])])
         #:contracts ([contract-expr contract?]
                      [input-contract-expr contract?])]{

Defines a layer: a constructor @racket[name], a predicate @racket[name?],
and a struct with one slot per @racket[field].  An instance is a
@racket[layer?] and applies as a procedure, running @racket[body] with
every field in scope.  A call with other than one argument per
@racket[input] raises @racket[exn:fail:contract:arity] under
@racket[name].

An @racket[input] written @racket[[id : contract-expr]] states what the
layer accepts there, and a call that does not satisfy it is a contract
violation naming the layer and the contract rather than an error raised
from inside the body: a shape the layer cannot take belongs in the
signature, not in an @racket[unless] guard. The check is built once,
where the layer is defined, so it costs one flat check per call; the
party blamed is the label @tt{caller}, since a layer's forward has no
module boundary of its own to name the caller by. A bare @racket[id]
accepts anything, as before.

A @racket[keyword] input is a keyword argument of the application, in the
grammar of @racket[define]: required without a @racket[default-expr],
optional with one, and the @racket[default-expr] sees the fields. The count
of positional inputs is checked as before, and a keyword the forward does
not declare is refused by the application under @racket[name], as it is
for any procedure. A forward that declares no keyword refuses them all.

@racketblock[
(define-layer Scaled (factor)
  #:forward (x #:by [by factor])
  (* x by))
((Scaled 2) x)
((Scaled 2) x #:by 3)
]

@racketblock[
(define-layer BatchNorm2d (weight bias running-mean running-var)
  #:forward ([x : image-batch/c])
  (batch-norm x #:weight weight #:bias bias
              #:running-mean running-mean #:running-var running-var))
]

@racket[#:init] is the constructor body, the analogue of @tt{__init__}.
Its @racket[formal]s are the constructor's arguments, in the grammar of
@racket[define]; the rest argument is spelled @racket[#:rest rest-id] or
as @racket[define]'s dotted tail.  Every field starts as @racket[#f], or as the argument of
the same name when a formal shares it, and @racket[init-body] assigns
fields with @racket[set!].  With @racket[#:init], a field is a bare
identifier.  Without it, the fields are themselves the constructor
formals, so a stateless layer needs no body.  A field name is one
state-dict segment and may not contain a dot.

Every layer starts in the @racket['train] mode, and @racket[train!],
@racket[eval!] and @racket[set-mode!] set a layer's own mode and recurse
into its children.  @racket[body] reads the instance's mode with
@racket[with-mode].  The mode is not a field: it is neither a parameter
nor a buffer, and it is not written to the state dict.  Other
per-instance state that is not a tensor belongs in a plain field holding
a @racket[box]; state that is a tensor belongs in a @racket[Buffer]
updated in place.

@racketblock[
(define-layer Dropout (p)
  #:contract (->* [] [#:p (and/c real? (>=/c 0) (<=/c 1))] dropout?)
  #:init (#:p [p 0.5])
  #:forward (x #:generator [generator #f])
  (with-mode (dropout x #:p p #:training? (training? mode) #:generator generator)))
]

What a field holds when @racket[init-body] finishes decides what it is:

@itemlist[
 @item{a @racket[Parameter?] is a parameter: returned by
       @racket[parameters], named by @racket[named-parameters], stepped by
       an optimizer and written to the state dict;}
 @item{a @racket[Buffer?] is a buffer: returned by @racket[buffers],
       named by @racket[named-buffers], written to the state dict after
       the parameters, but not trained;}
 @item{a @racket[layer?] is a child: @racket[parameters],
       @racket[named-parameters], @racket[buffers], @racket[train!] and
       @racket[eval!] recurse into it, and its parameters are named under
       the field, as in @racket["fc1.weight"];}
 @item{a @racket[Children?] value, from @racket[children-by-index] or
       @racket[children-by-key], splices its entries in as children under
       their own names, and the field name is dropped, as
       @tt{add_module} in a loop would;}
 @item{a @racket[Parameters?] value, from @racket[parameters-by-key],
       splices its entries in as parameters under their own names, for a
       set whose size or naming is decided at construction, as
       @tt{register_parameter} in a loop would;}
 @item{@racket[#f] is a declared but absent slot, skipped by all of the
       above, as @tt{register_parameter(name, None)} is;}
 @item{anything else is a plain field, visible to @racket[#:forward] and
       otherwise ignored.}]

@racket[parameters] lists a layer's own parameters first and then each
child's, each group in field declaration order.  A parameter or child
reachable by more than one path, as when two fields hold the same layer,
is listed once, under the first path, so an optimizer steps it once;
the state dict keeps every path, as PyTorch's does, so a tied model
loads into an untied one.
@racket[init-body] runs sequentially, so the order in which parameters
draw from the RNG is the order of the assignments.

@racket[#:contract] exports the layer.  It provides @racket[name] under
@racket[contract-expr] and the predicate under a lowercase name, both via
@racket[contract-out], so a violation blames the calling module.  The
predicate's export name inserts a hyphen before each uppercase letter that
follows a lowercase letter or a digit, then downcases:
@racket[Linear] exports @racket[linear?], @racket[Conv2d] exports
@racket[conv2d?], @racket[MaxPool2d] exports @racket[max-pool2d?].
@racket[#:predicate] names the exported predicate instead.  Both names
are bound in the defining module, so @racket[contract-expr] may use the
lowercase one as its range.  The clause is allowed only at module
level.

@racketblock[
(define-layer Conv2d (kernel-size stride padding weight bias)
  #:contract (->* [exact-positive-integer? exact-positive-integer? pos-size/c]
                  [#:stride pos-size/c #:padding nonneg-size/c
                   #:bias? boolean?]
                  conv2d?)
  #:init (in-channels out-channels kernel-size
          #:stride [stride 1]
          #:padding [padding 0]
          #:bias? [bias? #t])
  (set! kernel-size (->2d kernel-size))
  (set! stride (->2d stride))
  (set! padding (->2d padding))
  (define kernel-dims
    (list out-channels in-channels (car kernel-size) (cadr kernel-size)))
  (set! weight (Parameter (kaiming-uniform kernel-dims)))
  (set! bias
        (and bias? (Parameter (uniform-init (list out-channels) -0.1 0.1))))
  #:forward (x)
  (conv2d x weight #:bias bias #:stride stride #:padding padding))
]

@racket[#:bias?] is @racket[#f] where a batch norm follows, as in
@racket[ResNet]: the normalization's shift subsumes the bias, so the
field holds @racket[#f] and no @tt{bias} entry reaches the state dict.

A container is a layer whose children arrive as a named collection
rather than one per field.  It builds them with
@racket[children-by-index] or @racket[children-by-key] and assigns the
result to a field; the entries register directly on the container, so
@racket[Sequential]'s parameters are @racket["0.weight"] and so on.  A
step may be a plain procedure such as @racket[relu], so a model can mix
layers with the functional interface:

@racketblock[
(define-layer Sequential (steps)
  #:contract (->* [] #:rest (or/c (list/c (listof step/c)) (listof step/c))
                  sequential?)
  #:init (#:rest ms)
  (set! steps (children-by-index (if (and (pair? ms) (list? (car ms)))
                                     (car ms)
                                     ms)))
  #:forward (x)
  (for/fold ([acc x]) ([m (in-layers steps)])
    (m acc)))
]

An invariant that relates two arguments is a @racket[->i] precondition
rather than a guard in the body:

@racketblock[
(define-layer SelfAttention (n-embd n-head wq wk wv wo)
  #:contract (->i ([n-embd exact-positive-integer?]
                   [n-head exact-positive-integer?])
                  #:pre (n-embd n-head) (zero? (remainder n-embd n-head))
                  [_ self-attention?])
  #:init (n-embd n-head)
  ...)
]

The library's own @racket[MultiheadAttention] states its @racket[#:heads]
invariant this way.

@racket[#:on-move] runs after @racket[to] has moved the layer, with every
field in scope, and only when the move actually rebound one of its
parameters or buffers, its children's included.  The device and dtype of
every tensor in the tree being moved are read once, before anything moves,
and compared afterwards, so a tensor shared with a sibling counts as moved
for both layers, whichever moved it.  @racket[to] is the identity when
nothing changes, so a loop that defensively moves a model to the device it
is already on runs the body not at all; a device round trip runs it twice,
once per move, which reading the placement after the fact could not
detect.  Bodies run children first, once per layer however often it appears
in the tree.  It is for state derived from where the tensors live --- a
cached layout, a handle onto their storage --- which a move invalidates:

@racketblock[
(define-layer Packed (weight packed)
  #:init (n)
  (set! weight (Parameter (randn n n)))
  (set! packed (box #f))
  #:on-move (set-box! packed #f)
  #:forward (x)
  (|@| x (or (unbox packed) (pack! packed weight))))
]

State that can check itself at the call needs no hook to stay correct:
@racket[LSTM] compares its weights' storage addresses with those its last
packing left, and counts its moves only to tell whether one ran during a
packing.

Without @racket[#:contract] nothing is exported; a layer local to a model
or a test needs no contract boundary.
}

@defform*[[(with-mode body ...+)
           (with-mode id body ...+)]]{
Allowed only inside a @racket[define-layer] @racket[#:forward] body.
Binds @racket[id], or @racket[mode] when no identifier is given, to the
instance's current mode, a @racket[mode/c] value, and evaluates
@racket[body].  The first form is the identifier-then-body one, so
@racket[(with-mode x)] evaluates @racket[x] with @racket[mode] bound.
The mode is read at each call, so a layer that flips between calls sees
the change.
}

@defthing[mode/c contract?]{
A layer's mode: @racket['train] or @racket['eval].
}

@defproc[(training? [mode mode/c]) boolean?]{
Whether @racket[mode] is @racket['train].
}

@defproc[(evaluating? [mode mode/c]) boolean?]{
Whether @racket[mode] is @racket['eval].
}

@deftogether[(@defproc[(BatchNorm2d [num-features exact-positive-integer?]
                                    [#:eps eps real? 1e-5]
                                    [#:momentum momentum real? 0.1])
                       batch-norm2d?]
              @defproc[(BatchNorm1d [num-features exact-positive-integer?]
                                    [#:eps eps real? 1e-5]
                                    [#:momentum momentum real? 0.1])
                       batch-norm1d?])]{
@tt{nn.BatchNorm2d} and @tt{nn.BatchNorm1d}: normalize each of
@racket[num-features] channels over the batch, scale and shift by a
learned @tt{weight} and @tt{bias}, and keep a @racket[Buffer] running
mean and variance that @racket[step!] does not touch --- the forward
updates them, in @racket['train] mode only, and @racket[eval!] switches
the normalization onto them.  @racket[BatchNorm2d] takes an
@tt{[N C H W]} batch and @racket[BatchNorm1d] takes @tt{[N C]} or
@tt{[N C L]}; another rank is a contract violation naming the layer.
The @tt{num-batches-tracked} buffer counts the @racket['train]-mode
forwards, whatever the momentum, in int64 as torch does.
}

@defproc[(Parameter [t tensor?]) Parameter?]{
Returns @racket[t] as a parameter: the same storage under a tensor subtype
that @racket[define-layer] registers, detached from any autograd graph
that produced @racket[t] and with @racket[requires-grad!] set, so a
parameter is always a leaf that @racket[backward!] populates.
}

@defproc[(Parameter? [v any/c]) boolean?]{
Recognizes the result of @racket[Parameter].  Every parameter is a
@racket[tensor?]; a plain tensor is not a parameter, however it was made.
}

@defproc[(Buffer [t tensor?]) Buffer?]{
Returns @racket[t] as a buffer: the same storage under a tensor subtype
that @racket[define-layer] registers among @racket[buffers], detached
from any autograd graph that produced @racket[t].
}

@defproc[(Buffer? [v any/c]) boolean?]{
Recognizes the result of @racket[Buffer].  A buffer follows its layer
through @racket[to]: it always changes device, and a floating-point buffer
also takes a dtype target; a plain tensor field does neither.
}

@defproc[(procedure->Layer [proc procedure?]
                          [#:parameters params (listof (cons/c child-name/c Parameter?)) '()]
                          [#:buffers bufs (listof (cons/c child-name/c Buffer?)) '()]
                          [#:children kids (listof (cons/c child-name/c layer?)) '()])
         layer?]{
Wraps @racket[proc] as a callable layer. Applying the layer passes its
positional and keyword arguments to @racket[proc] and preserves its return
values and exceptions.

The optional association lists register captured parameters, buffers, and
child layers. Names must be unique across all three lists and must not
contain dots. Parameters precede children's parameters in traversal order;
shared values are deduplicated by identity. Training and evaluation recurse
through registered children, as for @racket[define-layer].

Captures are not discovered automatically. In contrast to OCaml's
@tt{Layer.of_fn}, whose parameters belong to a separate variable store,
this wrapper owns its registered tree. Rebinding a captured variable does
not change that registration. The wrapper has a training mode of its own
that @racket[train!] and @racket[eval!] set, but @racket[proc] cannot read
it, so a mode-dependent step belongs in a registered child such as
@racket[Dropout].

@racketblock[
(define projection (Linear 32 32))
(define dropout (Dropout #:p 0.1))
(define block
  (procedure->Layer
   (lambda~> projection relu dropout)
   #:children (list (cons "projection" projection)
                    (cons "dropout" dropout))))
(eval! block)
]

For a stateless operation, use @racket[(procedure->Layer relu)].
}

@defproc[(children-by-index [layers (listof step/c)])
         Children?]{
Names @racket[layers] by position, @racket["0"], @racket["1"] and so on,
for a field of a @racket[define-layer] to splice in as children.  An
element that is a procedure but not a @racket[layer?] becomes a child
with no parameters that applies the procedure to its inputs, so it
keeps its index and appears in @racket[children] like any other.  A
tensor such a procedure closes over is neither a parameter nor a
buffer: nothing trains it or saves it, and it lives as long as the
model does.  A value meant to train belongs in a @racket[Parameter]
field of a @racket[define-layer], or in an explicit registration on
@racket[procedure->Layer].
}

@deftogether[(@defproc[(parameters-by-key
                        [entries (listof (cons/c child-name/c Parameter?))])
                       Parameters?]
              @defproc[(Parameters? [v any/c]) boolean?])]{
The parameter counterpart of @racket[children-by-key]: a field holding
one registers every entry as a parameter under the name paired with it,
and the field's own name is dropped.  For a layer whose parameters are
decided at construction rather than declared one per field --- a
recurrent stack naming its weights @tt{weight_ih_l0} through
@tt{bias_hh_l1_reverse} by its depth and direction --- this is what
@tt{register_parameter} in a loop does.  The same duplicate-name check
applies as to children.
}

@defproc[(children-by-key [entries (listof (cons/c child-name/c step/c))])
         Children?]{
Like @racket[children-by-index], with each child under the name paired
with it.  A layer's constructor raises if two of its children would
register under one name, or if two of its parameters or buffers,
however nested, would flatten to the same state-dict name.
}

@defthing[step/c contract?]{
What a container accepts as a step: @racket[(or/c layer? procedure?)].
}

@defthing[child-name/c contract?]{
A name a child registers under: one non-empty segment without a dot,
as with @tt{add_module}.
}

@defproc[(Children? [v any/c]) boolean?]{
Recognizes the result of @racket[children-by-index] and
@racket[children-by-key].
}

@defproc[(LayerList [layers (listof step/c)]) layer-list?]{
A layer whose children are @racket[layers], named by index and nothing
else.  Assigned to a field, it registers under the field name, so its
parameters are @racket["layers.0.weight"] and so on.  A layer list is
not applicable; iterate it with @racket[in-layers].
}

@defproc[(layer-list? [v any/c]) boolean?]{
Recognizes the result of @racket[LayerList].
}

@defproc[(LayerHash [entries (listof (cons/c child-name/c step/c))])
         layer-hash?]{
A layer whose children are @racket[entries], each under its name, in the
order given.  Assigned to a field @racket[parts], a child @racket["enc"]
has parameters @racket["parts.enc.weight"] and so on.  A layer hash is
not applicable; reach a child with @racket[child-ref] or iterate with
@racket[in-layers].
}

@defproc[(layer-hash? [v any/c]) boolean?]{
Recognizes the result of @racket[LayerHash].
}

@defproc*[([(Sequential [step step/c] ...) sequential?]
           [(Sequential [steps (listof step/c)]) sequential?])]{
A layer that applies each step to the previous step's result.  The
steps are its children, named by index, so its parameters are
@racket["0.weight"] and so on.  The steps are given either as arguments
or as one list, so a model may build them with @racket[for/list].
}

@defproc[(sequential? [v any/c]) boolean?]{
Recognizes the result of @racket[Sequential].
}

@defproc[(in-layers [v (or/c Children? layer?)]) sequence?]{
A sequence of the children of @racket[v], in order, for use in
@racket[for] forms: the entries of a @racket[Children?] value, or the
registered children of a layer.  Unlike @racket[children], a layer
listed more than once is yielded each time, so a tied block in a
@racket[Sequential] applies as many times as it is listed.
}

@defproc[(child-ref [m layer?] [name string?]) (or/c layer? #f)]{
The direct child of @racket[m] registered as @racket[name], or
@racket[#f].
}

@defproc[(children [m layer?]) (listof layer?)]{
The direct children of @racket[m], in registration order, each listed
once however many fields hold it.  A @racket[LayerList] counts as one
child; its own children are reached through it.
}

@defproc[(named-children [m layer?]) (listof (cons/c string? layer?))]{
The direct children of @racket[m] with the names they registered under.
}

@defproc[(set-mode! [m layer?] [mode mode/c]) layer?]{
Sets the mode of @racket[m] and of every layer reachable through its
children, and returns @racket[m].
}

Every layer satisfies @racket[to-able?]: @racket[gen:layer] derives
@racket[prop:to], so @racket[(to m 'cuda)] moves each of
@racket[(parameters m)] and @racket[(buffers m)] in place, keeps every
parameter object and its gradient, and returns @racket[m].  A hand-written
@racket[gen:layer] implementation gets this for whatever its
@racket[layer-parameters] and @racket[layer-buffers] report.  See
@racket[to] for the rules on optimizer state and plain fields.

@defproc[(train! [m layer?]) layer?]{
@racket[(set-mode! m 'train)].
}

@defproc[(eval! [m layer?]) layer?]{
@racket[(set-mode! m 'eval)].
}

@defproc[(layer-mode [m layer?]) mode/c]{
The mode of @racket[m] itself.  A layer's mode is its own:
@racket[eval!] on a child does not change its parent's answer.  A
hand-written @racket[gen:layer] implementation that defines no mode
methods is stateless and reports @racket['train].
}

@defproc[(layer-training? [m layer?]) boolean?]{
@racket[(training? (layer-mode m))].
}

@defproc[(layer-set-mode! [m layer?] [mode mode/c]) void?]{
The @racket[gen:layer] method behind @racket[set-mode!]: sets
@racket[m]'s own mode and recurses into its children.  A hand-written
layer that keeps a mode of its own defines this method and
@racket[layer-mode]; @racket[call-with-mode] restores such a layer
through them.  A layer that defines neither is stateless.
}

@defproc[(call-with-mode [m layer?] [mode mode/c] [thunk (-> any)]) any]{
Records the mode of every layer reachable from @racket[m], sets them all
to @racket[mode], calls @racket[thunk], and restores each layer's own
recorded mode, whether @racket[thunk] returns or raises.  A tree whose
layers were in mixed modes comes back exactly as it was.
}

@defproc[(call-with-eval-mode [m layer?] [thunk (-> any)]) any]{
@racket[(call-with-mode m 'eval thunk)].
}

@defform[(in-mode m mode body ...+)]{
@racket[(call-with-mode m mode (lambda () body ...))].
}

@defform[(in-eval-mode m body ...+)]{
@racket[(call-with-mode m 'eval (lambda () body ...))].
}

@defproc[(ema [model layer?] [average layer?]
              [#:decay decay (real-in 0 1) 0.9999])
         ema?]{
An exponential moving average of @racket[model]'s parameters, kept in
@racket[average]: a second layer of the same architecture, built fresh by
the caller, whose parameters are overwritten with the model's on
construction. Passing the model itself, a layer sharing a parameter
object or a parameter's storage with it, or one on another device or
dtype is a contract violation; a model moved with @racket[to] needs its
average moved the same way. Buffers are neither copied nor averaged, as
PyTorch's @tt{AveragedModel} leaves them by default; the average keeps the buffers it was built with. A diffusion model sampled from its averaged weights rather
than its latest ones gives markedly cleaner images, the reason DDPM
training keeps one; the default decay is that paper's.
}

@defproc[(ema-update! [e ema?]) void?]{
Moves every averaged parameter to @racket[decay] times itself plus
@racket[(- 1 decay)] times the model's, under @racket[with-no-grad]. The
first update copies instead of averaging, as PyTorch's
@tt{AveragedModel} does, so an average built before training tracks the
trained weights rather than the initial draw. One native call updates
every parameter, @tt{torch._foreach_lerp_}, as @tt{get_ema_multi_avg_fn}
does.
}

@defproc[(ema-average [e ema?]) layer?]{
The averaged layer, the one to evaluate with.
}

@defproc[(ema-decay [e ema?]) (real-in 0 1)]{
The decay @racket[e] was built with.
}

@defproc[(ema? [v any/c]) boolean?]{
Whether @racket[v] is an average built by @racket[ema].
}

@section[#:tag "layer-interface"]{The layer interface}

Every layer, whether from @racket[define-layer] or written by hand,
implements @racket[gen:layer]. A hand-written layer needs only a
@racket[layer-forward] method; the collection methods have empty
fallbacks, and the containers reach every tensor by walking
@racket[layer-named-children].

Every layer is a procedure, and applying it is the one way to call it:
@racket[gen:layer] derives @racket[prop:procedure] for each structure that
implements it, so applying a layer reaches its @racket[layer-forward]
method through one entry point. That is where the return of an outermost
layer call under @racket[with-no-grad] collects (see
@racket[native-collect-at-troughs]), so a hand-written layer gets it the
same way a @racket[define-layer] one does. A structure that implements
@racket[gen:layer] and sets @racket[prop:procedure] itself is rejected
when it is defined. Inside a @racket[#:methods gen:layer] block the name
@racket[layer-forward] is the method being defined, so a layer calls its
children by applying them. A generic method takes no keyword arguments, so
a hand-written layer applied with one is refused, naming
@racket[layer-forward]; a forward with keyword inputs belongs in
@racket[define-layer] or @racket[procedure->Layer].

@racketblock[
(struct Twice (wrapped)
  #:methods gen:layer
  [(define (layer-forward self . inputs)
     (define wrapped (Twice-wrapped self))
     (wrapped (apply wrapped inputs)))
   (define (layer-named-children self)
     (list (cons "wrapped" (Twice-wrapped self))))])
]

@defthing[gen:layer any/c]{
The generic interface, with methods @racket[layer-forward],
@racket[layer-parameters], @racket[layer-named-parameters],
@racket[layer-buffers], @racket[layer-named-buffers],
@racket[layer-named-children], @racket[layer-own-tensors],
@racket[layer-mode], @racket[layer-set-mode!] and
@racket[layer-rebuild-method]. A structure implements it with
@racket[#:methods]; it derives @racket[prop:to], so every layer is
@racket[to-able?], and @racket[prop:procedure], so every layer applies to
its inputs. @racket[define-layer]'s @racket[#:forward] clause supplies the
@racket[layer-forward] method.}

@deftogether[(@defproc[(layer-parameters [m layer?]) (listof tensor?)]
              @defproc[(layer-buffers [m layer?]) (listof tensor?)])]{
The tensors the layer itself owns, without walking its children;
@racket[parameters] and @racket[buffers] are the recursive collectors.
Both default to the empty list.}

@deftogether[(@defproc[(layer-named-parameters [m layer?] [prefix string?])
                       (listof (cons/c string? tensor?))]
              @defproc[(layer-named-buffers [m layer?] [prefix string?])
                       (listof (cons/c string? tensor?))]
              @defproc[(layer-named-children [m layer?])
                       (listof (cons/c string? layer?))])]{
The named forms: the layer's own parameters and buffers under
@racket[prefix], and its child layers by field name, which is how
@racket[named-parameters] builds the dotted paths. Each defaults to the
empty list, so a hand-written layer that names nothing still walks.}

@deftogether[(@defproc[(buffers [m layer?]) (listof tensor?)]
              @defproc[(named-buffers [m layer?] [prefix string? ""])
                       (listof (cons/c string? tensor?))])]{
Every @racket[Buffer] in the layer tree, and the same paired with dotted
paths, as @racket[parameters] and @racket[named-parameters] do for
parameters. Buffers move with the layer under @racket[to] and are saved
by @racket[save-state!], but no optimizer updates them: running
statistics, masks, position tables.}

@subsection[#:tag "layer-copy"]{Copying layers}

@defproc[(layer-copy [m layer?]) layer?]{
A deep copy of @racket[m], PyTorch's @tt{copy.deepcopy(module)}: a layer
of the same kind and configuration whose parameters and buffers are fresh
tensors holding the same values, on the same device and with the same
dtype, each @racket[Parameter] keeping whether it requires gradients.
Child layers are copied the same way, all the way down, and every layer of
the copy starts in its original's mode. Nothing is drawn from the random
stream.

The copy shares nothing that training changes: an optimizer stepping one
leaves the other where it was, and moving one with @racket[to] leaves the
other on its device. Gradients are not copied. Plain fields are copied all
the way down: pairs, vectors, boxes, mutable strings and byte strings, and
hashes, a hash's keys included, each keeping its mutability and a hash its
comparison and weakness. Anything else a field holds is shared: a number, a
procedure, an immutable string, and a structure other than a layer, prefab
and transparent ones included.

Sharing and cycles follow Python's @tt{copy.deepcopy}: a value reached twice
in @racket[m], as tied weights are, is one value in the copy, a cycle is
copied to a cycle, an immutable value holding nothing to copy is shared, and
a weak or ephemeron hash shares its keys.

@racket[layer-copy] raises @racket[exn:fail:contract] on a cycle made only of
immutable values, which Python cannot build, and on a cycle back into a
hand-written layer whose @racket[layer-rebuild-method] has not returned. It
also raises where an @racket[equal?]-based hash cannot be copied: a key
that reaches its own table, a key that reaches a mutable @racket[equal?]-based
hash whose own keys reach it (both can hang @racket[equal-hash-code]), and keys
that copy to @racket[equal?] keys or were part-built when an immutable hash
was copied. Only the values @racket[layer-copy] walks are checked; a key
whose own @racket[equal?] or hash method, as a @racketmodname[racket/set] set
has, reaches its table can hang the copy as it can hang the original.

Every layer @racket[define-layer] builds can be copied, the built-in ones
included, and so can a @racket[procedure->Layer] layer with no
parameters, buffers or children. One with them is refused, since its
procedure reads the original's tensors. A hand-written layer is copied
through its @racket[layer-rebuild-method], and refused when it has none.

@torch-examples[
(manual-seed! 0)
(define net (Sequential (Linear 2 3) relu (Linear 3 1)))
(define twin (layer-copy net))
(equal? (map car (named-parameters twin)) (map car (named-parameters net)))
(eq? (car (parameters twin)) (car (parameters net)))
(define x (randn 4 2))
(equal? (tensor->list (twin x)) (tensor->list (net x)))
(with-no-grad (copy! (car (parameters net)) (zeros 1)))
(equal? (tensor->list (twin x)) (tensor->list (net x)))
]}

@defproc[(layer-rebuild [m layer?]
                        [child (-> string? layer? layer?)]
                        [tensor (-> tensor? tensor?)])
         layer?]{
Rebuilds @racket[m], as @racket[layer-copy] does, with the callbacks given.
The result is a new layer of @racket[m]'s kind and configuration, in its
mode. Each child @racket[c] registered under @racket[name] becomes
@racket[(child name c)]. Each tensor, its own parameters and buffers and
those in its plain fields, becomes @racket[(tensor _t)]. Plain fields are
rebuilt as @racket[layer-copy] copies them. It does not recurse by itself:
@racket[child] decides what each child becomes.

@racket[layer-copy] passes a @racket[child] and a @racket[tensor] that
remember what they have copied, so shared values stay shared. A call given
@racket[layer-copy]'s @racket[child] joins that copy. A call made while a
@racket[layer-rebuild] has not returned joins that one when its
@racket[child] and @racket[tensor] are @racket[equal-always?] to that one's,
so contract wrappers and impersonators count as the same procedures; when
it runs on the same thread; and unless it is made inside a
@racket[layer-copy] that has not returned. Any other call, a
@racket[layer-copy] included, makes a copy of its own. Within one copy, a
layer reached twice is rebuilt once, and a cycle back into a rebuild that
has not returned raises @racket[exn:fail:contract], naming the layer. A
cycle made only of @racket[define/generic] calls on hand-written layers is
never checked (see below). The rebuild may see part-built copies of containers and
@racket[define-layer] layers on a cycle.

A hand-written layer is rebuilt through the @racket[gen:layer] method
@racket[layer-rebuild-method], which takes the same arguments. Its body
passes each child to @racket[child] or to @racket[layer-rebuild], and
returns a new layer. A @racket[define/generic] of
@racket[layer-rebuild-method] applied to a hand-written layer runs its body
directly and skips the memo, as a direct @tt{__deepcopy__} call does in
Python; applied to a @racket[define-layer] layer it uses the memo. A cycle
of such direct calls never returns: where Python raises
@tt{RecursionError}, the rebuild recurses until memory runs out.

A child callback may be used by one
thread a rebuild starts while the rebuild waits; a second thread at once, a
use after @racket[layer-copy] returns, and any use after a rebuild raised or
was killed raise @racket[exn:fail:contract], except a thread killed inside
the copy's lock, which leaves the copy waiting. A @racket[child] that answers
some children with other layers rebuilds the tree with those leaves replaced,
and raises when two keys of one hash, of any comparison, are replaced by keys
that comparison equates.

@racket[define-layer] supplies @racket[layer-rebuild-method]. A hand-written
layer that should be copyable defines it in its @racket[#:methods gen:layer]
block, returning a new structure of its own:

@racketblock[
(struct Scaled (weight)
  #:methods gen:layer
  [(define (layer-forward self . inputs)
     (* (car inputs) (Scaled-weight self)))
   (define (layer-parameters self)
     (list (Scaled-weight self)))
   (define (layer-rebuild-method self child tensor)
     (Scaled (tensor (Scaled-weight self))))])
]

Without it, @racket[layer-copy] refuses the layer, naming the method.}

@section[#:tag "optimizers"]{Optimizers and schedules}

An optimizer holds a list of parameters and answers to @racket[step!] and
@racket[zero-grads!]; every one keeps its state in place on the parameter's
device and dtype, as the #138 Adam does, and follows a parameter moved with
@racket[to]. The learning rate is the one setting that varies during
training, so every optimizer exposes it through @racket[learning-rate] and
@racket[set-learning-rate!], which is what a schedule writes.

Each built-in optimizer has up to three implementations of one update. By
default, @racket[#:foreach? #t], a steady step makes a fixed number of native
calls whatever the number of parameters: torch's @tt{_foreach_*} kernels, one
call per stage of the update over the parameters grouped by device and dtype,
as @tt{foreach=True}. The first step, the step that first sees a parameter's
gradient, and the first step after a move make calls per parameter, to create
or move its state. @racket[#:foreach? #f] applies the same operations one
parameter at a time, @tt{foreach=False}; on the CPU the two give the same
bits. @racket[#:fused? #t], for @racket[sgd], @racket[adam] and
@racket[adamw], makes the update one kernel per group, @tt{fused=True}, and
rounds differently within float tolerance. The foreach update of
@racket[adam], @racket[adamw], @racket[rmsprop], and of @racket[sgd] with
Nesterov momentum or weight decay, keeps one scratch tensor per parameter
beside its state, and that of @racket[rmsprop] with weight decay a second.
No step writes a gradient.

@torch-examples[
(manual-seed! 0)
(define net (Linear 4 2))
(define twin (layer-copy net))
(define x (randn 8 4))
(define (train! m opt) (zero-grads! opt) (backward! (sum (m x))) (step! opt))
(train! net (adam (parameters net)))
(train! twin (adam (parameters twin) #:foreach? #f))
(equal? (map tensor->list (parameters net)) (map tensor->list (parameters twin)))
]

@defproc[(sgd [params (or/c (listof tensor?) (non-empty-listof param-group?))]
              [#:lr lr (>=/c 0)]
              [#:momentum momentum (>=/c 0) 0]
              [#:nesterov? nesterov? boolean? #f]
              [#:weight-decay weight-decay (>=/c 0) 0]
              [#:foreach? foreach? boolean? #t]
              [#:fused? fused? boolean? #f])
         sgd?]{
@tt{torch.optim.SGD}: with @racket[momentum] the update blends into a
buffer, copied from the first gradient and thereafter @racket[momentum]
times itself plus the gradient; with @racket[nesterov?] the update looks
one blend ahead, which requires a momentum; @racket[weight-decay] adds that
multiple of the parameter to the gradient before either, torch's L2 form.
@racket[foreach?] and @racket[fused?] choose the implementation;
@racket[fused?] requires floating-point parameters and excludes an explicit
@racket[#:foreach? #t].
}

@defproc[(adam [params (or/c (listof tensor?) (non-empty-listof param-group?))]
               [#:lr lr (>=/c 0) 1e-3]
               [#:beta1 beta1 real? 0.9]
               [#:beta2 beta2 real? 0.999]
               [#:eps eps real? 1e-8]
               [#:weight-decay weight-decay (>=/c 0) 0]
               [#:foreach? foreach? boolean? #t]
               [#:fused? fused? boolean? #f])
         adam?]{
@tt{torch.optim.Adam} with bias correction, counted per parameter over the
steps it had a gradient for; @racket[weight-decay] is the L2 form applied
to the gradient, as there, not AdamW's decoupled one.
@racket[foreach?] and @racket[fused?] choose the implementation;
@racket[fused?] requires floating-point parameters and excludes an explicit
@racket[#:foreach? #t].
}

@defproc[(adamw [params (or/c (listof tensor?) (non-empty-listof param-group?))]
                [#:lr lr (>=/c 0) 1e-3] [#:beta1 beta1 real? 0.9]
                [#:beta2 beta2 real? 0.999] [#:eps eps real? 1e-8]
                [#:weight-decay weight-decay (>=/c 0) 1e-2]
                [#:foreach? foreach? boolean? #t] [#:fused? fused? boolean? #f])
         adamw?]{
@tt{torch.optim.AdamW}: @racket[adam]'s update with the decay decoupled, each
parameter first scaled by @racket[(- 1 (* lr weight-decay))] and the moments
taken of the gradient alone. The decay applies to every parameter in
@racket[params]. An AdamW optimizer is also @racket[adam?], as
@tt{torch.optim.AdamW} subclasses @tt{Adam}.
}

@defproc[(rmsprop [params (or/c (listof tensor?) (non-empty-listof param-group?))]
                  [#:lr lr (>=/c 0) 1e-2]
                  [#:alpha alpha (>=/c 0) 0.99]
                  [#:eps eps (>=/c 0) 1e-8]
                  [#:weight-decay weight-decay (>=/c 0) 0]
                  [#:momentum momentum (>=/c 0) 0]
                  [#:foreach? foreach? boolean? #t])
         rmsprop?]{
@tt{torch.optim.RMSprop}, uncentered: a running average of the squared
gradient decayed by @racket[alpha], the parameter moved by the gradient over
that average's root plus @racket[eps]; with @racket[momentum] the move
accumulates into a buffer that starts at zero. ATen has no fused RMSprop
kernel.
}

@deftogether[(@defproc[(sgd? [v any/c]) boolean?]
              @defproc[(adam? [v any/c]) boolean?]
              @defproc[(adamw? [v any/c]) boolean?]
              @defproc[(rmsprop? [v any/c]) boolean?]
              @defproc[(optimizer? [v any/c]) boolean?])]{
The optimizer predicates; @racket[optimizer?] holds of every optimizer and
of every schedule.
}

@defthing[gen:optimizer any/c]{
The interface every optimizer and schedule implements, a subclass of
@tt{torch.optim.Optimizer}. A structure implements it with @racket[#:methods] and
must define @racketidfont{optimizer-step!}, one update, and
@racketidfont{optimizer-parameters}, the tensors it updates; leaving either out is an
error when the structure is defined. Such an optimizer has one parameter group and no
hyperparameters: @racket[step!], @racket[zero-grads!] and @racket[fit], with clipping,
accumulation and @racket[grad-scaler], accept it; @racket[learning-rate] and the
schedules reject it.

@torch-examples[
(struct plain-sgd (params lr)
  #:methods gen:optimizer
  [(define (optimizer-parameters opt) (plain-sgd-params opt))
   (define (optimizer-step! opt)
     (with-no-grad
       (for ([p (in-list (plain-sgd-params opt))] #:when (has-grad? p))
         (copy! p (- p (* (plain-sgd-lr opt) (grad p)))))))])
(define w (requires-grad! (ones 2)))
(define opt (plain-sgd (list w) 0.5))
(backward! (sum (* w w)))
(step! opt)
w
(param-group-count opt)
]}

@defproc[(step! [opt optimizer?]) void?]{
Applies one update to every parameter that has a gradient, under
@racket[with-no-grad]; on a schedule, advances it and writes its rate.

A step of one of the built-in optimizers logs a @racket['debug] event on
the topic @racket['rktorch-step] when a receiver listens for one. Its data
is @racket[(vector _id _ms _gc-ms _host-ms)]: the optimizer's
@racket[eq-hash-code], @racket[(current-inexact-monotonic-milliseconds)] and
@racket[(current-gc-milliseconds)] as the step ends, and
@racket[(current-inexact-monotonic-milliseconds)] as the host finishes it.
While a receiver listens, the step waits between the two clocks for every
accelerator holding one of its parameters to finish it. A schedule's step
logs nothing.
}

@defproc[(zero-grads! [opt optimizer?]
                      [#:set-to-none? set-to-none? boolean? #t])
         void?]{
Drops the gradient of every parameter, @tt{optimizer.zero_grad()}: until
the next @racket[backward!] a parameter has no gradient, and
@racket[has-grad?] is @racket[#f]. With @racket[#:set-to-none? #f], zeroes
each gradient in place, @tt{optimizer.zero_grad(set_to_none=False)}.
}

@deftogether[(@defproc[(learning-rate [opt lr-optimizer/c]
                                       [#:group group exact-nonnegative-integer? 0])
                        real?]
              @defproc[(set-learning-rate! [opt lr-optimizer/c] [lr (>=/c 0)]
                                           [#:group group
                                            (or/c #f exact-nonnegative-integer?) #f])
                       void?])]{
The learning rate the next @racket[step!] will use; on a schedule, its
optimizer's. Without @racket[#:group], @racket[learning-rate] reads group 0
and @racket[set-learning-rate!] writes every group; a schedule scales each
group from that group's initial rate.
}

@defthing[lr-optimizer/c flat-contract?]{
An optimizer or schedule with a learning rate: every optimizer of this library and
every schedule, and no @racket[gen:optimizer] of one's own. The rate readers take a
schedule; the schedules below take an optimizer only, as
@tt{LRScheduler} raises @tt{TypeError} for anything not an @tt{Optimizer}.
}

A schedule wraps an optimizer and answers to @racket[step!] like one: the
rate for step 0 is written at construction, and each @racket[step!] on the
schedule advances its count and writes the rate for it, so a training loop
steps the optimizer and then the schedule as in PyTorch. The rates are the
step-by-step forms of @tt{torch.optim.lr_scheduler}'s constructors of the
same names, each step scaling the rate the group holds, so chained and
sequential schedules compose as there; they are pinned against
@tt{get_last_lr()} step for step.

@racketblock[
(define opt (sgd (parameters net) #:lr 0.1 #:momentum 0.9 #:weight-decay 5e-4))
(define schedule (one-cycle-lr opt #:max-lr 0.1 #:total-steps (* epochs batches)))
(for* ([epoch (in-range epochs)] [(xb yb) (in-dataloader loader)])
  (zero-grads! opt)
  (backward! (cross-entropy (net xb) yb))
  (step! opt)
  (step! schedule))
]

@defproc[(step-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                  [#:step-size step-size exact-positive-integer?]
                  [#:gamma gamma real? 0.1])
         scheduler?]{
The base rate times @racket[gamma] to the power of the number of whole
@racket[step-size] periods elapsed.
}

@defproc[(multi-step-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                        [#:milestones milestones (listof exact-nonnegative-integer?)]
                        [#:gamma gamma real? 0.1])
         scheduler?]{
The base rate times @racket[gamma] once per milestone reached.
}

@defproc[(exponential-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                         [#:gamma gamma real?])
         scheduler?]{
The base rate times @racket[gamma] to the power of the step.
}

@defproc[(cosine-annealing-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                              [#:t-max t-max exact-positive-integer?]
                              [#:eta-min eta-min real? 0])
         scheduler?]{
Half a cosine from the base rate at step 0 to @racket[eta-min] at
@racket[t-max], and back up beyond it.
}

@defproc[(linear-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                    [#:start-factor start-factor (and/c (>/c 0) (<=/c 1)) 1/3]
                    [#:end-factor end-factor (real-in 0 1) 1]
                    [#:total-iters total-iters exact-positive-integer? 5])
         scheduler?]{
The base rate scaled from @racket[start-factor] to @racket[end-factor]
linearly over @racket[total-iters] steps, and held there: the warmup.
}

@defproc[(one-cycle-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                       [#:max-lr max-lr (>/c 0)]
                       [#:total-steps total-steps exact-positive-integer?]
                       [#:pct-start pct-start (and/c (>=/c 0) (</c 1)) 0.3]
                       [#:div-factor div-factor (>/c 0) 25]
                       [#:final-div-factor final-div-factor (>/c 0) 1e4])
         scheduler?]{
@tt{OneCycleLR} with cosine annealing: from @racket[max-lr] over
@racket[div-factor] up to @racket[max-lr] over the first @racket[pct-start]
of @racket[total-steps], then down to the initial rate over
@racket[final-div-factor]. Stepping past @racket[total-steps] is an error,
as there. The base rate of @racket[opt] is not used. Momentum is left
alone, where PyTorch's default cycles it; pass @tt{cycle_momentum=False}
to reproduce this schedule there. A @racket[pct-start] of 1 would put the
peak at the last step and leave the descent no steps to spread over, so
the contract excludes it.

As in torch, the schedule writes @tt{initial_lr}, @tt{max_lr} and @tt{min_lr}
into every group of @racket[opt] and reads each step's rate from them, and its
state keeps @tt{total_steps} and the phases, so a schedule rebuilt with other
arguments follows the saved cycle once both states are loaded. When no group of
a loaded state holds all three, the next step gives every group those of the
last one-cycle built on @racket[opt], as the unbroken run has them, where
torch's raises. When only some do, the next step raises, as torch's does; so
does one with a group that joined since that one-cycle and lacks them.
}

@defproc[(lambda-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                    [factor (-> exact-nonnegative-integer? real?)])
         scheduler?]{
The base rate times @racket[(factor step)].
}

@defproc[(chained-scheduler [schedulers (non-empty-listof scheduler?)]) scheduler?]{
@tt{ChainedScheduler}: each @racket[step!] steps every schedule in order, each
scaling the rate the previous one wrote. The schedules must wrap one
optimizer.
}

@defproc[(sequential-lr [opt (and/c lr-optimizer/c (not/c scheduler?))]
                        [schedulers (non-empty-listof scheduler?)]
                        [#:milestones milestones (listof exact-nonnegative-integer?)])
         scheduler?]{
@tt{SequentialLR}: the i-th schedule runs from milestone i−1; at a milestone
the next starts from its own step 0. The milestones are searched as
@tt{bisect_right} searches them, unsorted ones included, so the schedule a
milestone of 0 selects takes the construction step. Every schedule wraps
@racket[opt], and there is one milestone fewer than schedules. Schedules all
built before a group joined @racket[opt] are a contract violation unless the
group has an @tt{initial_lr}, from a schedule built since or a loaded state. A
warm restart keeps the phase it had reached, as
@tt{_update_lr(0)} does in PyTorch. A chained or sequential schedule has no
step 0 to restart at, so one placed after the first raises at its milestone,
as PyTorch's does.

@torch-examples[
(define opt (sgd (list (Parameter (zeros 1))) #:lr 0.1))
(define warm (linear-lr opt #:start-factor 0.1 #:total-iters 3))
(define cool (cosine-annealing-lr opt #:t-max 3))
(define s (sequential-lr opt (list warm cool) #:milestones '(3)))
(cons (learning-rate opt) (for/list ([_ (in-range 6)]) (step! s) (learning-rate opt)))
]
}

@defproc[(cosine-annealing-warm-restarts [opt (and/c lr-optimizer/c (not/c scheduler?))]
                                         [#:t-0 t-0 exact-positive-integer?]
                                         [#:t-mult t-mult exact-positive-integer? 1]
                                         [#:eta-min eta-min real? 0])
         scheduler?]{
@tt{CosineAnnealingWarmRestarts}: cosine annealing restarted every period,
the first @racket[t-0] steps long and each next one @racket[t-mult] times the
last.
}

@deftogether[(@defproc[(scheduler? [v any/c]) boolean?]
              @defproc[(scheduler-step-count [s scheduler?]) exact-nonnegative-integer?]
              @defproc[(scheduler-rate [s scheduler?]
                                       [#:group group exact-nonnegative-integer? 0])
                       real?]
              @defproc[(scheduler-optimizer-of [s scheduler?]) optimizer?])]{
A schedule, its step index (@tt{last_epoch}, never below 0; a chain counts
its own steps from 0, where PyTorch's has none), the rate it last wrote to its optimizer, and that
optimizer. @racket[scheduler-rate] is
@tt{get_last_lr()}: it reports the rate written at construction or by the
last @racket[step!], and does not call a @racket[lambda-lr] factor again;
@racket[#:group] is @tt{get_last_lr()[group]}, a contract violation for a group
that joined since that step.
}

@subsection[#:tag "param-groups"]{Parameter groups}

@defproc[(param-group [params (listof tensor?)]
                      [#:lr lr (>=/c 0) @#,elem{inherited}]
                      [#:weight-decay weight-decay (>=/c 0) @#,elem{inherited}]
                      [#:momentum momentum (>=/c 0) @#,elem{inherited}]
                      [#:nesterov? nesterov? boolean? @#,elem{inherited}]
                      [#:beta1 beta1 real? @#,elem{inherited}]
                      [#:beta2 beta2 real? @#,elem{inherited}]
                      [#:eps eps real? @#,elem{inherited}]
                      [#:alpha alpha (>=/c 0) @#,elem{inherited}])
         param-group?]{
An entry of @tt{param_groups}: @racket[params] with the hyperparameters that
differ from the optimizer's keywords; an omitted keyword inherits. Every
optimizer takes a list of these in place of a parameter list; a parameter in
two groups, or a keyword the optimizer lacks, is a contract violation.
@racket[foreach?] and @racket[fused?] stay optimizer-wide.
}

@deftogether[(@defproc[(param-group? [v any/c]) boolean?]
              @defproc[(param-group-params [g param-group?]) (listof tensor?)]
              @defproc[(param-group-hyperparameters [g param-group?])
                       (hash/c symbol? (or/c real? boolean?) #:immutable #t)]
              @defthing[hyperparameter-key/c contract?])]{
A parameter group, its parameters and the hyperparameters it sets, and the
keys a group can set: @racket['lr], @racket['weight-decay],
@racket['momentum], @racket['nesterov?], @racket['beta1], @racket['beta2],
@racket['eps] and @racket['alpha].
}

@defproc[(weight-decay-param-groups [model layer?]
                                    [#:weight-decay weight-decay (or/c #f (>=/c 0)) #f]
                                    [#:skip skip (listof string?) '("cls-token" "pos-embed")])
         (list/c param-group? param-group?)]{
The trainable parameters of @racket[model] split for decoupled weight decay:
rank above 1 and not named in @racket[skip] first, then the rest with weight
decay 0 (biases, norms, the CLS token, position embeddings). A name matches
@racket[skip] by its last dotted segment. Frozen parameters are left out, and
both groups are returned even when one is empty. The first group sets
@racket[#:weight-decay] only when it is given.

@torch-examples[
(manual-seed! 0)
(define net (Sequential (Linear 4 8) (LayerNorm 8) (Linear 8 2)))
(define opt (adamw (weight-decay-param-groups net #:weight-decay 0.05)))
(param-group-count opt)
(map (lambda (g) (length (param-group-params g))) (optimizer-param-groups opt))
(param-group-ref opt 1 'weight-decay)
(param-group-set! opt 0 'lr 2e-3)
(list (learning-rate opt #:group 0) (learning-rate opt #:group 1))
]
}

@deftogether[(@defproc[(param-group-count [opt optimizer?]) exact-positive-integer?]
              @defproc[(optimizer-param-groups [opt optimizer?]) (listof param-group?)]
              @defproc[(param-group-ref [opt optimizer?] [i exact-nonnegative-integer?]
                                        [key hyperparameter-key/c])
                       (or/c real? boolean?)]
              @defproc[(param-group-set! [opt optimizer?] [i exact-nonnegative-integer?]
                                         [key hyperparameter-key/c] [v (or/c real? boolean?)])
                       void?])]{
@tt{len(opt.param_groups)}, a snapshot of them with every key filled, and
@tt{opt.param_groups[i][key]} read and written. A written value is used from
the next @racket[step!]. An index past the last group, a key the optimizer
lacks, and a value outside that key's keyword contract are contract
violations. On a schedule, its optimizer's.
}

@defproc[(add-param-group! [opt lr-optimizer/c] [group param-group?]) void?]{
PyTorch's @tt{Optimizer.add_param_group}. A hyperparameter @racket[group] omits
takes the optimizer's keyword. A parameter the optimizer already has or
@racket[group] repeats, one that is not floating-point, and a hyperparameter the
optimizer lacks or its constructor refuses are contract violations. A schedule
built earlier continues the new group from its rate, except @racket[lambda-lr],
@racket[cosine-annealing-warm-restarts] and @racket[one-cycle-lr], whose next
@racket[step!] raises, as in PyTorch.
@racket[cosine-annealing-lr] raises too at the step after @racket[#:t-max], and
@racket[sequential-lr] at its next milestone.

@torch-examples[
(define body (Linear 4 4))
(define head (Linear 4 2))
(define opt (sgd (parameters head) #:lr 0.1))
(add-param-group! opt (param-group (parameters body) #:lr 0.01))
(for/list ([i (param-group-count opt)]) (learning-rate opt #:group i))]}

@section{Checkpoints}

@defproc[(state-dict [model layer?]) (listof (cons/c string? tensor?))]{
The model's parameters and then its buffers, each under its dotted path, in
the order of @tt{nn.Module.state_dict}.  Every registered path is kept, so a
tensor shared by two fields appears under both names.
}

@defproc[(save-state! [model layer?] [path path-string?]) void?]{
Writes @racket[(state-dict model)] to @racket[path] in the safetensors
layout: an 8-byte little-endian header length, a JSON header giving each
entry's @tt{dtype}, @tt{shape} and @tt{data_offsets}, then the tensors'
bytes, little-endian.  Entries are typed @tt{F32}, @tt{F64}, @tt{F16},
@tt{BF16}, @tt{I64}, @tt{I32}, @tt{I16}, @tt{I8}, @tt{U8} or @tt{BOOL}, and every
value is written exactly, a @racket['float64] tensor included.  A tensor of any
other dtype is refused
with the name of its entry.
}

@defproc[(load-state! [model layer?]
                      [path path-string?]
                      [#:strict? strict? boolean? #t]
                      [#:rename rename (-> string? (or/c string? #f)) values])
         any]{
Copies the entries of the checkpoint at @racket[path] into
@racket[model]'s parameters and buffers, in place and outside the autograd
tape, as @tt{load_state_dict} does.  A loaded value takes the dtype and
device of the tensor it lands in.

The file is checked against the model before anything is copied.  With
@racket[strict?], a key the model has and the file lacks, or the file has
and the model lacks, is an error, and the one error names every such key;
a strict load returns @|void-const|.  Without it, the entries the two
share are loaded and the result is two values: the missing keys in the
model's order and the unexpected keys in alphabetical order.  An entry
whose shape differs from the model's is an error in either mode, reported
per key with both shapes, because equal element counts do not make shapes
equal.  So is an entry with a dtype tag outside the list above, or whose
@tt{data_offsets} do not span exactly the bytes its dtype and shape need
inside the file, so a damaged checkpoint leaves the model as it was.
The entries are then read one at a time, so a file that another program
cuts short during the load is an error that can leave the model partly
loaded.

@racket[rename] maps each key in the file to the key it loads into, which
is how a checkpoint written by other code reaches a model whose fields
are named in the Racket style: torchvision's @tt{bn1.running_mean} can
land in a @racket[BatchNorm2d]'s @tt{bn1.running-mean}. A key renamed to
@racket[#f] is left out, neither loaded nor unexpected. Unexpected keys
are reported as the file names them; missing keys and mismatches as the
model does. Two file keys renamed to one model key are an error before
anything is copied.

@racketblock[
(load-state! net path
             #:rename (lambda (key) (string-replace key "_" "-")))
]
}

@deftogether[(@defproc[(optimizer-state-dict [opt optimizer?] [model layer?]) optimizer-state/c]
              @defproc[(load-optimizer-state! [opt optimizer?] [model layer?]
                                              [state optimizer-state/c]) void?]
              @defthing[optimizer-state/c flat-contract?])]{
@tt{Optimizer.state_dict} and @tt{load_state_dict}, keyed by @racket[model]'s
parameter names rather than positions, so a reordered model fails loudly. The
state tensors are host copies taken when the dict is built, so a dict held
across a step still describes the step it was taken at and saving needs no
second buffer on the device; torch's dict aliases the live device tensors, step
count included. @racket["step"] is an integer in every mode, so a state moves
between @racket['loop], @racket['foreach] and @racket['fused]. Every hash in a
state is an immutable @racket[equal?] hash. Numeric group hyperparameters are
stored as flonums, so @racket[#:lr 1/10] saves as @racket[0.1]; a value that
bypasses the groups can stay exact, as @racket[one-cycle-lr] with
@racket[#:max-lr 1/10 #:div-factor 25] saves an exact @racket[1/250] as its
@tt{initial_lr} and @tt{base_lrs}, and an exact @racket[1/10] as its
@tt{max_lr}.

A parameter's slots are those its optimizer can hold, whatever the group's
momentum is now: sgd may keep a @tt{momentum_buffer}; rmsprop keeps a
@tt{square_avg} and may keep a @tt{momentum_buffer}; adam and adamw keep
@tt{exp_avg}, @tt{exp_avg_sq} and @tt{step}. A buffer kept while momentum was
changed to 0 is loaded and used again when it rises, and a missing sgd buffer
starts as a copy of the next gradient, as in torch. Torch's per-parameter
rmsprop @tt{step} loads and is ignored; rktorch does not write one.

Loading checks the state's shape, as torch does: the keys, the slots and their
tensor shapes must fit the optimizer. Any hyperparameter the optimizer can
reach loads, such as nesterov with a momentum of 0 or a negative rate from a
schedule; the only values refused are a negative momentum, weight decay or
@racket[alpha] and a negative rmsprop @racket[eps], which no write to the
optimizer can produce. A group with @tt{max_lr} or @tt{min_lr} needs both and
its @tt{initial_lr}, which a one-cycle reads with them, and loading refuses a
group missing one; torch's loads it and raises only when a step reads the
missing rate, so without @tt{initial_lr} it fails at a warm-up step and steps on
after the warm-up, and without @tt{min_lr} it steps through the warm-up.
Loading checks everything first, then replaces each
group's hyperparameters and the slots together, so a load that raises or is
broken leaves the optimizer unchanged. Slot tensors are copied to their
parameter's device, and to its dtype when the parameter is floating, an integer
slot included, as torch casts them, so the loaded state shares no tensor with
@racket[state]. A load must not overlap a step of the same optimizer in another
thread, as in torch.

@torch-examples[
(manual-seed! 0)
(define tiny (Linear 3 1))
(define tiny-opt (adam (parameters tiny) #:lr 0.01))
(zero-grads! tiny-opt)
(backward! (sum (tiny (ones 2 3))))
(step! tiny-opt)
(define saved (optimizer-state-dict tiny-opt tiny))
(hash-ref (hash-ref saved "state") "bias")
(hash-ref (car (hash-ref saved "param_groups")) "betas")
(define fused-twin (adam (parameters tiny) #:lr 0.5 #:fused? #t))
(load-optimizer-state! fused-twin tiny saved)
(learning-rate fused-twin)
]
}

@deftogether[(@defproc[(scheduler-state-dict [s scheduler?]) scheduler-state/c]
              @defproc[(load-scheduler-state! [s scheduler?] [state scheduler-state/c]) void?]
              @defthing[scheduler-state/c flat-contract?])]{
@tt{LRScheduler.state_dict}'s progress: @tt{last_epoch}, @tt{base_lrs} and
@tt{_last_lr}, with @tt{T_cur} and @tt{T_i} for warm restarts and
@tt{total_steps} and @tt{_schedule_phases} for a one-cycle; @tt{T_cur} is
an exact count, as torch's is when stepped without an epoch. A chained or
sequential scheduler keeps @tt{_last_lr} and each inner scheduler's state under
@tt{_schedulers}, and no @tt{base_lrs}, as torch's do. Both keep
@tt{last_epoch}, which torch's @tt{ChainedScheduler} does not have, because a
chain has its own @racket[scheduler-step-count]. The constructor's arguments
are not saved, except a one-cycle's: loading a state that holds
@tt{total_steps} and @tt{_schedule_phases} overrides the rebuilt schedule's
@racket[#:total-steps] and @racket[#:pct-start], as torch's does, and a state
without them, as rktorch wrote before it saved them, keeps the rebuilt values.
A one-cycle's rates come from the optimizer's groups. A state may have fewer rates
than the optimizer has groups, as one saved after @racket[add-param-group!] can: a
later step that needs the missing rate raises, as in torch. Loading leaves the
optimizer's rates alone, as torch does; load the optimizer's state first.

@torch-examples[
(define halving (step-lr (sgd (parameters (Linear 2 1)) #:lr 0.1) #:step-size 2 #:gamma 0.5))
(for ([_ (in-range 3)]) (step! halving))
(scheduler-state-dict halving)
]
}

@deftogether[(@defproc[(grad-scaler-state-dict [s grad-scaler?]) grad-scaler-state/c]
              @defproc[(load-grad-scaler-state! [s grad-scaler?] [state grad-scaler-state/c]) void?]
              @defthing[grad-scaler-state/c flat-contract?])]{
@tt{GradScaler.state_dict}: @tt{scale}, @tt{growth_factor}, @tt{backoff_factor},
@tt{growth_interval} and @tt{_growth_tracker}, empty for a disabled scaler.
Loading into a disabled scaler does nothing; loading an empty state into an
enabled one raises.

@torch-examples[
(grad-scaler-state-dict (grad-scaler #:device 'cpu #:init-scale 1024.0))
(grad-scaler-state-dict (grad-scaler #:device 'cpu #:enabled? #f))
]
}

@deftogether[(@defproc[(ema-n-averaged [e ema?]) exact-nonnegative-integer?]
              @defproc[(set-ema-n-averaged! [e ema?] [n exact-nonnegative-integer?]) void?])]{
@tt{AveragedModel.n_averaged}: the updates so far. The first update copies; a
restored count makes the next one average.}
