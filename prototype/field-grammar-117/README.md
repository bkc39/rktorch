# Prototype for #117: one field grammar for `define-layer`

Reference only. It is not for merge; delete this branch when leg 2 of #117 lands.
The specification is on #117 (two spec comments and amendments 1 and 2); where
this prototype and the specification differ, the specification wins.

`single-site.rkt` implements the new `define-layer` (as `define-layer2`), `define-field`,
`define-forward2` and `define-on-move` over the unmodified runtime in `torch/nn/private`.
It predates amendment 1, so it has no `define-field*`.

| File | What it shows |
|---|---|
| `try.rkt`, `try2.rkt` | the grammar's accept and reject cases, including the syntax errors |
| `effects.rkt` | any body expression runs at construction, in the order written; `layer-copy` does not run it again |
| `accept.rkt` | old-grammar and new-grammar layers with equal state-dict keys; a file saved from the old one loads into the new one (`old.safetensors`) |
| `docs.rkt` | the examples used in the specification |

Run from this directory inside the dev shell, where `torch` is a linked collection:
`racket try.rkt`, and so on. `SHOW=1` prints what each body captures.

Not prototyped: the `define-trainer` and `define-callback` expansions, and the
Resyntax migration rule. Not measured: the compile-time cost of the expansion
(each body is expanded twice here).
