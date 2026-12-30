from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import (
    census,
    emit_cpp,
    emit_manifest,
    emit_racket,
    emit_status_tests,
    generate,
)
from .ir import Op, Skip, classify

SCHEMA = [
    "alpha(Tensor self) -> Tensor",
    "beta(Tensor self) -> Tensor",
    "beta.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)",
    "beta_backward(Tensor self) -> Tensor",
    "named(Tensor self, ScalarType name) -> Tensor",
    "_hidden(Tensor self) -> Tensor",
    "_hidden_backward(Tensor self) -> Tensor",
    "_named(Tensor self, ScalarType name) -> Tensor",
    "__and__.Tensor(Tensor self, Tensor other) -> Tensor",
]

STRINGS_LISTS_FORMATS = """
    _unique2 _upsample_bicubic2d_aa _upsample_nearest_exact1d
    _upsample_nearest_exact2d _upsample_nearest_exact3d
    atleast_1d.Sequence atleast_2d.Sequence atleast_3d.Sequence
    broadcast_tensors chunk clone conv1d.padding conv2d.padding
    conv3d.padding dequantize.tensors div.Scalar_mode div.Tensor_mode
    div_.Scalar_mode div_.Tensor_mode divide.Scalar_mode
    divide.Tensor_mode divide_.Scalar_mode divide_.Tensor_mode
    dsplit.array dsplit.int einsum fft_fft fft_fft2 fft_fftn fft_hfft
    fft_hfft2 fft_hfftn fft_ifft fft_ifft2 fft_ifftn fft_ihfft
    fft_ihfft2 fft_ihfftn fft_irfft fft_irfft2 fft_irfftn fft_rfft
    fft_rfft2 fft_rfftn gelu gelu_ gradient.array gradient.scalararray
    gradient.scalarint gradient.scalarrayarray gradient.scalarrayint
    gradient.tensorarray gradient.tensorarrayint hsplit.array
    hsplit.int index_reduce index_reduce_ linalg_cond.p_str
    linalg_eigh linalg_eigvalsh linalg_lstsq
    linalg_matrix_norm.str_ord linalg_norm.ord_str linalg_qr
    linalg_svd linalg_svdvals meshgrid meshgrid.indexing nanquantile
    nanquantile.scalar nonzero_numpy pad pad_sequence quantile
    quantile.scalar resize resize_as scatter.reduce
    scatter.value_reduce scatter_.reduce scatter_.value_reduce
    scatter_reduce.two scatter_reduce_.two searchsorted.Scalar
    searchsorted.Tensor segment_reduce split.Tensor split.sizes
    split_copy.Tensor split_with_sizes split_with_sizes_copy
    tensor_split.indices tensor_split.sections
    tensor_split.tensor_indices_or_sections unbind.int unbind_copy.int
    unflatten_dense_tensors unsafe_chunk unsafe_split.Tensor
    unsafe_split_with_sizes vsplit.array vsplit.int where
""".split()

DENYLIST = "codegen/denylist.txt"
PRIVATE_OPS = "codegen/private-ops.txt"


class SmallTree(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.tags = generate.ATEN / "tags.yaml"
        self.replace(DENYLIST=self.write(DENYLIST, ""),
                     PRIVATE_OPS=self.write(PRIVATE_OPS, ""),
                     LIBRARY=self.root / "torch")

    def replace(self, **constants):
        patch = mock.patch.multiple(generate, **constants)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def bind(self, *functions: str, denied: str = "", private: str = ""):
        self.write(DENYLIST, denied)
        self.write(PRIVATE_OPS, private)
        aten = Path(tempfile.mkdtemp(dir=self.root))
        shutil.copy(self.tags, aten)
        (aten / "native_functions.yaml").write_text("".join(
            f"- func: {json.dumps(function)}\n  variants: "
            + ("function\n" if " out)" in function else "function, method\n")
            for function in functions))
        self.replace(ATEN=aten)
        return generate.bound_ops(generate.read_schema())

    def bound(self, *functions: str, **files: str) -> dict[str, Op]:
        return {op.aten_name: op for op in self.bind(*functions, **files)[0]}

    def refuses(self, pattern: str, *functions: str, **files: str):
        with self.assertRaisesRegex(SystemExit, pattern):
            self.bind(*functions, **files)


class InputFiles(SmallTree):
    def test_public_ops_are_bound_unless_denied(self):
        self.assertEqual([*self.bound(*SCHEMA)], ["alpha", "beta"])
        self.assertEqual([*self.bound(*SCHEMA, denied="beta raises\n")],
                         ["alpha"])

    def test_private_ops_are_bound_on_request(self):
        self.assertEqual(
            [*self.bound(*SCHEMA, private="# why\n\n_hidden nn/x.rkt (#1)\n")],
            ["_hidden", "alpha", "beta"])

    def test_a_bad_line_of_either_file_exits(self):
        faults = [
            ("alpha! why\n", 1, "malformed"),
            (" alpha why\n", 1, "malformed"),
            ("# note\nalpha\n", 2, "alpha.*no reason"),
            ("alpha why\nalpha why\n", 2, "alpha.*twice"),
            ("beta why\nalpha why\n", 2, "alpha.*order"),
            ("gamma why\n", 1, "gamma.*native_functions.yaml"),
        ]
        for text, line, reason in faults:
            for name, files in ((DENYLIST, {"denied": text}),
                                (PRIVATE_OPS, {"private": text})):
                with self.subTest(name, text=text):
                    self.refuses(f"^{re.escape(name)}:{line}: .*{reason}",
                                 *SCHEMA, **files)

    def test_a_denylist_line_that_does_nothing_exits(self):
        faults = [
            ("_hidden", "outside the target"),
            ("beta.out", "outside the target"),
            ("beta_backward", "outside the target"),
            ("named", "skips it anyway: argument of type ScalarType"),
        ]
        for op, reason in faults:
            with self.subTest(op):
                self.refuses(rf"^{re.escape(DENYLIST)}:2: {op}: .*{reason}",
                             *SCHEMA, denied=f"# note\n{op} why\n")

    def test_a_request_that_cannot_be_met_exits(self):
        faults = [
            ("alpha", "public"),
            ("beta.out", "out variant"),
            ("beta_backward", "backward"),
            ("_hidden_backward", "backward"),
            ("_named", "argument of type ScalarType: name"),
            ("__and__.Tensor", "dunder op"),
        ]
        for op, reason in faults:
            with self.subTest(op):
                self.refuses(rf"^{re.escape(PRIVATE_OPS)}:2: {op}: .*{reason}",
                             *SCHEMA, private=f"# note\n{op} why\n")

    def test_an_op_requested_and_denied_exits(self):
        self.refuses(rf"^{re.escape(PRIVATE_OPS)}:1: _hidden: .*denied",
                     *SCHEMA, denied="_hidden why\n", private="_hidden why\n")

    def test_the_census_is_the_generators_report(self):
        ops, skips = self.bind(*SCHEMA, denied="beta why\n",
                               private="_hidden why\n")
        self.assertEqual([skip.aten_name for skip in skips], ["named"])
        with mock.patch("builtins.print") as printed:
            census.main([])
        report = "\n".join(call.args[0] for call in printed.call_args_list)
        self.assertEqual(report, generate.report(ops, skips))
        for line in (r"bound +2 .*1 private", r"denied +1\b", r"skipped +1\b",
                     r" 1  argument of type ScalarType"):
            self.assertRegex(report, line)


class Names(SmallTree):
    def test_two_ops_with_one_c_name_exit(self):
        self.refuses(r"c_name.*eta_x.*eta\.x.*tr_gen_eta_x",
                     "eta.x(Tensor self) -> Tensor",
                     "eta_x(Tensor self) -> Tensor")

    def test_two_ops_with_one_racket_name_exit(self):
        self.refuses(r"racket_name.*alpha.*_alpha.*to alpha",
                     "_alpha(Tensor self) -> Tensor",
                     "alpha(Tensor self) -> Tensor",
                     private="_alpha why\n")

    def test_two_arguments_with_one_c_name_exit(self):
        for suffix in ("len", "has", "int", "kind"):
            with self.subTest(suffix):
                self.refuses(rf"alpha: .*x_{suffix}",
                             f"alpha(Tensor x, Tensor x_{suffix}) -> Tensor")

    def test_a_length_of_a_string_is_not_another_argument(self):
        for kind in ("str", "str?"):
            with self.subTest(kind):
                self.refuses("alpha: .*x_len",
                             f"alpha({kind} x, int x_len) -> Tensor")

    def test_a_name_of_racket_base_takes_tensor(self):
        ops = self.bound("exp(Tensor self) -> Tensor",
                         "exp_(Tensor(a!) self) -> Tensor(a!)",
                         "max.dim(Tensor self, int dim) -> Tensor",
                         "set_(Tensor(a!) self) -> Tensor(a!)",
                         "take(Tensor self, Tensor index) -> Tensor")
        self.assertEqual(
            {name: op.racket_name for name, op in ops.items()},
            {"exp": "exp-tensor", "exp_": "exp!", "max.dim": "max-dim",
             "set_": "set-tensor!", "take": "take"})

    def test_a_call_names_the_schema_function(self):
        ops = self.bound(
            "normal_functional(Tensor self, float mean=0) -> Tensor",
            "normal_(Tensor(a!) self, float mean=0) -> Tensor(a!)")
        source = emit_cpp.emit_source("n_o", [*ops.values()])
        self.assertIn("at::normal_functional(self->value", source)
        self.assertIn("self->value.normal_(mean)", source)
        self.assertEqual([op.racket_name for op in ops.values()],
                         ["normal!", "normal-functional"])

    def test_a_dunder_op_is_skipped(self):
        self.bind(*SCHEMA)
        verdict = classify(generate.read_schema()["__and__.Tensor"])
        self.assertEqual(verdict, Skip("__and__.Tensor", "dunder op"))

    def test_a_hand_bound_symbol_without_an_op_exits(self):
        self.write("torch/generated/a.rkt", "tr_gen_stale")
        self.write("torch/foreign/raw/x.rkt", "#:c-id tr_gen_alpha)")
        self.bind(*SCHEMA)
        self.write("torch/foreign/raw/y.rkt", "#:c-id tr_gen_alpha_x)")
        self.refuses(r"^torch/foreign/raw/y\.rkt: .*tr_gen_alpha_x\b", *SCHEMA)


class Strings(SmallTree):
    def setUp(self):
        super().setUp()
        self.op = self.bound(
            "alpha(Tensor self, str a='x y', str? b=None, *, "
            "MemoryFormat? c=None) -> Tensor")["alpha"]

    def test_a_string_is_its_bytes_and_their_count(self):
        header = emit_cpp.emit_header("a", [self.op])
        self.assertIn("const char* a, int64_t a_len, const char* b, "
                      "int64_t b_len, bool b_has, int32_t c", header)
        source = emit_cpp.emit_source("a", [self.op])
        self.assertIn("std::string_view(a, static_cast<size_t>(a_len))",
                      source)
        self.assertIn("(b_has && (b_len < 0 || (!b && b_len > 0)))", source)

    def test_a_default_is_a_racket_string(self):
        manifest = emit_manifest.emit_manifest([self.op])
        for argument in ('(a string #:default "x y")',
                         "(b optional-string #:default #f)",
                         "(c optional-memory-format #:default #f #:kw)"):
            self.assertIn(argument, manifest)

    def test_every_string_is_refused_as_null_or_of_negative_length(self):
        faults = [r.fault for r in emit_status_tests.refusals(self.op)]
        self.assertEqual(faults, [
            "self is NULL", "a is NULL", "a has a negative length",
            "b is present and NULL", "b is present with a negative length"])


class Lists(SmallTree):
    def test_a_list_of_any_length_is_a_new_array(self):
        op = self.bound("alpha(Tensor[] self) -> Tensor[]")["alpha"]
        self.assertEqual((op.list_return, op.list_result), (None, True))
        self.assertIn("int tr_gen_alpha(const tr_tensor* const* self, "
                      "int64_t self_len, tr_tensor*** out, int64_t* out_len)",
                      emit_cpp.emit_header("a", [op]))
        self.assertIn("#:returns-tensors", emit_racket.emit_shard([op]))
        self.assertEqual([r.fault for r in emit_status_tests.refusals(op)][-2:],
                         ["out is NULL", "out_len is NULL"])

    def test_a_list_beside_another_return_is_skipped(self):
        _, skips = self.bind("alpha(Tensor self) -> (Tensor, Tensor[])")
        self.assertEqual(skips, [Skip("alpha", "Tensor[] beside other returns")])


class Shards(SmallTree):
    def test_a_new_op_moves_no_other(self):
        def shards(*functions):
            return {name: op.shard
                    for name, op in self.bound(*functions).items()}

        before = shards(*SCHEMA)
        after = shards("zeta(Tensor self) -> Tensor", *SCHEMA)
        self.assertEqual(before, {"alpha": "a", "beta": "b"})
        self.assertEqual(after, {**before, "zeta": "t_z"})

    def test_a_shard_is_the_family_or_the_first_letter(self):
        ops = self.bound("_fresh(Tensor self) -> Tensor",
                         "special_i0(Tensor self) -> Tensor",
                         "specialize(Tensor self) -> Tensor",
                         "jet(Tensor self) -> Tensor",
                         private="_fresh why\n")
        self.assertEqual({name: op.shard for name, op in ops.items()},
                         {"_fresh": "f", "special_i0": "special",
                          "specialize": "s", "jet": "i_k"})


class RealSchema(unittest.TestCase):
    def setUp(self):
        self.schema = generate.read_schema()
        self.ops, self.skips = generate.bound_ops(self.schema)

    def test_bound_is_public_or_private_less_denied(self):
        denied = generate.read_denylist().keys()
        private = generate.read_private_ops().keys()
        public = {name for name, f in self.schema.items()
                  if not (f.func.arguments.out or name.startswith("_")
                          or "backward" in name)}
        expressible = {name for name, f in self.schema.items()
                       if isinstance(classify(f), Op)}
        bound = {op.aten_name for op in self.ops}
        self.assertEqual(bound, ((public | private) & expressible) - denied)
        self.assertEqual({skip.aten_name for skip in self.skips},
                         public - expressible)

    def test_strings_lists_and_formats_add_103_ops(self):
        bound = {op.aten_name for op in self.ops}
        self.assertEqual(len(bound), 1111)
        self.assertEqual(len(STRINGS_LISTS_FORMATS), 103)
        self.assertLessEqual(set(STRINGS_LISTS_FORMATS), bound)

    def test_every_call_names_the_schema_function(self):
        for op in self.ops:
            called = re.escape(op.aten_name.split(".")[0])
            with self.subTest(op.aten_name):
                self.assertRegex(emit_cpp.emit_source(op.shard, [op]),
                                 rf"(at::|->value\.){called}\(")

    def test_a_list_aligned_with_an_argument_fills_the_callers_array(self):
        aligned = [op for op in self.ops if op.list_return is not None]
        self.assertEqual([op.aten_name for op in aligned],
                         ["_foreach_norm.Scalar"])
        self.assertFalse(aligned[0].list_result)
        self.assertIn("tr_tensor** out, int64_t out_len",
                      emit_cpp.emit_header("f", aligned))

    def test_an_op_that_reshapes_its_receiver_says_so(self):
        tagged = {op.aten_name for op in self.ops
                  if "inplace_view" in self.schema[op.aten_name].tags}
        marked = {op.aten_name for op in self.ops
                  if "#:inplace-view" in emit_racket.emit_shard([op])}
        self.assertIn("unsqueeze_", tagged)
        self.assertEqual(marked, tagged)

    def test_every_functional_op_with_a_generator_is_no_retry(self):
        drawing = [op for op in self.ops if not op.inplace
                   and any(p.kind == "optional-generator" for p in op.params)]
        self.assertGreater(len(drawing), 10)
        self.assertEqual([op.aten_name for op in drawing if not op.no_retry],
                         [])
