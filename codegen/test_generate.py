"""The laws of the binding generator: `nix run .#codegen -- test`."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import emit_cpp, generate
from .ir import classify

NEW_OP = "zeta(Tensor self) -> Tensor"
PLAIN = ["alpha(Tensor self) -> Tensor", "beta(Tensor self) -> Tensor"]


class SmallTree(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.tags = generate.ATEN / "tags.yaml"
        self.replace(ALLOWLIST=self.write("allowlist.txt", ""))

    def replace(self, **constants):
        patch = mock.patch.multiple(generate, **constants)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def bind(self, *functions: str):
        aten = Path(tempfile.mkdtemp(dir=self.root))
        shutil.copy(self.tags, aten)
        (aten / "native_functions.yaml").write_text("".join(
            f"- func: {json.dumps(function)}\n  variants: function, method\n"
            for function in functions))
        self.replace(ATEN=aten)
        self.write("allowlist.txt", "".join(
            re.match(r"[\w.]+", function)[0] + "\n" for function in functions))
        return generate.bound_ops(generate.read_schema())

    def refuses(self, pattern: str, *functions: str):
        with self.assertRaisesRegex(SystemExit, pattern):
            self.bind(*functions)


class Names(SmallTree):
    def test_two_ops_with_one_c_name_exit(self):
        self.refuses(r"c_name.*eta_x.*eta\.x.*tr_gen_eta_x",
                     "eta.x(Tensor self) -> Tensor",
                     "eta_x(Tensor self) -> Tensor")

    def test_two_ops_with_one_racket_name_exit(self):
        self.refuses(r"racket_name.*alpha.*alpha",
                     "_alpha(Tensor self) -> Tensor", *PLAIN)

    def test_a_name_of_racket_base_takes_tensor(self):
        ops, _ = self.bind("exp(Tensor self) -> Tensor",
                           "exp_(Tensor(a!) self) -> Tensor(a!)",
                           "max.dim(Tensor self, int dim) -> Tensor",
                           "set_(Tensor(a!) self) -> Tensor(a!)",
                           "take(Tensor self, Tensor index) -> Tensor")
        self.assertEqual(
            {op.aten_name: op.racket_name for op in ops},
            {"exp": "exp-tensor", "exp_": "exp!", "max.dim": "max-dim",
             "set_": "set-tensor!", "take": "take"})

    def test_a_call_names_the_schema_function(self):
        ops, _ = self.bind(
            "normal_functional(Tensor self, float mean=0) -> Tensor",
            "normal_(Tensor(a!) self, float mean=0) -> Tensor(a!)")
        source = emit_cpp.emit_source("n_o", ops)
        self.assertIn("at::normal_functional(self->value", source)
        self.assertIn("self->value.normal_(mean)", source)
        self.assertEqual([op.racket_name for op in ops],
                         ["normal!", "normal-functional"])


class Shards(SmallTree):
    def test_a_new_op_moves_no_other(self):
        def shards(*functions):
            return {op.aten_name: op.shard for op in self.bind(*functions)[0]}

        before = shards(*PLAIN)
        after = shards(NEW_OP, *PLAIN)
        self.assertEqual(before, {"alpha": "a", "beta": "b"})
        self.assertEqual(after, {**before, "zeta": "t_z"})

    def test_a_shard_is_the_family_or_the_first_letter(self):
        ops, _ = self.bind("_fresh(Tensor self) -> Tensor",
                           "special_i0(Tensor self) -> Tensor",
                           "specialize(Tensor self) -> Tensor",
                           "jet(Tensor self) -> Tensor")
        self.assertEqual({op.aten_name: op.shard for op in ops},
                         {"_fresh": "f", "special_i0": "special",
                          "specialize": "s", "jet": "i_k"})


class RealSchema(unittest.TestCase):
    def setUp(self):
        self.schema = generate.read_schema()
        self.ops, _ = generate.bound_ops(self.schema)

    def test_every_call_names_the_schema_function(self):
        for op in self.ops:
            called = re.escape(op.aten_name.split(".")[0])
            with self.subTest(op.aten_name):
                self.assertRegex(emit_cpp.emit_source(op.shard, [op]),
                                 rf"(at::|->value\.){called}\(")

    def test_every_op_with_a_generator_is_no_retry(self):
        drawing = [f for f in self.schema.values()
                   if any("Generator" in str(a.type)
                          for a in f.func.arguments.flat_non_out)
                   and not f.func.name.name.inplace]
        self.assertGreater(len(drawing), 10)
        for f in drawing:
            op = classify(f)
            if hasattr(op, "no_retry"):
                with self.subTest(op.aten_name):
                    self.assertTrue(op.no_retry)
