"""Ops made up to exercise parity_rules' choices where torch is absent. Each
takes the specs themselves; the first is a tensor argument's."""
import os
import signal

from parity_rules import NoKernel, Outcome, Undefined, serve, with_swap

calls = 0


def tensor(*values):
    return {"dtype": "float32", "shape": [len(values)],
            "values": list(values)}


def dies_unless_first(*specs):
    if calls > 1:
        os.abort()
    return [tensor(1.0, 2.0)]


def refuses_the_flag(x, flag):
    if flag:
        raise ValueError("no such flag")
    return [tensor(1.0, 2.0)]


def dies_with_the_flag(x, flag):
    if flag:
        os.abort()
    return [tensor(1.0, 2.0)]


def lone_values_only(x):
    if x != ["randn"]:
        raise ValueError("wants one value")
    return [tensor(1.0)]


def refuses_cycles(x):
    if x[0] == "cycle":
        raise ValueError("no cycles")
    return [tensor(1.0, 3.0)]


def refuses(*specs):
    raise ValueError("boom")


def lacks_a_kernel(*specs):
    raise NoKernel("no CPU kernel")


def has_ties_and_nan(x):
    return x[0] == "cycle" and "+nan.0" in x[2]


def tells_integers_apart(x, n):
    dtype = "int64" if isinstance(n, int) else "float32"
    return [{**tensor(1, 2), "dtype": dtype}]


RESULTS = {
    "fine": lambda *specs: [tensor(1.0, 2.0)],
    "also_fine": lambda x: [tensor(1.0, 2.0)],
    "fine_but_for_nan": lambda x: [
        tensor(1.0, 2.0 + has_ties_and_nan(x))],
    "dies": lambda *specs: os.abort(),
    "dies_unless_first": dies_unless_first,
    "stalls": lambda *specs: os.kill(os.getpid(), signal.SIGPROF),
    "refuses": refuses,
    "refuses_cycles": refuses_cycles,
    "lacks_a_kernel": lacks_a_kernel,
    "differs_when_repeated": lambda x: [tensor(1.0, 2.0)],
    "constant": lambda x: [tensor(1.0, 1.0)],
    "empty": lambda x: [tensor()],
    "lone_values_only": lone_values_only,
    "reduces_to_one_value": lambda x: [tensor(1.0)],
    "tells_integers_apart": tells_integers_apart,
    "tells_nan_apart": lambda x: [
        tensor(0.0, float(has_ties_and_nan(x)))],
    "moves_below_tolerance": lambda x, flag: [
        tensor(1.0 + 5e-5 * flag, 2.0)],
    "moves_above_tolerance": lambda x, flag: [
        tensor(1.0 + 5e-4 * flag, 2.0)],
    "moves_on_columns_of_one": lambda x, flag: [
        tensor(float(x == ["randn", 3, 1] and flag), 2.0)],
    "subtracts": lambda x, a, b: [tensor(a - b, 1.0)],
    "adds": lambda x, a, b: [tensor(a + b, 1.0)],
    "refuses_the_flag": refuses_the_flag,
    "dies_with_the_flag": dies_with_the_flag,
    "writes_with_the_flag": lambda x, flag: [tensor(1.0, 2.0)],
    "ignores_the_extra_tensor": lambda x, extra: [tensor(1.0, 2.0)],
}


def tensors_left_alone(spec):
    return [False] if isinstance(spec, list) else []


def run(call, specs):
    global calls
    calls += 1
    name = call["op"]
    writes = [tensors_left_alone(spec) for spec in specs]
    if name == "writes_with_the_flag" and specs[1]:
        writes[0] = [tensor(5.0)]
    results = RESULTS[name](*with_swap(call, specs))
    return Outcome(results=results, writes=writes,
                   lone_inputs=specs[:1] == [["randn"]],
                   shares=[[] for _ in results])


def repeat(call, specs, outcome):
    if call["op"] == "differs_when_repeated":
        raise Undefined("answers uninitialised memory")


serve(run, repeat)
