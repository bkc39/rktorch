"""How PyTorch's half of the generated-op battery picks an input and judges an
answer (private/parity-oracle.rkt). It needs no torch: a script hands serve a
run(call, specs) that answers an Outcome or raises, a
repeat(call, specs, outcome) that raises where a second run differs, and a
dispatched(call, specs) that answers the kernels a run calls, if it can.

Each stdin line is a batch, {"tolerance": t, "cases": [...]}, answered by one
stdout line per case."""
import json
import os
import signal
import sys
import traceback
from itertools import chain
from typing import NamedTuple

CPU_SECONDS_PER_CASE = 10
PYTHON_EXCEPTION = 1


class NoKernel(Exception):
    pass


class Undefined(Exception):
    pass


def agree(a, b, tolerance):
    if a == b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return all(agree(a[key], b[key], tolerance) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            agree(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tolerance
    return False


class Outcome(NamedTuple):
    results: list
    writes: list  # per argument, one per tensor: False where it's left alone
    lone_inputs: bool  # no tensor argument holds more than one value
    shares: list = []
    draws: bool = False

    def written_arguments(self):
        return [any(writes) and writes for writes in self.writes]

    def agrees(self, other, tolerance):
        return self.shares == other.shares and agree(
            [self.results, self.written_arguments()],
            [other.results, other.written_arguments()], tolerance)

    def weakness(self):
        values = [json.dumps(value)
                  for tensor in [*self.results,
                                 *filter(None, chain(*self.writes))]
                  for value in tensor["values"]]
        if not values:
            return "empty"
        if all('"' in value for value in values):
            return "non-finite"
        if len(set(values)) == 1 and (len(values) > 1 or self.lone_inputs):
            return "one value"
        return False


def reason(e):
    return f"{type(e).__name__}: {str(e).partition(chr(10))[0]}"


def answered(outcome):
    return [outcome.results, outcome.writes, outcome.shares, outcome.draws]


def first_telling_input(case, run, repeat, tolerance):
    """The first alternate PyTorch accepts whose outcome is not its base's
    (with no base, that is not weak, unless weak will do), else the first it
    accepts, else the first error."""
    fallback, error = None, None
    for g, (base, alternates) in enumerate(case["groups"]):
        varies = base is not False
        try:
            before = run(case["call"], base) if varies else None
        except Exception as e:
            error = error or reason(e)
            continue
        for i, specs in enumerate(alternates):
            try:
                outcome = run(case["call"], specs)
                weak = outcome.weakness()
                moved = varies and not outcome.agrees(before, tolerance)
                enough = case["weak_will_do"] or not weak
                telling = moved if varies else enough
                if telling or not fallback:
                    repeat(case["call"], specs, outcome)
                    if varies:
                        repeat(case["call"], base, before)
            except NoKernel as e:
                return {"error": reason(e)}
            except Exception as e:
                error = error or reason(e)
                continue
            found = {"group": g, "index": i, "weak": weak, "moved": moved,
                     "answered": answered(outcome),
                     "before": varies and answered(before)}
            if telling:
                return found
            fallback = fallback or found
    return fallback or {"error": error or "no candidate"}


def with_swap(call, arguments):
    """The arguments of a binding that takes two of them for one another."""
    arguments = [*arguments]
    if call["swap"]:
        i, j = call["swap"]
        arguments[i], arguments[j] = arguments[j], arguments[i]
    return arguments


def remembering(run):
    outcomes = {}

    def outcome(call, specs):
        key = json.dumps([call["op"], call["swap"], specs])
        if key not in outcomes:
            try:
                outcomes[key] = run(call, specs)
            except Exception:
                outcomes[key] = None
        return outcomes[key]

    return outcome


def lookalikes(case, outcome, dispatched, tolerance):
    def answers_the_same(peer):
        for specs in case["inputs"]:
            expected = outcome(case["call"], specs)
            actual = outcome(peer, specs)
            if not (expected and actual
                    and actual.agrees(expected, tolerance)):
                return False
        return True

    def calls_the_same(peer):
        for specs in case["inputs"]:
            kernels = dispatched(case["call"], specs)
            if not kernels or kernels != dispatched(peer, specs):
                return False
        return True

    alike = [i for i, peer in enumerate(case["peers"])
             if answers_the_same(peer)]
    return {"alike": alike,
            "dispatch_alike": [i for i in alike
                               if calls_the_same(case["peers"][i])]}


def stdout_out_of_reach_of_libraries():
    """MKL prints its complaints to file descriptor 1."""
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    return replies


def reply_until_death(reply_to, cases, replies):
    """Reply from a fork, so that an op that dies takes no import of torch
    with it. The number of replies, and the fork's exit code."""
    source, sink = os.pipe()
    child = os.fork()
    if child == 0:
        code = PYTHON_EXCEPTION
        try:
            os.close(source)
            with os.fdopen(sink, "w") as out:
                for case in cases:
                    signal.setitimer(signal.ITIMER_PROF, CPU_SECONDS_PER_CASE)
                    print(json.dumps(reply_to(case)), file=out, flush=True)
            code = 0
        except Exception:
            traceback.print_exc()
        finally:
            os._exit(code)
    os.close(sink)
    answered = 0
    with os.fdopen(source) as lines:
        for line in lines:
            replies.write(line)
            answered += 1
    _, status = os.waitpid(child, 0)
    return answered, os.waitstatus_to_exitcode(status)


def reply_to_all(reply_to, cases, replies):
    while cases:
        answered, code = reply_until_death(reply_to, cases, replies)
        if code == PYTHON_EXCEPTION:
            sys.exit(PYTHON_EXCEPTION)
        suspect, cases = cases[answered:answered + 1], cases[answered + 1:]
        if not suspect:
            return
        if code == -signal.SIGPROF:
            print(json.dumps({"error": "runs out of time"}), file=replies)
        elif answered == 0:
            print(json.dumps({"error": f"kills the Python process ({code})"}),
                  file=replies)
        else:
            reply_to_all(reply_to, suspect, replies)


def serve(run, repeat, dispatched=lambda call, specs: []):
    replies = stdout_out_of_reach_of_libraries()
    for line in sys.stdin:
        batch = json.loads(line)
        tolerance = batch["tolerance"]
        outcome = remembering(run)

        def reply_to(case):
            if "peers" in case:
                return lookalikes(case, outcome, dispatched, tolerance)
            return first_telling_input(case, run, repeat, tolerance)

        reply_to_all(reply_to, batch["cases"], replies)
        replies.flush()
