"""A stand-in for generated_parity.py: "dies" kills the process, "damaged"
only when another op ran before it, "stalls" runs out of time."""
import json
import os
import signal
import sys

for position, case in enumerate(json.load(sys.stdin)):
    op = case["op"]
    if op == "dies" or (op == "damaged" and position > 0):
        os.abort()
    if op == "stalls":
        os.kill(os.getpid(), signal.SIGPROF)
    print(json.dumps({"group": 0, "index": 0, "results": [], "weak": False,
                      "moved": False}), flush=True)
