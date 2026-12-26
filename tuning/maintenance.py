"""Independent training rollouts on earlier, standalone EnvDraft modules.

Never pass a test file, grader or reference answer to the inference service.
The grade only checks the new behavior and is used for inclusion, not scoring.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from bench.width_pair import engine, root
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.rollout import gather, run_files

REVISION = "e9808e06c18c484f357d164f4ec2d0e4c3742065"
PACK = [
    (
        "router/bank.py",
        "Extend texts() to handle edit arguments with an edits list. Extract each string oldText and newText in order after the legacy fields. Skip invalid entries.",
        """from bank import texts
import json
def call(x):
    return {"function":{"arguments":json.dumps(x)}}
m={"tool_calls":[call({"command":"ok","edits":[None,{"oldText":"a","newText":"b"},{"newText":"c"}]}),call({"newText":"d"})]}
assert list(texts(m))==["ok","a","b","c","d"]
""",
    ),
    (
        "bench/compare.py",
        "Make join() stream lines from the input file, ignoring whitespace-only lines, preserving every existing check and the mode mapping.",
        """from compare import join
from pathlib import Path
p=Path("auto.jsonl")
p.write_text('  \\n{"trial":"s","index":0,"rep":1,"mode":"stock","cached":0}\\n\\n')
assert join([p])['s',0,1]['auto']['index']==0
try:join([p,p])
except ValueError:pass
else:raise AssertionError()
""",
    ),
    (
        "bench/loops.py",
        "Allow block() to take an optional keyword-only max_period limiting the periods considered. Reject non-positive values with ValueError. Preserve the default and tie-breaking.",
        """from loops import block
assert block("ababab",max_period=1)==(0,0,0,0)
assert block("ababab",max_period=2)==block("ababab")== (0,2,3,6)
try:block("",max_period=0)
except ValueError:pass
else:raise AssertionError()
""",
    ),
    (
        "bench/speed_report.py",
        "Make speed() work on one-shot iterators, not only lists, preserving its existing semantics for empty inputs, zero milliseconds and zero output tokens.",
        """from speed_report import speed
rr=[dict(ms=2,n=0),dict(ms=8,n=5)]
assert speed(iter(rr))==speed(rr)==400
assert speed(iter([]))==0
""",
    ),
    (
        "router/toolslab.py",
        "Allow _closing_stack to take a keyword-only max_depth argument defaulting to 8. Limit the number of closing brackets it returns. Zero should still close an open quote, and negative limits should raise ValueError.",
        """from toolslab import _closing_stack
assert _closing_stack("([{",max_depth=2)=="}]"
assert _closing_stack("([",max_depth=0)==""
assert _closing_stack('("',max_depth=0)=='"'
try:_closing_stack("",max_depth=-1)
except ValueError:pass
else:raise AssertionError()
""",
    ),
    (
        "bench/phases.py",
        "Improve diagnostics in phase_rows. For a mismatched output length include the one-based request number, the phase and both output lengths in the ValueError. Preserve strict alignment.",
        """from phases import phase_rows
item = {"type":"message_end","message":{"role":"assistant","usage":{"output":123}}}
try:phase_rows([item],[{"timings":{"predicted_n":456}}])
except ValueError as e: assert all(k in str(e) for k in ('1','ordinary','123','456'))
else:raise AssertionError()
""",
    ),
    (
        "bench/fusion_weights.py",
        "Check input completeness in pairs(). A case and repetition must have both stock and fusion measurements on each side. Raise ValueError describing the missing arm instead of leaking a KeyError.",
        """from fusion_weights import pairs
case={('demo',1,'stock'):{}}
try:list(pairs(case,case))
except ValueError as e: assert 'fusion' in str(e)
else:raise AssertionError()
""",
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    dest = parser.parse_args().dest.resolve()
    if (
        dest.suffix
        or not dest.is_relative_to(root.resolve())
        or os.getenv("ENVDRAFT_DRAFT")
    ):
        parser.error("use a new directory below .local and the original draft")
    for port in (18381, 18382):
        ensure_free(port)
    state = dest / "agent"
    dest.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "ids.tmp"),
        ENVDRAFT_TREE_DIR=str(dest),
        ENVDRAFT_LIVE_TRAIN="1",
        ENVDRAFT_TRAIN_STACK="1",
        ENVDRAFT_ACTIVATIONS="1",
    )
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log", capture=True),
        dest.with_suffix(".jsonl").open("x") as log,
    ):
        for path, issue, check in PACK:
            name = Path(path).name
            key = "maint-" + Path(path).stem.replace("_", "-")
            tag = "run-" + key
            code = subprocess.check_output(
                ["git", "show", f"{REVISION}:{path}"], text=True
            )
            prompt = f"Inspect {name} in this directory. {issue} Make the change and add focused tests using unittest. Run them with python and report the result."
            result = run_files(
                state / key,
                {"task": key, "tag": tag, "split": "train"},
                {name: code},
                prompt,
                check,
                mode="stock",
            )
            if not result["passed"]:
                print(
                    key,
                    "timeout" if result.get("timeout") else "check failed",
                    flush=True,
                )
                continue
            calls = gather(state, dest, tag, SimpleNamespace(key=key, split="train"))
            for row in calls:
                print(json.dumps(row), file=log)
            log.flush()
            print(key, len(calls), sum(r["cycles"] for r in calls), flush=True)


if __name__ == "__main__":
    main()
