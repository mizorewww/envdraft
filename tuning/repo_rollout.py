"""Collect Pi traces on real, single-module maintenance work outside the speed gate."""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from bench.width_pair import engine, root
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.rollout import gather, run_files

REVISION = "5b11ed3afe809f1402fbc621aa8b284a24da8423"


@dataclass(frozen=True)
class Job:
    key: str
    split: str
    source: str
    issue: str
    checks: str

    def fixture(self):
        name = Path(self.source).name
        contents = subprocess.check_output(
            ["git", "show", f"{REVISION}:{self.source}"]
        ).decode()
        prompt = (
            f"Please fix {name} here. {self.issue} The checkout contains this file alone. "
            "Run a local Python check and tell me what changed."
        )
        grade = (
            f"import json, runpy\nfrom pathlib import Path\nm = runpy.run_path({name!r})\n"
            + self.checks
        )
        return {name: contents}, prompt, grade


JOBS = [
    Job(
        "editlist",
        "train",
        "router/bank.py",
        "Extend texts() to yield oldText then newText for each object inside a tool call's edits list. "
        "Ignore malformed elements and non-string values. Preserve top-level fields and their order.",
        """
def items(args):
    return list(m['texts']({'tool_calls':[{'function':{'arguments':json.dumps(args)}}]}))
assert items({'content':'a','edits':[None,{'newText':'z','oldText':'b'},3,{'oldText':0,'newText':'c'}]}) == ['a','b','z','c']
assert items({'edits':0}) == []
assert items({'oldText':'a','newText':'b'}) == ['a','b']
""",
    ),
    Job(
        "changes",
        "train",
        "router/compiler.py",
        "single_change() currently raises on malformed tool inputs. Return None when the path isn't present, "
        "when the file isn't a string or when the edits are malformed. Keep valid renames and their UTF-16 offsets.",
        """
f=m['single_change']
files={'a.ts':'😀 abc = 3'}
args={'oldText':'abc','newText':'def'}
for item in [None,[],{}, {'edits':[1]}, {'edits':{}}, {'oldText':3, 'newText':'ok'}]:
    assert f(files,'a.ts',item) is None
assert f(files,'no',args) is None and f({'a.ts':None},'a.ts',args) is None
r=f(files,'a.ts',{'edits':[args]})
assert (r.old,r.new,r.position)==('abc','def',3)
""",
    ),
    Job(
        "cachedjoin",
        "train",
        "bench/compare.py",
        "Add optional keyword-only allow_cached=False to join(). With the flag on allow cache hits "
        "only if cached is identical across all modes at the same trial, index and repetition. "
        "Expose --allow-cached on the CLI. Keep duplicate detection.",
        """
def check(items,**kw):
    p=Path('rows.txt')
    p.write_text(''.join(json.dumps(dict(trial=2,index=3,rep=0,mode=s,cached=c))+'\\n' for s,c in items))
    try: return m['join']([p],**kw)
    except ValueError: return None
pairs=[('a',4),('b',4)]
assert check(pairs) is None and check(pairs,allow_cached=True)
assert check(pairs+[('c',5)],allow_cached=True) is None
assert check(pairs+pairs,allow_cached=True) is None
assert '--allow-cached' in Path('compare.py').read_text()
""",
    ),
    Job(
        "rowcopy",
        "train",
        "bench/speed_report.py",
        "collect() mutates records supplied by its reader for auto profiles. Stop mutating the input "
        "and make repeated calls on the same records produce identical results. Keep the existing auto mode names.",
        """
rows = [dict(case='q',rep=0,n=3,count=3,profile='auto',mode=s,prompt=1,cached=0) for s in ('stock','abc')]
def call(): return m['collect'](['p'],reader=lambda path:rows)
a=call()
assert a[1]==['auto','auto-abc'] and call()==a
assert [r['mode'] for r in rows]==['stock','abc']
""",
    ),
    Job(
        "required",
        "dev",
        "router/toolslab.py",
        "Tighten _schema() validation. A function is invalid if a required key is repeated, "
        "is not a string or has a properties entry that isn't an object. Continue to allow optional extra properties.",
        """
def schema(keys, spec):
    return m['_schema']([dict(type='function',function=dict(name='read',parameters=dict(required=keys,properties={'path':spec,'extra':{}})))])
assert schema(['path'],{}) == {'read'}
for k,v in [(['path','path'],{}), ([{}],{}), (['path'],None), (['path'],42)]:
    assert schema(k,v)==set()
""",
    ),
    Job(
        "periods",
        "dev",
        "bench/loops.py",
        "Add a keyword argument min_repeats=2 to block(). Return zeros when no run reaches that many copies. "
        "Reject values less than two. Preserve the smallest-period tie break and the old default behaviour.",
        """
block=m['block']
assert block('abcabc') == (0,3,2,6)
assert block('abcabc',min_repeats=3)==(0,0,0,0)
assert block('abcabczzzz',min_repeats=3)==(6,1,4,4)
try: block('x',min_repeats=1)
except ValueError: pass
else: raise AssertionError('missing check')
""",
    ),
]


def main(jobs=JOBS):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--tasks", nargs="+", choices=[j.key for j in jobs])
    a = p.parse_args()
    dest = a.dest.resolve()
    if (
        dest.suffix
        or not dest.is_relative_to(root.resolve())
        or dest.exists()
        or dest.with_suffix(".jsonl").exists()
    ):
        p.error("choose a fresh directory in .local")
    if any(k.startswith("ENVDRAFT_") for k in os.environ):
        p.error("remove ENVDRAFT overrides before capturing stock traces")
    for port in (18381, 18382):
        ensure_free(port)
    state = dest / "agent"
    state.mkdir(mode=0o700, parents=True)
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
        dest.with_suffix(".jsonl").open("x") as out,
    ):
        for j in jobs:
            if a.tasks and j.key not in a.tasks:
                continue
            tag = "module-" + j.key
            trial = state / j.key
            result = run_files(
                trial, {"tag": tag, "split": j.split}, *j.fixture(), mode="stock"
            )
            if not result.get("timeout"):
                rows = gather(state, dest, tag, j)
                for row in rows:
                    print(json.dumps(row), file=out)
                out.flush()
                result.update(requests=len(rows), tokens=sum(r["n"] for r in rows))
            (trial / "result.json").write_text(json.dumps(result))
            print(result, flush=True)


if __name__ == "__main__":
    main()
