"""Single-file maintenance requests from three real EnvDraft changes.

Read only the starting revision with Git. The runner sends the hidden
checks to the disposable container on stdin once Pi has finished.
"""

import subprocess
from pathlib import Path

START = "110af0cd6347af591f1bcf860ec56bf3d9272227"
TASKS = {
    "extract": (
        "tuning/rollout.py",
        (
            "Extract fixture(project, *, regressions=False) from run() so a live runner "
            "can reuse the exact same project. Have it return (files, prompt, test) and "
            "call it from run(). Preserve behavior for both kinds of project."
        ),
    ),
    "exit": (
        "bench/swe300.py",
        (
            "Make the speed gate fail if any request ends for a reason other than "
            "stop or tool_calls, even when throughput is high. Keep all rows in the CSV. "
            "Make the CLI exit nonzero whenever the gate fails."
        ),
    ),
    "single": (
        "bench/fusion_terminal.py",
        (
            "Allow a one-mode run without stock. For multiple modes still require stock. "
            "With no reference leave tokens_match and responses_match empty (None). "
            "Add decoded and decode_tps fields to each row. Subtract the first token "
            "of every request, round throughput to 3 decimals and leave it empty if "
            "decode time is zero. Preserve the existing fields and paired behavior."
        ),
    ),
}

# Model, network and container modules are not part of the isolated file task.
SETUP = """
import csv, io, json, os, runpy, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
for name in ('bench','router','tuning','httpx','bench.run','bench.width_pair',
             'router.localpi','tuning.live','tuning.projects','bench.swe','router.bank'):
    sys.modules[name]=MagicMock()
sys.modules['router.bank'].MODES={'stock':0,'toolwide':29}
sys.modules['bench.width_pair'].root=Path('.')
sys.modules['bench.run'].TASKS={'sample':'abc'}
"""

EXTRACT = """
pr=SimpleNamespace(key='rounding', split='test', issue='Round cents.',
                   code='def f():return 2', visible='assert f()>0', hidden='assert f()==2')
assert 'fixture' in mod
for flag in (False, True):
    args=[]
    original['run'].__globals__['run_files']=lambda *a,**k:args.append((a,k))
    original['run'](pr,Path('.'),'check',regressions=flag)
    expected=args[0][0][2:]
    assert mod['fixture'](pr,regressions=flag)==expected
    run=mod['run']
    visited=[]
    def hook(*a,**k):
        visited.append(1)
        return mod['fixture'](*a,**k)
    run.__globals__.update(fixture=hook,run_files=lambda *a,**k: (a,k))
    assert run(pr,Path('.'),'check',regressions=flag)==args[0]
    assert visited
"""

EXIT = """
def rows():
    return [dict(case=k, digest=k, route='toolwide', rep=i, n=32, decode=100,
                cycles=5, rows=40, switched=0, audit=dict(prompt=10,count=32,
                cached=0,finish='tool_calls')) for i in range(3) for k in mod['CASES']]
for kind,n,ok in [('stop',32,True),('length',32,False),('aborted',32,False),('stop',31,False)]:
    data=rows()
    for r in data:
        r['n']=r['audit']['count']=n
    data[-1]['audit']['finish']=kind
    out=io.StringIO()
    assert bool(mod['summarize'](data,'toolwide',csv.writer(out)))==ok
    assert len(list(csv.reader(io.StringIO(out.getvalue()))))==len(data)
main=mod['main']
for reason,status in [('stop',True),('length',False)]:
    data=rows()
    data[0]['audit']['finish']=reason
    main.__globals__.update(traces=lambda *_: [(k,{},None) for k in mod['CASES']],
                            run_round=lambda i,*a:[r for r in data if r['rep']==i])
    sys.argv=['app','--mode','toolwide','--id',reason,'--save',reason+'.csv']
    try: rc=main()
    except SystemExit as exc:rc=exc.code
    assert (not rc)==status
    assert len(Path(reason+'.csv').read_text().splitlines())==1+len(data)
"""

SINGLE = """
def trial(mode,ms):
    return json.dumps(dict(mode=mode,timing=dict(predicted_n=104,predicted_ms=ms),
        requests=4,tools=3,tests=dict(passed=1,tests=2),stop='stop',reward=0,
        agent_seconds=4,native=dict(cycles=7,switched=1),output_hashes=['same'],
        tokens_sha256=[mode]))
mod['run'].__globals__.update(command=lambda *a:None)
for modes,ms in [(['toolwide'],0),(['toolwide'],301),(['toolwide','stock'],301)]:
    with patch.object(Path,'read_text',side_effect=[trial(m,ms) for m in modes]):
        actual=list(mod['run']('sample',modes,'check'))
    assert len(actual)==len(modes)
    r=actual[0]
    assert r['passed']==1 and r['tokens']==104 and r['decoded']==100
    assert r['decode_tps']==(round(100000/ms,3) if ms else None)
    assert r['tokens_match']==(0 if len(modes)>1 else None)
    assert r['responses_match']==(1 if len(modes)>1 else None)
main=mod['main']
class Started(Exception):pass
def check(port): raise Started
main.__globals__['ensure_free']=check
for modes,valid in [(['toolwide'],True),(['stock','toolwide'],True),(['toolwide','ar'],False)]:
    sys.modules['router.bank'].MODES['ar']=1
    sys.argv=['app','--modes',*modes,'--id','demo','--save','out.csv']
    try:main()
    except Started:assert valid
    except SystemExit:assert not valid
    else:raise AssertionError('unexpected CLI exit')
"""


def jobs():
    for key, (relative, issue) in TASKS.items():
        source = subprocess.check_output(
            ["git", "show", f"{START}:{relative}"]
        ).decode()
        name = Path(relative).name
        prompt = (
            f"Update {name} in this directory. {issue} Only this module is available. "
            "Check your change with Python and summarize what changed."
        )
        grade = SETUP + f"mod=runpy.run_path({name!r})\n"
        if key == "extract":
            grade += f"original={{}}\nexec({source!r},original)\n" + EXTRACT
        else:
            grade += EXIT if key == "exit" else SINGLE
        yield key, ({name: source}, prompt, grade)
