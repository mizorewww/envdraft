"""Additional Pi maintenance traces on isolated copies of Python modules."""

import sysconfig
from dataclasses import dataclass
from pathlib import Path

from tuning.repo_rollout import main


@dataclass(frozen=True)
class LibraryJob:
    key: str
    module: str
    issue: str
    checks: str
    split: str = "train"

    def fixture(self):
        # Avoid shadowing standard library modules during tests.
        name = f"work_{self.module}.py"
        lib = Path(sysconfig.get_path("stdlib"))
        code = (lib / f"{self.module}.py").read_text(encoding="utf-8")
        prompt = (
            f"Please update {name}, the only module in this checkout. {self.issue} "
            "Keep the existing API working by default. Add regression tests using "
            "unittest, run them locally, and summarize your change."
        )
        return {name: code}, prompt, f"import work_{self.module} as m\n" + self.checks


JOBS = [
    LibraryJob(
        "linerange",
        "linecache",
        "Add getlines_range(filename, start, end, module_globals=None) using getlines. "
        "Use one-based inclusive line numbers. Clip to the file and return [] for missing files or inverted bounds. Export the new function.",
        r"""
from pathlib import Path
p = Path('fixture.txt')
p.write_text('one\ntwo\nthree\n')
f = m.getlines_range
assert f(str(p), 2, 3) == ['two\n','three\n']
assert f(str(p), -1, 1) == ['one\n']
assert f(str(p), 3, 9) == ['three\n']
assert f(str(p), 3, 2) == [] and f('missing-file',1,2) == []
assert 'getlines_range' in m.__all__
""",
    ),
    LibraryJob(
        "wildcards",
        "fnmatch",
        "Add filterfalse(names, pat) for non-matches. Both filter and filterfalse should accept "
        "the keyword case_sensitive, default None for OS behavior. True is exact and False ignores case. "
        "Keep original spelling and order. Support bytes too.",
        """
names = ['A.py','b.PY','c.txt','A.py']
assert m.filter(names,'*.py',case_sensitive=True) == ['A.py','A.py']
assert m.filter(iter(names),'*.py',case_sensitive=False) == ['A.py','b.PY','A.py']
assert m.filterfalse(names,'*.py',case_sensitive=False) == ['c.txt']
assert m.filterfalse([b'A',b'b'],b'a',case_sensitive=False) == [b'b']
assert m.filterfalse(['p.py', 'x'], '*.py') == ['x']
""",
    ),
    LibraryJob(
        "palette",
        "colorsys",
        "Add rgb_to_hex(r, g, b, *, uppercase=False) for unit floats and hex_to_rgb(text) "
        "for 3 or 6 hex digits with optional #. Round channels to the nearest integer. "
        "Emit a leading #. Invalid channels and malformed strings must raise ValueError. Export both.",
        """
assert m.rgb_to_hex(1,0.5,0)=='#ff8000'
assert m.rgb_to_hex(1,0,1,uppercase=True)=='#FF00FF'
assert m.hex_to_rgb('#Fa0') == (1,170/255,0)
assert m.hex_to_rgb('ff00FF') == (1,0,1)
assert {'hex_to_rgb','rgb_to_hex'} <= set(m.__all__)
for f,args in [(m.hex_to_rgb,('##abc',)),(m.hex_to_rgb,('1234',)),(m.rgb_to_hex,(-1,0,0))]:
    try: f(*args)
    except ValueError: pass
    else: raise AssertionError(args)
""",
    ),
    LibraryJob(
        "cancelgroup",
        "sched",
        "Add scheduler.cancel_all(action=None) returning the number of removed events. "
        "Remove all events when omitted. Otherwise remove only events whose action is "
        "the same callable by identity. Preserve locking and the order of remaining events.",
        """
s=m.scheduler(lambda: 1,lambda _:None)
log=[]
def a(): log.append('a')
def b(): log.append('b')
s.enter(0,2,a)
s.enter(0,3,b)
s.enter(0,1,a)
assert s.cancel_all(a)==2 and s.cancel_all(a)==0
s.run()
assert log==['b']
s.enter(0,1,a)
s.enter(0,2,b)
assert s.cancel_all()==2 and s.empty()
""",
    ),
    LibraryJob(
        "descending",
        "bisect",
        "Support a keyword-only reverse=False on bisect_left and bisect_right. "
        "With reverse=True the input is sorted descending. Preserve key, lo, hi and the bisect alias. "
        "Check behavior when the C accelerator is installed.",
        """
x=[9,7,5,5,2]
assert m.bisect_left(x,5,reverse=True)==2
assert m.bisect_right(x,5,reverse=True)==4
assert m.bisect(x,5,reverse=True)==4
assert m.bisect_left(x,8,lo=2,hi=4,reverse=True)==2
assert m.bisect_right(['aaaa','bb','cc','d'],2,key=len,reverse=True)==3
assert m.bisect([1,2,2],2)==3
""",
    ),
    LibraryJob(
        "renderdict",
        "reprlib",
        "Let Repr accept a keyword-only sort_keys=True. False must preserve dict insertion "
        "order, also for nested dictionaries and truncated output. Don't change set formatting.",
        """
d={'b':1,'a':2,'c':3}
assert m.Repr().repr(d)=="{'a': 2, 'b': 1, 'c': 3}"
assert m.Repr(sort_keys=False,maxdict=2).repr(d)=="{'b': 1, 'a': 2, ...}"
assert m.Repr(sort_keys=False).repr({'x':d}) == str({'x':d})
assert m.Repr(sort_keys=False).repr({1,2})==m.Repr().repr({1,2})
""",
    ),
    LibraryJob(
        "batchorder",
        "graphlib",
        "Add TopologicalSorter.static_batches() yielding a tuple of all currently ready nodes "
        "at each stage, in get_ready() order. Match static_order's cycle and reuse behavior.",
        """
t=m.TopologicalSorter({'x':('a','b'),'y':('a',),'z':('x','y')})
assert list(t.static_batches()) == [('a','b'),('x','y'),('z',)]
assert list(m.TopologicalSorter().static_batches()) == []
try: list(m.TopologicalSorter({'x':('x',)}).static_batches())
except m.CycleError: pass
else: raise AssertionError()
""",
    ),
    LibraryJob(
        "quoteall",
        "shlex",
        "Add keyword-only force=False to quote and join. With force=True single-quote even "
        "safe words. Preserve the escaping of embedded apostrophes and empty strings.",
        r"""
words=['cd','/tmp',"a'b",'','a b']
assert m.quote('abc',force=True)=="'abc'"
assert m.quote('abc')=='abc'
assert m.join(['a','b'],force=True)=="'a' 'b'"
assert m.split(m.join(iter(words),force=True))==words
assert m.split(m.join(words))==words
""",
    ),
    LibraryJob(
        "templatego",
        "string",
        "Add Template.missing(mapping) returning a list of identifiers that aren't present in "
        "the mapping, in order of first occurrence without duplicates. Ignore escaped delimiters. "
        "Raise ValueError for invalid templates, and support subclasses with another delimiter.",
        """
assert m.Template('$x $y $z $x $$').missing({'y':None})==['x','z']
assert m.Template('$x').missing({'x':0})==[]
class T(m.Template): delimiter='%'
assert T('%foo $bar %foo').missing({})==['foo']
try: m.Template('$?').missing({})
except ValueError: pass
else: raise AssertionError()
""",
        "dev",
    ),
    LibraryJob(
        "filedetail",
        "filecmp",
        "Add cmpfiles_details(a,b,common,shallow=True) returning a dict from each common filename "
        "to 'same', 'different' or 'error', in input order. Reuse existing comparison logic, "
        "support iterators, and export the new function.",
        """
from pathlib import Path
for n in ['dir1','dir2']:
    p=Path(n)
    p.mkdir()
    (p/'same').write_text('a')
    (p/'diff').write_text(n)
keys=['diff','missing','same']
out=m.cmpfiles_details('dir1','dir2',iter(keys),shallow=False)
assert list(out)==keys and list(out.values())==['different','error','same']
assert m.cmpfiles_details('dir1','dir2',[])=={}
assert 'cmpfiles_details' in m.__all__
""",
        "dev",
    ),
]


if __name__ == "__main__":
    main(JOBS)
