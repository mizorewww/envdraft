"""Small independent maintenance tasks for unmodified Pi, outside Terminal-Bench.

Each task has an initial implementation, a visible regression and a separate
grading assertion supplied only after the agent exits. Keep splits by project.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Project:
    key: str
    split: str
    issue: str
    code: str
    visible: str
    hidden: str


PROJECTS = [
    Project(
        "slices",
        "train",
        "Produce consecutive batches and include the final partial one. Reject nonpositive sizes.",
        """def batches(seq, size):
    return [seq[i:i+size] for i in range(0, len(seq)-size+1, size)]
""",
        "assert batches([3,4,5,6,7], 3)==[[3,4,5],[6,7]]",
        "assert batches([],2)==[] and batches('abc',2)==['ab','c']",
    ),
    Project(
        "natural",
        "train",
        "Sort file names case-insensitively, comparing every sequence of decimal digits as an integer. Ties keep insertion order.",
        """def ordered(names):
    return sorted(names, key=str.lower)
""",
        "assert ordered(['z10','Z2','z1'])==['z1','Z2','z10']",
        "assert ordered(['a1b9','a1b02','A1b2'])==['a1b02','A1b2','a1b9']",
    ),
    Project(
        "windows",
        "train",
        "Merge all overlapping or touching closed intervals. Unsorted input is allowed. Do not mutate the inputs.",
        """def merge(ranges):
    result = []
    for a,b in ranges:
        if result and result[-1][1]>a:
            result[-1]=(result[-1][0], b)
        else:
            result.append((a,b))
    return result
""",
        "assert merge([(5,6),(1,5),(7,9)])==[(1,6),(7,9)]",
        "x=[(3,4),(1,9)]; assert merge(x)==[(1,9)] and x[0]==(3,4)",
    ),
    Project(
        "catalog",
        "train",
        "Build a dictionary of product id to quantity from a CSV string. Quoted commas are valid and repeated ids must sum. No header.",
        """def load(text):
    return {k:int(v) for k,v in (line.split(',') for line in text.splitlines())}
""",
        r"""assert load('"Tea, green",3\nmilk,2\nmilk,4') == {'Tea, green':3,'milk':6}""",
        r"""assert load('b,1\r\nb,-1\r\n')=={'b':0}""",
    ),
    Project(
        "dotted",
        "train",
        "Resolve dot paths through nested dicts and lists with numeric list indices. Return the caller's default on missing fields and preserve actual None.",
        """def get(obj, path, default=None):
    for name in path.split('.'):
        obj = obj.get(name) or default
    return obj
""",
        "assert get({'rows':[{'x':0}]},'rows.0.x',7)==0",
        "assert get({'a':None},'a',33) is None and get({'b':[]},'b.2.c',4)==4",
    ),
    Project(
        "cash",
        "train",
        "Round a decimal amount supplied as text to integer cents. Half cents round away from zero. Avoid binary floating point errors.",
        """def cents(value):
    return round(float(value)*100)
""",
        "assert cents('1.005')==101 and cents('-1.005')==-101",
        "assert cents('900719925474099.995')==90071992547410000",
    ),
    Project(
        "order",
        "train",
        "List prerequisites before dependents for every node including leaves absent from the mapping. Visit nodes in insertion order, preserve child order and reject dependency cycles with ValueError.",
        """def build(graph):
    return list(graph)
""",
        "assert build({'app':['lib','ui'],'lib':['core']})==['core','lib','ui','app']",
        "try:\n    build({'x':['y'],'y':['x']})\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('cycle')",
    ),
    Project(
        "clock",
        "train",
        "Parse ISO 8601 timestamps, assume UTC for naive input, and return whole seconds from start to end, including negative differences and timezone offsets.",
        """from datetime import datetime

def elapsed(start,end):
    return (datetime.fromisoformat(end)-datetime.fromisoformat(start)).seconds
""",
        "assert elapsed('2024-01-01T00:00:00','2024-01-02T01:00:00Z')==90000",
        "assert elapsed('2024-05-02T09:30:00+02:00','2024-05-02T05:30:00Z')==-7200",
    ),
    Project(
        "rle",
        "train",
        "Run-length encode an arbitrary iterable to a list of (value,count). Support None, unhashable elements, and generators. Preserve nonconsecutive runs.",
        """def runs(items):
    return [(item, items.count(item)) for item in set(items)]
""",
        "assert runs(iter('aabbba'))==[('a',2),('b',3),('a',1)]",
        "assert runs([[],[],None])==[([],2),(None,1)]",
    ),
    Project(
        "matrix",
        "train",
        "Transpose ragged rows, padding missing cells with fill. Empty input yields an empty list.",
        """def transpose(rows,fill=None):
    return list(map(list,zip(*rows)))
""",
        "assert transpose([[1,2],[3]],0)==[[1,3],[2,0]]",
        "assert transpose([[2],[],[4]],'x')==[[2,'x',4]] and transpose([])==[]",
    ),
    Project(
        "retry",
        "train",
        "Call a function at most limit times. Retry only OSError and re-raise the last one on exhaustion. Return the first successful result, including falsey values.",
        """def retry(fn,limit):
    for _ in range(limit):
        try:
            if fn():
                return fn()
        except Exception:
            continue
""",
        "values=iter([0,1,2]); assert retry(lambda:next(values),3)==0 and next(values)==1",
        "try:\n    retry(lambda:1/0,3)\nexcept ZeroDivisionError:\n    pass\nelse:\n    raise AssertionError",
    ),
    Project(
        "histogram",
        "train",
        "Return the k most frequent words with counts. Tokenize Unicode letters only, normalize with casefold, order ties alphabetically. Ignore punctuation and digits.",
        """from collections import Counter

def frequent(text,k):
    return Counter(text.split()).most_common(k)
""",
        "assert frequent('B b. A a 77',2)==[('a',2),('b',2)]",
        "assert frequent('Straße! strasse 12a',1)==[('strasse',2)]",
    ),
    Project(
        "tagdiff",
        "train",
        "Return sorted added and removed tags in this order. Treat tag lists as sets, ignoring duplicates and empty strings.",
        """def diff(old,new):
    return [x for x in old if x not in new], [x for x in new if x not in old]
""",
        "assert diff(['x','a'],['b','a','b'])==(['b'],['x'])",
        "assert diff(['z','c',''],['k',''])==(['k'],['c','z'])",
    ),
    Project(
        "moving",
        "train",
        "Return a rolling arithmetic mean for every complete window from an iterable in O(n) time and O(width) auxiliary memory. Reject width less than one.",
        """def rolling(nums,width):
    return [sum(nums[i:i+width])/width for i in range(len(nums)-width)]
""",
        "assert rolling(iter([1,2,3,4]),2)==[1.5,2.5,3.5]",
        "assert rolling([0,8,1],3)==[3] and rolling([5],2)==[]",
    ),
    Project(
        "mapping",
        "dev",
        "Deep merge two dictionaries into a new dictionary. Recursively merge nested dicts only. Replace lists, and make sure mutating the result cannot change either input.",
        """def combine(left,right):
    left.update(right)
    return left
""",
        "x={'a':{'x':1}}; assert combine(x,{'a':{'y':2}})=={'a':{'x':1,'y':2}} and x=={'a':{'x':1}}",
        "a={'k':[1]}; c=combine({},a); c['k'].append(2); assert a=={'k':[1]}",
    ),
    Project(
        "factors",
        "dev",
        "Return the prime factors of a positive integer, in ascending order with multiplicity. Factorization of 1 is empty.",
        """def factors(n):
    return [i for i in range(2,n) if n%i==0]
""",
        "assert factors(12)==[2,2,3] and factors(1)==[]",
        "assert factors(97)==[97] and factors(81)==[3,3,3,3]",
    ),
    Project(
        "validate",
        "dev",
        "Check whether parentheses and square and curly brackets are balanced and properly nested. Ignore all other characters.",
        """def balanced(text):
    return text.count('(')==text.count(')')
""",
        "assert not balanced('([)]') and balanced('{a:[1]}')",
        "assert not balanced('}{') and balanced('a')",
    ),
    Project(
        "leaderboard",
        "test",
        "Assign dense ranks to scores in their original input order. Largest is 1, equal scores have equal rank, and ranks have no gaps.",
        """def rank(scores):
    return [sorted(scores,reverse=True).index(x)+1 for x in scores]
""",
        "assert rank([50,10,50,20])==[1,3,1,2]",
        "assert rank([-10,-20,-10,0])==[2,3,2,1] and rank([])==[]",
    ),
    Project(
        "duration",
        "test",
        "Convert a compact duration such as 1h20m5s to integer seconds. Allow nonnegative integer components in descending unit order only. Raise ValueError for invalid or empty input.",
        """def seconds(text):
    return int(text.rstrip('s'))
""",
        "assert seconds('1h2m3s')==3723 and seconds('15s')==15",
        "try:\n    seconds('5s1m')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError",
    ),
    Project(
        "groups",
        "test",
        "Group dictionaries by the given tuple of keys, retaining row order. Missing keys have a None value and group keys are tuples even when there is one field.",
        """def group(rows,fields):
    return {tuple(r[k] for k in fields):[r] for r in rows}
""",
        "rows=[{'x':1,'z':4},{'x':1}]; assert group(rows,['x'])=={(1,):rows}",
        "rows=[{},{}]; assert group(rows,['a','b'])=={(None,None):rows}",
    ),
]
