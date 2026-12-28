#!/usr/bin/env python3
"""
Phase 2: Generate 240 diverse, MBPP-decontaminated router TRAIN prompts (80 per task).

IMPORTANT: Does NOT generate the 60 held-out prompts — the user will write those manually.

Target mix per class (80 each = 240 total):
  - write   : 40 without code (50%) + 40 with code (50%; e.g. extend class, write tests, finish stub)
  - debug   : 24 without code (30%) + 56 with code (70%; mix of with & without tracebacks)
  - analyse : 24 without code (30%) + 56 with code (70%; mix of smelly & clean snippets)

Style & anti-cheating:
  - Varied, casual wording in all three classes (lowercase, terse, conversational, questions).
  - Mix of ``` fenced and unfenced raw Python snippets across all three classes.
  - Zero task-label leakage, zero exact duplicates, zero MBPP overlap (all splits).
  - Marked status='pending_user_review'.

Outputs go to `data/router/` (gitignored).
"""
import argparse
import json
import pathlib
import random
import re
import sys
from typing import List, Optional, Tuple

from prepare_corpus import MBPPIndex, exact_hash

FORBIDDEN_LABELS_RE = re.compile(
    r"(?:\[(?:write|debug|analyse|analyze)\]|###\s*task\b|\btask\s*:\s*(?:write|debug|analyse|analyze)\b|\bexpert\s+[012]\b)",
    re.IGNORECASE,
)

# Helper tuples: (text, has_code, is_fenced_or_None, has_traceback_or_None)
PromptEntry = Tuple[str, bool, Optional[bool], Optional[bool]]


def _fmt_code(lead: str, code: str, fenced: bool, tail: str = "") -> str:
    body = f"```python\n{code.strip()}\n```" if fenced else code.strip()
    parts = [lead.strip(), body]
    if tail.strip():
        parts.append(tail.strip())
    return "\n\n".join(parts) if fenced else "\n".join(parts)


# ---------------------------------------------------------------------------
# 80 WRITE prompts: 40 without code + 40 with code (24 fenced, 16 unfenced)
# ---------------------------------------------------------------------------
WRITE_NO_CODE: List[str] = [
    "need a quick function to group dicts by a key and keep insertion order",
    "build an LRU cache class in pure python, O(1) get and put",
    "can you flatten arbitrarily nested lists/tuples into one flat list?",
    "merge overlapping [start, end] integer intervals",
    "rotate an NxN matrix 90 degrees clockwise in place",
    "min-heap priority queue wrapper using heapq pls",
    "implement a Trie with insert, search, starts_with",
    "invert a dict where multiple keys can point to the same value",
    "chunk(iterable, size) generator yielding lists",
    "ring buffer with fixed capacity that drops the oldest item when full",
    "union-find with path compression and union by rank",
    "top-k most frequent items from any iterable stream",
    "snake_case to camelCase converter that preserves leading underscores",
    "parse key=value lines ignoring blank lines and # comments",
    "word-wrap prose to a max column width without splitting words",
    "strip ANSI color codes and collapse weird whitespace",
    "turn titles like 'Hello, World! 2026' into clean url slugs",
    "check if (), [], {} brackets are balanced in a string",
    "run-length encode and decode for ascii text",
    "format a byte count like 15360 into '15.0 KB'",
    "mask all but the last 4 chars of an account id",
    "levenshtein edit distance between two strings",
    "safe {name} template formatter that leaves unknown keys untouched",
    "sliding character n-gram generator over a sentence",
    "weighted moving average helper for a list of floats",
    "prime factorization of a positive int as {prime: exponent}",
    "leftmost binary search insert position",
    "evaluate a Reverse Polish Notation expression list",
    "cosine similarity for two float vectors, return 0.0 on zero vector",
    "numerically stable softmax without numpy",
    "business days counter (Mon-Fri) between two date objects",
    "turn seconds like 3725 into '1h 2m 5s'",
    "token bucket rate limiter using time.monotonic",
    "retry decorator with exponential backoff and jitter",
    "frozen semver dataclass (major, minor, patch) with ordering",
    "tiny pub-sub event bus: subscribe, unsubscribe, emit",
    "Kahn's topological sort, raise ValueError if there's a cycle",
    "dijkstra shortest path with heapq for non-negative weights",
    "deep_merge(base, override) for nested config dicts",
    "stream sha256 checksum of a file in 64KB chunks",
]

WRITE_WITH_CODE_SPECS: List[Tuple[str, str, str, bool]] = [
    # (lead, code, tail, fenced) — 24 fenced, 16 unfenced = 40 total
    ("extend this Counter-like class with a merge(other) method and a to_dict() helper",
     "class Tally:\n    def __init__(self):\n        self._counts = {}\n    def add(self, key, n=1):\n        self._counts[key] = self._counts.get(key, 0) + n",
     "", True),
    ("write pytest unit tests covering normal and edge cases for this function",
     "def clamp(x, lo, hi):\n    if lo > hi:\n        raise ValueError('bad bounds')\n    return max(lo, min(hi, x))",
     "", True),
    ("finish the body of this stubbed helper",
     "def parse_duration(text: str) -> int:\n    \"\"\"Convert strings like '2h30m', '45s', '1h' into total seconds.\"\"\"\n    raise NotImplementedError",
     "", False),
    ("add a reset() and peek() method to this queue class",
     "from collections import deque\nclass BoundedQueue:\n    def __init__(self, maxlen):\n        self._q = deque(maxlen=maxlen)\n    def push(self, x):\n        self._q.append(x)",
     "", True),
    ("can you write parameterized pytest tests for this slug function?",
     "import re\ndef slugify(s):\n    s = re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')\n    return s",
     "", True),
    ("add TTL expiry support to this tiny cache",
     "class SimpleCache:\n    def __init__(self):\n        self._store = {}\n    def set(self, k, v):\n        self._store[k] = v\n    def get(self, k, default=None):\n        return self._store.get(k, default)",
     "", False),
    ("implement to_json() and from_json() classmethod on this dataclass",
     "from dataclasses import dataclass\nfrom datetime import date\n@dataclass\nclass Note:\n    title: str\n    created: date",
     "", True),
    ("write unit tests (with tmp_path) for this config loader",
     "import json\nfrom pathlib import Path\ndef load_cfg(path: Path) -> dict:\n    if not path.exists():\n        return {}\n    return json.loads(path.read_text(encoding='utf-8'))",
     "", True),
    ("convert this list-returning function into a lazy generator",
     "def read_nonempty(lines):\n    out = []\n    for ln in lines:\n        s = ln.strip()\n        if s and not s.startswith('#'):\n            out.append(s)\n    return out",
     "", False),
    ("add __repr__ and __eq__ and scalar division to this vector",
     "class Vec2:\n    def __init__(self, x, y):\n        self.x, self.y = x, y\n    def __add__(self, o):\n        return Vec2(self.x + o.x, self.y + o.y)",
     "", True),
    ("implement the missing find_all method below",
     "class TagIndex:\n    def __init__(self):\n        self.by_tag = {}\n    def add(self, item_id, tags):\n        for t in tags:\n            self.by_tag.setdefault(t, set()).add(item_id)\n    def find_all(self, tags):\n        # return items matching every tag\n        ...",
     "", False),
    ("add input validation and custom ValueError messages to this helper",
     "def split_bill(total, people, tip_pct=0.0):\n    return round(total * (1 + tip_pct / 100) / people, 2)",
     "", True),
    ("write tests covering ties, empty input, and single item for this",
     "def top_n(pairs, n):\n    return sorted(pairs, key=lambda p: (-p[1], p[0]))[:n]",
     "", True),
    ("subclass this base parser so it parses semicolon-delimited rows",
     "class LineParser:\n    sep = ','\n    def parse(self, line):\n        return [p.strip() for p in line.split(self.sep)]",
     "", False),
    ("add async context manager methods (__aenter__/__aexit__) here",
     "class FakeConn:\n    def __init__(self, name):\n        self.name = name\n        self.open = False",
     "", True),
    ("wrap this function with a decorator that logs elapsed ms",
     "def compute_primes(limit):\n    return [n for n in range(2, limit) if all(n % d for d in range(2, int(n**0.5)+1))]",
     "", False),
    ("add undo() support to this text buffer",
     "class TextBuf:\n    def __init__(self):\n        self.text = ''\n    def append(self, s):\n        self.text += s",
     "", True),
    ("write unittest.TestCase tests for this date helper",
     "from datetime import date\ndef is_leap(year: int) -> bool:\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
     "", True),
    ("implement __iter__ so I can loop over nodes in level order",
     "class Node:\n    def __init__(self, val, left=None, right=None):\n        self.val, self.left, self.right = val, left, right",
     "", False),
    ("add a CLI argparse wrapper around this function with --input and --top",
     "from collections import Counter\ndef word_freq(text, top=10):\n    return Counter(text.lower().split()).most_common(top)",
     "", True),
    ("extend this dict-like wrapper with pop() and setdefault()",
     "class CaseInsensitiveDict:\n    def __init__(self):\n        self._d = {}\n    def __setitem__(self, k, v):\n        self._d[k.lower()] = v\n    def __getitem__(self, k):\n        return self._d[k.lower()]",
     "", True),
    ("finish this binary tree height function recursively and iteratively",
     "def tree_height(root):\n    # return 0 for None, 1 for leaf\n    pass",
     "", False),
    ("add type annotations and google-style docstring to this",
     "def windowed(seq, k):\n    for i in range(len(seq) - k + 1):\n        yield tuple(seq[i:i+k])",
     "", True),
    ("write a companion decode() for this encoder",
     "def encode_pairs(d):\n    return '&'.join(f'{k}={v}' for k, v in sorted(d.items()))",
     "", False),
    ("add a dry_run=False flag that returns planned renames instead of applying them",
     "from pathlib import Path\ndef lower_ext(folder):\n    for p in Path(folder).iterdir():\n        if p.is_file():\n            p.rename(p.with_suffix(p.suffix.lower()))",
     "", True),
    ("write tests using monkeypatch to test this env reader",
     "import os\ndef get_timeout(default=30):\n    raw = os.environ.get('APP_TIMEOUT')\n    return int(raw) if raw else default",
     "", True),
    ("implement __len__ and __contains__ for this range set",
     "class Span:\n    def __init__(self, start, end):\n        self.start, self.end = start, end",
     "", False),
    ("turn this script snippet into a reusable function taking input_path and out_path",
     "rows = []\nwith open('in.csv') as f:\n    for line in f:\n        rows.append(line.strip().split(','))\nprint(len(rows))",
     "", True),
    ("add a max_retries parameter with backoff to this fetch stub",
     "def fetch_item(client, item_id):\n    return client.get(item_id)",
     "", False),
    ("write hypothesis-free edge-case tests for this interval merger",
     "def merge_two(a, b):\n    if a[1] < b[0] or b[1] < a[0]:\n        return [a, b]\n    return [(min(a[0], b[0]), max(a[1], b[1]))]",
     "", True),
    ("extend this logger helper to also write JSON lines to a file",
     "class EventLog:\n    def __init__(self):\n        self.events = []\n    def log(self, kind, payload):\n        self.events.append({'kind': kind, 'payload': payload})",
     "", True),
    ("implement a thread-safe wrapper class around this counter",
     "class Hits:\n    def __init__(self):\n        self.n = 0\n    def inc(self):\n        self.n += 1",
     "", False),
    ("add batching support (size kwarg) to this callback runner",
     "def run_all(items, fn):\n    return [fn(x) for x in items]",
     "", True),
    ("write property-like round-trip tests for these two helpers",
     "def to_hex(bs):\n    return bs.hex()\ndef from_hex(s):\n    return bytes.fromhex(s)",
     "", False),
    ("add a filter_by(pred) method returning a new Table instance",
     "class Table:\n    def __init__(self, rows):\n        self.rows = list(rows)\n    def select(self, cols):\n        return Table([{c: r[c] for c in cols} for r in self.rows])",
     "", True),
    ("implement __enter__/__exit__ that restores the old level on exit",
     "class TempFlag:\n    def __init__(self, obj, attr, val):\n        self.obj, self.attr, self.val = obj, attr, val",
     "", True),
    ("finish this csv validator so it returns a list of (row_idx, reason) errors",
     "def validate_rows(rows, required_cols):\n    # check missing keys and blank values\n    ...",
     "", False),
    ("add caching with lru_cache or a manual dict to speed this up",
     "def ways(n):\n    if n <= 1:\n        return 1\n    return ways(n - 1) + ways(n - 2)",
     "", False),
    ("write tests checking invalid json, empty file, and nested dicts",
     "import json\ndef read_key(raw, key, default=None):\n    data = json.loads(raw)\n    return data.get(key, default)",
     "", True),
    ("add pagination helper (page, page_size) returning items plus total_pages",
     "class Catalog:\n    def __init__(self, items):\n        self.items = list(items)",
     "", False),
]

# ---------------------------------------------------------------------------
# 80 DEBUG prompts: 24 without code (30%) + 56 with code (70%: 34 with TB, 22 no TB)
# ---------------------------------------------------------------------------
DEBUG_NO_CODE: List[str] = [
    "my flask endpoint keeps returning 500 with KeyError 'user_id' when I post json",
    "getting ModuleNotFoundError: No module named 'utils' when running python pkg/main.py",
    "pytest hangs forever right after adding a threading.Lock inside my test",
    "script runs fine locally but crashes on windows with UnicodeDecodeError charmap codec",
    "my fastapi handler says 'coroutine was never awaited' in the logs",
    "why does python say 'cannot import name Foo from partially initialized module'?",
    "json.dumps blows up with TypeError: Object of type datetime is not JSON serializable",
    "after upgrading pandas, .append() started raising AttributeError on my DataFrame",
    "pip install succeeds but python still throws ModuleNotFoundError for that package",
    "my argparse script exits saying 'unrecognized arguments' whenever I pass a negative number",
    "getting RecursionError on a dataclass after adding a parent pointer and calling print()",
    "SQLite throws OperationalError: database is locked when two workers write at once",
    "my subprocess.run call hangs indefinitely when the child prints lots of stderr",
    "unittest discovery finds 0 tests even though my test functions start with test_",
    "why do I get PermissionError when trying to unlink a NamedTemporaryFile on windows?",
    "multiprocessing crashes on startup with 'An attempt has been made to start a new process before...'",
    "my csv output has an extra blank line between every row on windows",
    "getting BrokenPipeError when piping my python script into head",
    "float subtraction in my billing report outputs 0.19999999999999998 instead of 0.2",
    "my cron job fails with FileNotFoundError on relative paths even though it works from terminal",
    "why does torch say RuntimeError: Expected all tensors to be on the same device?",
    "getting SSL: CERTIFICATE_VERIFY_FAILED with urllib on a fresh venv",
    "my generator works once and then silently yields nothing on the second loop",
    "requests.get times out intermittently only inside docker, fine on host",
]

DEBUG_WITH_CODE_SPECS: List[Tuple[str, str, str, bool, bool]] = [
    # (lead, code, tail, fenced, has_traceback) — 34 with TB, 22 without TB = 56 total
    # 34 WITH traceback
    ("keeps blowing up on this call, help?",
     "def add_tax(price, rate=0.1):\n    return price + rate * price\nprint(add_tax('100'))",
     "TypeError: can't multiply sequence by non-int of type 'float'", True, True),
    ("why is items None here?",
     "items = [3, 1, 2]\nitems = items.sort()\nprint(len(items))",
     "TypeError: object of type 'NoneType' has no len()", False, True),
    ("crashes when formatting the string",
     "def greet(name, age):\n    return 'Hi ' + name + ', age ' + age\nprint(greet('Asha', 21))",
     "TypeError: can only concatenate str (not \"int\") to str", True, True),
    ("getting this slicing error",
     "data = ['a', 'b', 'c', 'd']\nmid = len(data) / 2\nprint(data[:mid])",
     "TypeError: slice indices must be integers or None or have an __index__ method", True, True),
    ("set creation fails",
     "unique = {[1, 2], [3, 4]}",
     "TypeError: unhashable type: 'list'", False, True),
    ("my sort key throws this",
     "records = [{'n': 2}, {'n': '3'}]\nrecords.sort(key=lambda r: r['n'])",
     "TypeError: '<' not supported between instances of 'str' and 'int'", True, True),
    ("word counter dies on first word",
     "counts = {}\nfor word in ['a', 'b', 'a']:\n    counts[word] += 1",
     "KeyError: 'a'", False, True),
    ("config lookup crashes on empty dict",
     "def get_port(cfg):\n    return cfg['server']['port']\nprint(get_port({}))",
     "KeyError: 'server'", True, True),
    ("fails removing absent tag",
     "tags = {'python', 'ml'}\ntags.remove('web')",
     "KeyError: 'web'", True, True),
    ("string format throws KeyError",
     "'{name} scored {pts}'.format(name='Kiran')",
     "KeyError: 'pts'", False, True),
    ("loop runs off the end",
     "arr = [10, 20, 30]\nfor i in range(len(arr) + 1):\n    print(arr[i])",
     "IndexError: list index out of range", True, True),
    ("pairwise diff crashes",
     "def diffs(xs):\n    return [xs[i + 1] - xs[i] for i in range(len(xs))]\nprint(diffs([1, 4, 9]))",
     "IndexError: list index out of range", False, True),
    ("empty list blows up pop()",
     "stack = []\ntop = stack.pop()",
     "IndexError: pop from empty list", True, True),
    ("unpacking crashes here",
     "a, b = [1, 2, 3]",
     "ValueError: too many values to unpack (expected 2)", False, True),
    ("int conversion fails on N/A",
     "raw = ['1', '2', 'N/A', '4']\nnums = [int(x) for x in raw]",
     "ValueError: invalid literal for int() with base 10: 'N/A'", True, True),
    ("json.loads won't parse this",
     "import json\nprint(json.loads(\"{'a': 1}\"))",
     "json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes", True, True),
    ("date parser complains about format",
     "from datetime import datetime\ndt = datetime.strptime('2026/27/12', '%Y-%m-%d')",
     "ValueError: time data '2026/27/12' does not match format '%Y-%m-%d'", True, True),
    ("mean crashes on empty input",
     "def mean(xs):\n    return sum(xs) / len(xs)\nprint(mean([]))",
     "ZeroDivisionError: division by zero", False, True),
    ("minmax fails when values are equal",
     "def minmax(xs):\n    lo, hi = min(xs), max(xs)\n    return [(x - lo) / (hi - lo) for x in xs]\nprint(minmax([5, 5, 5]))",
     "ZeroDivisionError: division by zero", True, True),
    ("hash bucket threw zero div",
     "def bucket(h, n):\n    return h % n\nprint(bucket(42, 0))",
     "ZeroDivisionError: integer division or modulo by zero", True, True),
    ("why does lowr fail?",
     "def clean(text):\n    return text.strip().lowr()\nprint(clean(' Hi '))",
     "AttributeError: 'str' object has no attribute 'lowr'", False, True),
    ("can't append to pt",
     "pt = (1, 2)\npt.append(3)",
     "AttributeError: 'tuple' object has no attribute 'append'", True, True),
    ("items() fails on pairs",
     "pairs = [('a', 1), ('b', 2)]\nfor k, v in pairs.items():\n    print(k, v)",
     "AttributeError: 'list' object has no attribute 'items'", True, True),
    ("regex group crashes when no match",
     "import re\nm = re.search(r'\\d+', 'abc')\nprint(m.group(0))",
     "AttributeError: 'NoneType' object has no attribute 'group'", False, True),
    ("typo somewhere in total_price",
     "def total_price(prices):\n    total = 0\n    for p in prices:\n        totl += p\n    return total\nprint(total_price([1, 2]))",
     "NameError: name 'totl' is not defined", True, True),
    ("unbound local on count",
     "count = 0\ndef inc():\n    count += 1\ninc()",
     "UnboundLocalError: cannot access local variable 'count' where it is not associated with a value", True, True),
    ("unbound result when x <= 0",
     "def check(x):\n    if x > 0:\n        result = 'pos'\n    return result\nprint(check(-1))",
     "UnboundLocalError: cannot access local variable 'result'", False, True),
    ("python refuses to run this def",
     "def is_even(n)\n    return n % 2 == 0",
     "SyntaxError: expected ':'", True, True),
    ("syntax error on if line",
     "if x = 5:\n    print('five')",
     "SyntaxError: invalid syntax. Maybe you meant '==' or ':=' instead of '='?", False, True),
    ("bad indent in def",
     "def hi():\nprint('hello')",
     "IndentationError: expected an indented block after function definition on line 1", True, True),
    ("missing closing paren somewhere",
     "print(sum([1, 2, 3]",
     "SyntaxError: '(' was never closed", False, True),
    ("factorial hits recursion limit",
     "def fact(n):\n    return n * fact(n - 1)\nprint(fact(5))",
     "RecursionError: maximum recursion depth exceeded", True, True),
    ("dict changed size while iterating",
     "d = {'a': 0, 'b': 1, 'c': 0}\nfor k, v in d.items():\n    if v == 0:\n        del d[k]",
     "RuntimeError: dictionary changed size during iteration", True, True),
    ("set mutation error",
     "s = {1, 2, 3}\nfor x in s:\n    if x % 2 == 0:\n        s.remove(x)",
     "RuntimeError: Set changed size during iteration", False, True),
    # 22 WITHOUT traceback (silent/logic bugs)
    ("this returns None instead of a sorted copy",
     "def sort_copy(xs):\n    return xs.sort()",
     "", True, False),
    ("gives 0 when every number is negative",
     "def find_max(nums):\n    best = 0\n    for n in nums:\n        if n > best:\n            best = n\n    return best",
     "", False, False),
    ("skips elements when removing evens",
     "nums = [2, 4, 6, 7, 8]\nfor n in nums:\n    if n % 2 == 0:\n        nums.remove(n)",
     "", True, False),
    ("updating grid[0][0] edits all three rows",
     "grid = [[0] * 3] * 3\ngrid[0][0] = 1",
     "", True, False),
    ("all lambdas print 2 instead of 0 1 2",
     "fns = [lambda: i for i in range(3)]\nprint([f() for f in fns])",
     "", False, False),
    ("previous calls leak into the next call's list",
     "def collect(x, bucket=[]):\n    bucket.append(x)\n    return bucket",
     "", True, False),
    ("sum stops one short of n",
     "def sum_range(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total",
     "", False, False),
    ("sorting says '10' comes before '2'",
     "vals = ['10', '2', '30', '4']\nprint(sorted(vals))",
     "", True, False),
    ("average formula gives wrong output",
     "def avg(a, b):\n    return a + b / 2",
     "", False, False),
    ("always returns True even for 'no'",
     "def is_yes(ans):\n    return ans == 'yes' or 'y'",
     "", True, False),
    ("hangs forever if I pass an odd number",
     "def count_down(n):\n    while n != 0:\n        print(n)\n        n -= 2",
     "", True, False),
    ("fails palindrome check on 'Racecar'",
     "def is_pal(s):\n    return s == s[::-1]",
     "", False, False),
    ("returns the last match index instead of first",
     "def first_pos(xs, target):\n    pos = -1\n    for i, x in enumerate(xs):\n        if x == target:\n            pos = i\n    return pos",
     "", True, False),
    ("binary search hangs on missing target",
     "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid\n        else: hi = mid\n    return -1",
     "", False, False),
    ("0.1 + 0.2 == 0.3 returns False here",
     "def matches(a, b, expected):\n    return a + b == expected",
     "", True, False),
    ("checks only the first element and returns",
     "def all_positive(xs):\n    for x in xs:\n        if x > 0: return True\n        else: return False",
     "", True, False),
    ("discount is way too huge",
     "def apply_discount(price, percent):\n    return price * (1 - percent / 10)",
     "", False, False),
    ("swap overwrites a before saving it",
     "a, b = 1, 2\na = b\nb = a",
     "", True, False),
    ("replace doesn't change the returned string",
     "def sanitize(s):\n    s.replace(' ', '_')\n    return s",
     "", False, False),
    ("dedup messes up the original order",
     "def unique_in_order(xs):\n    return list(set(xs))",
     "", True, False),
    ("finally swallows the return 1",
     "def f():\n    try:\n        return 1\n    finally:\n        return 2",
     "", True, False),
    ("defaults overwrite user overrides in merge",
     "def merge_cfg(defaults, user):\n    return {**user, **defaults}",
     "", False, False),
]

# ---------------------------------------------------------------------------
# 80 ANALYSE prompts: 24 without code (30%) + 56 with code (70%: smelly + clean)
# ---------------------------------------------------------------------------
ANALYSE_NO_CODE: List[str] = [
    "is bare except: ever okay in a cli script, or should I always flag it in review?",
    "what are the biggest red flags when reviewing async python code?",
    "why do linters warn about mutable default arguments in python functions?",
    "how can I quickly spot O(n^2) bottlenecks during a PR review?",
    "when reviewing file-handling code, what safety checks matter most?",
    "is using assert for public API input validation bad practice?",
    "should we flag `from module import *` in code reviews and why?",
    "what makes a python class overly coupled or hard to test?",
    "why do people avoid `eval()` and `pickle.loads()` on untrusted input?",
    "when is `except Exception: pass` actually harmful vs acceptable?",
    "how strict should I be about function length and nesting depth in PRs?",
    "what's wrong with using floats for currency calculations?",
    "why is shadowing built-ins like `list`, `id`, or `str` discouraged?",
    "what should I check when reviewing regexes for performance or safety?",
    "is `subprocess.run(..., shell=True)` always a security smell?",
    "when reviewing pandas code, what anti-patterns slow things down the most?",
    "should we prefer `pathlib.Path` over `os.path.join` in new modules?",
    "why does ruff warn about `zip()` without `strict=`?",
    "what's the downside of catching `Exception` and doing `raise e`?",
    "how do I tell if a helper is prematurely abstracted vs genuinely clean?",
    "why do code reviewers complain about string concatenation inside loops?",
    "what's the risk of relying on global mutable lists across functions?",
    "when is a broad `# noqa` comment worth pushing back on?",
    "what makes a docstring actually useful instead of just noise?",
]

ANALYSE_WITH_CODE_SPECS: List[Tuple[str, str, bool]] = [
    # (lead, code, fenced) — 36 fenced, 20 unfenced = 56 total (44 smelly, 12 clean)
    ("anything sketchy in this function?",
     "def add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags", True),
    ("quick code review pls",
     "def parse(s):\n    try:\n        return int(s)\n    except:\n        return 0", False),
    ("thoughts on error handling here?",
     "def load_item(d, k):\n    try:\n        return d[k]\n    except Exception:\n        pass", True),
    ("lint / style check on this",
     "import os, sys, json\ndef greet(name):\n    return f'hello {name}'", False),
    ("pr feedback on this helper",
     "def calc(x):\n    unused = x * 2\n    return x + 1", True),
    ("does this follow python best practices?",
     "def filter_names(list):\n    return [str(id) for id in list]", True),
    ("anything off with these ifs?",
     "def check(flag, val):\n    if flag == True and val == None:\n        return False\n    return True", False),
    ("how's the perf of this loop?",
     "def common(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out", True),
    ("review this string building code",
     "def join_csv(rows):\n    s = ''\n    for r in rows:\n        s = s + str(r) + ','\n    return s", True),
    ("is this nesting ok or too deep?",
     "def allow(u):\n    if u is not None:\n        if u.active:\n            if u.role == 'admin':\n                return True\n    return False", False),
    ("safety check on this reader?",
     "def read_all(p):\n    f = open(p)\n    data = f.read()\n    f.close()\n    return data", True),
    ("any smells here?",
     "GLOBAL_RES = []\ndef push(v):\n    GLOBAL_RES.append(v)", False),
    ("can this be simplified?",
     "def is_big(n):\n    if n > 10:\n        return True\n    else:\n        return False", True),
    ("subtle bug risks?",
     "def build_map(cfg={}):\n    cfg['ready'] = True\n    return cfg", True),
    ("review this comprehension",
     "nums = list([x * 2 for x in range(10)])", False),
    ("anything weird about this dict call?",
     "def make_dict(pairs):\n    return dict([(k, v) for k, v in pairs])", True),
    ("critique the type check",
     "def is_list(x):\n    return type(x) == list", False),
    ("spot any dead code or weirdness",
     "def f(a, b):\n    c = a + b\n    if c > 0:\n        return c\n    return c", True),
    ("would you flag this in a PR?",
     "from math import *\ndef area(r):\n    return pi * r * r", True),
    ("security concerns with this?",
     "def compute(expr):\n    return eval(expr)", False),
    ("review this sql helper",
     "def find_user(cur, name):\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")", True),
    ("is calling subprocess like this safe?",
     "import subprocess\ndef list_dir(path):\n    subprocess.run(f'ls {path}', shell=True)", True),
    ("thoughts on re-raising like this?",
     "def step(fn):\n    try:\n        return fn()\n    except ValueError as e:\n        raise e", False),
    ("anything risky in this class?",
     "class Store:\n    items = []\n    def add(self, x):\n        self.items.append(x)", True),
    ("spot the problem in this dict",
     "cfg = {'timeout': 5, 'retries': 3, 'timeout': 10}", False),
    ("time complexity review?",
     "def has_dup(xs):\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] == xs[j]:\n                return True\n    return False", True),
    ("audit this pickle loader",
     "import pickle\ndef load_blob(raw):\n    return pickle.loads(raw)", True),
    ("is this logging call ideal?",
     "import logging\ndef work(user):\n    logging.info('User %s logged in' % user)", False),
    ("review any() usage here",
     "def any_even(xs):\n    return any([x % 2 == 0 for x in xs])", True),
    ("is range(len(...)) fine here?",
     "def show(items):\n    for i in range(len(items)):\n        print(i, items[i])", False),
    ("looks ok or smelly?",
     "API_KEY = 'sk-live-example-12345'\ndef headers():\n    return {'Authorization': API_KEY}", True),
    ("redundant keys() check?",
     "def has(d, k):\n    return k in d.keys()", False),
    ("check lock handling",
     "def update(lock, data):\n    lock.acquire()\n    data['x'] += 1\n    lock.release()", True),
    ("opening file inside loop — bad?",
     "def save_all(path, lines):\n    for ln in lines:\n        with open(path, 'a') as f:\n            f.write(ln + '\\n')", True),
    ("style feedback on double",
     "double = lambda x: x * 2", False),
    ("check this yaml loader",
     "import yaml\ndef parse_cfg(s):\n    return yaml.load(s)", True),
    ("side effect inside list comp — ok?",
     "[print(x) for x in [1, 2, 3]]", False),
    ("thoughts on this retry loop?",
     "def retry(fn):\n    while True:\n        try:\n            return fn()\n        except Exception:\n            continue", True),
    ("review this naive fib perf",
     "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)", True),
    ("any race/security risk in mktemp?",
     "import tempfile\ndef tmp():\n    return tempfile.mktemp()", False),
    ("is this mutation surprising?",
     "def top(xs):\n    xs.pop()\n    return xs", True),
    ("thoughts on assert for balance?",
     "def withdraw(bal, amt):\n    assert amt <= bal, 'insufficient'\n    return bal - amt", False),
    ("check redundant str() inside f-string",
     "def msg(n):\n    return f'count={str(n)}'", True),
    ("review broad exception swallowing",
     "def load(fn):\n    try:\n        return fn()\n    except Exception:\n        print('error')", False),
    # 12 clean snippets so analyse handles zero-defect reviews too
    ("is anything worth changing here?",
     "def clamp(value: float, low: float, high: float) -> float:\n    if low > high:\n        raise ValueError('low must be <= high')\n    return max(low, min(high, value))", True),
    ("sanity check this helper",
     "def safe_divide(num: float, den: float, default: float = 0.0) -> float:\n    return default if den == 0 else num / den", False),
    ("any bugs or style nits?",
     "from collections import Counter\ndef word_counts(text: str) -> Counter[str]:\n    return Counter(text.lower().split())", True),
    ("quick audit of chunked",
     "def chunked(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i : i + size] for i in range(0, len(items), size)]", True),
    ("does this dataclass look good?",
     "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Point:\n    x: float\n    y: float", False),
    ("anything to tighten up?",
     "def unique_ordered(items: list) -> list:\n    return list(dict.fromkeys(items))", True),
    ("looks clean or missing something?",
     "def normalize_spaces(text: str) -> str:\n    return ' '.join(text.split())", True),
    ("review this flag parser",
     "def parse_flag(raw: str) -> bool:\n    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}", False),
    ("any concern with this majority check?",
     "def has_majority(votes: list[str], candidate: str) -> bool:\n    return bool(votes) and votes.count(candidate) > len(votes) // 2", True),
    ("check this path helper",
     "from pathlib import Path\ndef python_files(root: Path) -> list[Path]:\n    return sorted(p for p in root.rglob('*.py') if p.is_file())", True),
    ("does truncate have any edge issues?",
     "def truncate(text: str, limit: int) -> str:\n    if limit < 3:\n        raise ValueError('limit must be >= 3')\n    return text if len(text) <= limit else text[: limit - 3] + '...'", True),
    ("pr review on this validator",
     "def require_non_empty(items: list, name: str = 'items') -> list:\n    if not items:\n        raise ValueError(f'{name} must not be empty')\n    return items", True),
]


def build_train_records(seed: int = 42) -> List[dict]:
    assert len(WRITE_NO_CODE) == 40
    assert len(WRITE_WITH_CODE_SPECS) == 40
    assert len(DEBUG_NO_CODE) == 24
    assert len(DEBUG_WITH_CODE_SPECS) == 56
    assert len(ANALYSE_NO_CODE) == 24
    assert len(ANALYSE_WITH_CODE_SPECS) == 56

    rng = random.Random(seed)
    all_records: List[dict] = []
    seen = set()

    write_entries: List[PromptEntry] = [(p, False, None, None) for p in WRITE_NO_CODE]
    for lead, code, tail, fenced in WRITE_WITH_CODE_SPECS:
        write_entries.append((_fmt_code(lead, code, fenced, tail), True, fenced, None))

    debug_entries: List[PromptEntry] = [(p, False, None, False) for p in DEBUG_NO_CODE]
    for lead, code, tail, fenced, has_tb in DEBUG_WITH_CODE_SPECS:
        debug_entries.append((_fmt_code(lead, code, fenced, tail), True, fenced, has_tb))

    analyse_entries: List[PromptEntry] = [(p, False, None, None) for p in ANALYSE_NO_CODE]
    for lead, code, fenced in ANALYSE_WITH_CODE_SPECS:
        analyse_entries.append((_fmt_code(lead, code, fenced), True, fenced, None))

    for task_name, task_id, entries in (
        ("write", 0, write_entries),
        ("debug", 1, debug_entries),
        ("analyse", 2, analyse_entries),
    ):
        rng.shuffle(entries)
        for idx, (prompt, has_code, is_fenced, has_tb) in enumerate(entries):
            if FORBIDDEN_LABELS_RE.search(prompt):
                raise ValueError(f"Task-label leak in {task_name}[{idx}]: {prompt[:100]!r}")
            h = exact_hash(prompt)
            if h in seen:
                raise ValueError(f"Duplicate prompt in {task_name}[{idx}]: {prompt[:80]!r}")
            seen.add(h)
            all_records.append({
                "id": f"{task_name}_{idx:03d}",
                "task": task_name,
                "task_id": task_id,
                "split": "train",
                "has_code": has_code,
                "is_fenced": is_fenced,
                "has_traceback": has_tb,
                "status": "pending_user_review",
                "prompt": prompt,
            })

    return all_records


def summarize(records: List[dict], mbpp_n: int, overlaps: int) -> dict:
    per_task = {}
    for task in ("write", "debug", "analyse"):
        sub = [r for r in records if r["task"] == task]
        with_code = sum(1 for r in sub if r["has_code"])
        without_code = sum(1 for r in sub if not r["has_code"])
        fenced = sum(1 for r in sub if r["has_code"] and r["is_fenced"] is True)
        unfenced = sum(1 for r in sub if r["has_code"] and r["is_fenced"] is False)
        info = {
            "total": len(sub),
            "with_code": with_code,
            "without_code": without_code,
            "fenced": fenced,
            "unfenced": unfenced,
        }
        if task == "debug":
            info["with_traceback"] = sum(1 for r in sub if r["has_traceback"] is True)
            info["without_traceback"] = sum(1 for r in sub if r["has_traceback"] is False)
        per_task[task] = info
    return {
        "total_train": len(records),
        "held_out_generated": 0,
        "held_out_note": "User writes the 60 held-out prompts manually.",
        "per_task": per_task,
        "mbpp_entries_checked": mbpp_n,
        "mbpp_overlaps": overlaps,
        "status": "pending_user_review",
    }


def check_against_mbpp(records: List[dict], mbpp_index: MBPPIndex) -> List[dict]:
    overlaps = []
    for rec in records:
        hit = mbpp_index.check(rec["prompt"])
        if hit is not None:
            overlaps.append({
                "id": rec["id"],
                "task": rec["task"],
                "match_type": hit["match_type"],
                "matched_text": hit["matched_text"],
                "mbpp_task_id": hit["task_id"],
                "mbpp_config": hit["config"],
                "mbpp_split": hit["split"],
                "prompt": rec["prompt"][:200],
            })
    return overlaps


def main(cli_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/router")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-mbpp", action="store_true", help="Only for offline unit checks.")
    args = ap.parse_args(cli_args)

    records = build_train_records(seed=args.seed)

    overlaps = []
    mbpp_n = 0
    if not args.skip_mbpp:
        print("Building MBPP decontamination index (full + sanitized, all splits)...")
        mbpp = MBPPIndex.from_huggingface(ngram_size=10)
        mbpp_n = mbpp.n_entries
        overlaps = check_against_mbpp(records, mbpp)
        print(f"  Checked {len(records)} router TRAIN prompts against {mbpp_n:,} MBPP entries -> {len(overlaps)} overlap(s)")
        if overlaps:
            for o in overlaps:
                print("  OVERLAP:", json.dumps(o))
            sys.exit(1)

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remove any legacy generated held-out / 300-prompt files so only user-authored held-out is ever used.
    for stale in ("router_prompts_300.jsonl", "router_prompts_heldout_60.jsonl"):
        p = out / stale
        if p.exists():
            p.unlink()

    train_path = out / "router_prompts_train_240.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = summarize(records, mbpp_n, len(overlaps))
    (out / "router_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
