#!/usr/bin/env python3
"""
Phase 2: Generate 240 diverse, MBPP-decontaminated router TRAIN prompts (80 per task).

IMPORTANT: Does NOT generate the 60 held-out prompts — the user will write those manually.

Target mix per class (80 each = 240 total):
  - write   : 40 without code (50%) + 40 with code (50%; extend class, write tests, finish stub)
  - debug   : 24 without code (30%) + 56 with code (70%; mix of with & without tracebacks)
  - analyse : 24 without code (30%) + 56 with code (70%; mix of smelly & clean snippets)

Balance & style rules:
  - Question marks balanced at ~30-40% (24-32 of 80) in EVERY class.
  - Debug prompts describe symptoms rather than giving away root causes in the lead text.
  - Casual wording, lowercase, and a few realistic typos sprinkled across ALL three classes.
  - Mix of ``` fenced and unfenced raw Python snippets across all three classes.
  - Zero task-label leakage, zero exact duplicates, zero MBPP overlap (all splits).
  - Marked status='reviewed' (approved by user).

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
# Target: ~28/80 (35%) contain '?'
# ---------------------------------------------------------------------------
WRITE_NO_CODE: List[str] = [
    "need a quick func to group dicts by a key and keep insertion order",
    "can u build an LRU cache class in pure python with O(1) get and put?",
    "flatten arbitrarily nested lists/tuples into one flat list pls",
    "how would you merge overlapping [start, end] integer intervals?",
    "rotate an NxN matrix 90 degrees clockwise in place",
    "min-heap priority queue wrapper using heapq pls",
    "implement a Trie with insert, search, starts_with",
    "could you write somthing to invert a dict where multiple keys share a value?",
    "chunk(iterable, size) generator yielding lists",
    "ring buffer with fixed capacity that drops the oldest item when full",
    "union-find with path compression and union by rank",
    "can i get a helper for top-k most frequent items from any stream?",
    "snake_case to camelCase converter that keeps leading underscores",
    "parse key=value lines ignoring blank lines and # comments",
    "word-wrap prose to a max column width without breaking words",
    "strip ANSI color codes and collapse weird whitespace",
    "turn titles like 'Hello, World! 2026' into clean url slugs",
    "any chance you can code a balanced bracket checker for (), [], {}?",
    "run-length encode and decode for ascii text",
    "format a byte count like 15360 into '15.0 KB'",
    "mask all but the last 4 chars of an account id",
    "levenshtein edit distance between two strings",
    "safe {name} template formatter that leaves unknown keys untouched",
    "write a sliding character n-gram generator over a sentence",
    "need a weighted moving average helper for a list of floats",
    "prime factorization of a positive int as {prime: exponent}",
    "could u code leftmost binary search insert position?",
    "evaluate a Reverse Polish Notation expression list",
    "cosine similarity for two float vectors, retun 0.0 on zero vector",
    "how do i write numerically stable softmax without numpy?",
    "business days counter (Mon-Fri) between two date objects",
    "turn seconds like 3725 into '1h 2m 5s'",
    "token bucket rate limiter using time.monotonic",
    "can you make a retry decorator with exponential backoff and jitter?",
    "frozen semver dataclass (major, minor, patch) with ordering",
    "tiny pub-sub event bus: subscribe, unsubscribe, emit",
    "Kahn's topological sort, raise ValueError if there's a cycle",
    "dijkstra shortest path with heapq for non-negative weights",
    "need a deep_merge(base, override) helper for nested config dicts",
    "whats a clean way to stream sha256 checksum of a file in 64KB chunks?",
]

WRITE_WITH_CODE_SPECS: List[Tuple[str, str, str, bool]] = [
    # (lead, code, tail, fenced) — 24 fenced, 16 unfenced = 40 total
    ("extend this Counter-like class with a merge(other) method and a to_dict() helper",
     "class Tally:\n    def __init__(self):\n        self._counts = {}\n    def add(self, key, n=1):\n        self._counts[key] = self._counts.get(key, 0) + n",
     "", True),
    ("mind writing pytest unit tests covering normal and edge cases for this?",
     "def clamp(x, lo, hi):\n    if lo > hi:\n        raise ValueError('bad bounds')\n    return max(lo, min(hi, x))",
     "", True),
    ("finish the body of this stubbed helper pls",
     "def parse_duration(text: str) -> int:\n    \"\"\"Convert strings like '2h30m', '45s', '1h' into total seconds.\"\"\"\n    raise NotImplementedError",
     "", False),
    ("can u add reset() and peek() methods to this queue class?",
     "from collections import deque\nclass BoundedQueue:\n    def __init__(self, maxlen):\n        self._q = deque(maxlen=maxlen)\n    def push(self, x):\n        self._q.append(x)",
     "", True),
    ("write parameterized pytest tests for this slug funtion",
     "import re\ndef slugify(s):\n    s = re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')\n    return s",
     "", True),
    ("could you add TTL expiry support to this tiny cache?",
     "class SimpleCache:\n    def __init__(self):\n        self._store = {}\n    def set(self, k, v):\n        self._store[k] = v\n    def get(self, k, default=None):\n        return self._store.get(k, default)",
     "", False),
    ("implement to_json() and from_json() classmethod on this dataclass",
     "from dataclasses import dataclass\nfrom datetime import date\n@dataclass\nclass Note:\n    title: str\n    created: date",
     "", True),
    ("can you write unit tests with tmp_path for this config loader?",
     "import json\nfrom pathlib import Path\ndef load_cfg(path: Path) -> dict:\n    if not path.exists():\n        return {}\n    return json.loads(path.read_text(encoding='utf-8'))",
     "", True),
    ("convert this list-returning func into a lazy generator",
     "def read_nonempty(lines):\n    out = []\n    for ln in lines:\n        s = ln.strip()\n        if s and not s.startswith('#'):\n            out.append(s)\n    return out",
     "", False),
    ("add __repr__, __eq__, and scalar division to this vector",
     "class Vec2:\n    def __init__(self, x, y):\n        self.x, self.y = x, y\n    def __add__(self, o):\n        return Vec2(self.x + o.x, self.y + o.y)",
     "", True),
    ("can u fill in the missing find_all method below?",
     "class TagIndex:\n    def __init__(self):\n        self.by_tag = {}\n    def add(self, item_id, tags):\n        for t in tags:\n            self.by_tag.setdefault(t, set()).add(item_id)\n    def find_all(self, tags):\n        # return items matching every tag\n        ...",
     "", False),
    ("add input validation and clear ValueError messages to this helper",
     "def split_bill(total, people, tip_pct=0.0):\n    return round(total * (1 + tip_pct / 100) / people, 2)",
     "", True),
    ("write tests covering ties, empty input, and single item for this",
     "def top_n(pairs, n):\n    return sorted(pairs, key=lambda p: (-p[1], p[0]))[:n]",
     "", True),
    ("how would you subclass this base parser for semicolon-delimited rows?",
     "class LineParser:\n    sep = ','\n    def parse(self, line):\n        return [p.strip() for p in line.split(self.sep)]",
     "", False),
    ("add async context manager methods (__aenter__/__aexit__) here",
     "class FakeConn:\n    def __init__(self, name):\n        self.name = name\n        self.open = False",
     "", True),
    ("could u wrap this with a decorator that logs elapsed ms?",
     "def compute_primes(limit):\n    return [n for n in range(2, limit) if all(n % d for d in range(2, int(n**0.5)+1))]",
     "", False),
    ("add undo() support to this text buffer",
     "class TextBuf:\n    def __init__(self):\n        self.text = ''\n    def append(self, s):\n        self.text += s",
     "", True),
    ("write unittest.TestCase tests for this date helper",
     "from datetime import date\ndef is_leap(year: int) -> bool:\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
     "", True),
    ("can u implement __iter__ so i can loop over nodes in level order?",
     "class Node:\n    def __init__(self, val, left=None, right=None):\n        self.val, self.left, self.right = val, left, right",
     "", False),
    ("add a CLI argparse wrapper around this with --input and --top",
     "from collections import Counter\ndef word_freq(text, top=10):\n    return Counter(text.lower().split()).most_common(top)",
     "", True),
    ("extend this dict-like wrapper with pop() and setdefault()",
     "class CaseInsensitiveDict:\n    def __init__(self):\n        self._d = {}\n    def __setitem__(self, k, v):\n        self._d[k.lower()] = v\n    def __getitem__(self, k):\n        return self._d[k.lower()]",
     "", True),
    ("finish this binary tree height func recursively and iteratively",
     "def tree_height(root):\n    # return 0 for None, 1 for leaf\n    pass",
     "", False),
    ("could you add type annotations and a short docstring here?",
     "def windowed(seq, k):\n    for i in range(len(seq) - k + 1):\n        yield tuple(seq[i:i+k])",
     "", True),
    ("write a companion decode() for this encoder pls",
     "def encode_pairs(d):\n    return '&'.join(f'{k}={v}' for k, v in sorted(d.items()))",
     "", False),
    ("add a dry_run=False flag that returns planned renames instead of applying them",
     "from pathlib import Path\ndef lower_ext(folder):\n    for p in Path(folder).iterdir():\n        if p.is_file():\n            p.rename(p.with_suffix(p.suffix.lower()))",
     "", True),
    ("can you write tests using monkeypatch for this env reader?",
     "import os\ndef get_timeout(default=30):\n    raw = os.environ.get('APP_TIMEOUT')\n    return int(raw) if raw else default",
     "", True),
    ("implement __len__ and __contains__ for this span class",
     "class Span:\n    def __init__(self, start, end):\n        self.start, self.end = start, end",
     "", False),
    ("turn this snippet into a reusable function taking input_path and out_path",
     "rows = []\nwith open('in.csv') as f:\n    for line in f:\n        rows.append(line.strip().split(','))\nprint(len(rows))",
     "", True),
    ("can u add max_retries with backoff to this fetch stub?",
     "def fetch_item(client, item_id):\n    return client.get(item_id)",
     "", False),
    ("write edge-case tests for this interval merger",
     "def merge_two(a, b):\n    if a[1] < b[0] or b[1] < a[0]:\n        return [a, b]\n    return [(min(a[0], b[0]), max(a[1], b[1]))]",
     "", True),
    ("extend this logger helper so it also writes JSON lines to a file",
     "class EventLog:\n    def __init__(self):\n        self.events = []\n    def log(self, kind, payload):\n        self.events.append({'kind': kind, 'payload': payload})",
     "", True),
    ("could you make a thread-safe wrapper around this counter?",
     "class Hits:\n    def __init__(self):\n        self.n = 0\n    def inc(self):\n        self.n += 1",
     "", False),
    ("add batching support (size kwarg) to this callback runner",
     "def run_all(items, fn):\n    return [fn(x) for x in items]",
     "", True),
    ("can u write round-trip tests for these two helpers?",
     "def to_hex(bs):\n    return bs.hex()\ndef from_hex(s):\n    return bytes.fromhex(s)",
     "", False),
    ("add a filter_by(pred) method returning a new Table instance",
     "class Table:\n    def __init__(self, rows):\n        self.rows = list(rows)\n    def select(self, cols):\n        return Table([{c: r[c] for c in cols} for r in self.rows])",
     "", True),
    ("could u implement __enter__/__exit__ to restore the old attr on exit?",
     "class TempFlag:\n    def __init__(self, obj, attr, val):\n        self.obj, self.attr, self.val = obj, attr, val",
     "", True),
    ("finish this csv validator so it returns a list of (row_idx, reason) errors",
     "def validate_rows(rows, required_cols):\n    # check missing keys and blank values\n    ...",
     "", False),
    ("add caching to speed this recursive helper up pls",
     "def ways(n):\n    if n <= 1:\n        return 1\n    return ways(n - 1) + ways(n - 2)",
     "", False),
    ("write tests checking invalid json, empty input, and nested dicts",
     "import json\ndef read_key(raw, key, default=None):\n    data = json.loads(raw)\n    return data.get(key, default)",
     "", True),
    ("how would u add pagination (page, page_size) returning items and total_pages?",
     "class Catalog:\n    def __init__(self, items):\n        self.items = list(items)",
     "", False),
]

# ---------------------------------------------------------------------------
# 80 DEBUG prompts: 24 without code (30%) + 56 with code (70%: 34 with TB, 22 no TB)
# - Leads describe symptoms ONLY (no giving away the root cause).
# - Target: ~28/80 (35%) contain '?'
# ---------------------------------------------------------------------------
DEBUG_NO_CODE: List[str] = [
    "my flask endpoint keeps returning 500 whenever i post json",
    "running python pkg/main.py fails immediately before executing my code, why?",
    "pytest just hangs forever right after i updated one of my tests",
    "script runs fine on linux but crashes on windows when reading my notes file",
    "my fastapi route logs a warning and returns null instead of the payload",
    "imports suddenly stopped working after splitting code into two files, any idea why?",
    "my api crashes whenever i try to send a response containing a timestamp",
    "after upgrading pandas yesterday my dataframe merge script stopped working",
    "pip says installed ok but python still acts like the package isnt there?",
    "my argparse cli exits with an error whenever i pass -5 as an input value",
    "printing my dataclass instance blows up once i link two objects together",
    "my sqlite script fails intermittently when two workers run at the same time",
    "my subprocess call freezes and never comes back on big outputs, help?",
    "unittest discovery prints 'Ran 0 tests' even though all my test files are there",
    "cant delete a temp file right after creating it on windows, keeps failing",
    "my multiprocessing script crashes right on startup on windows",
    "csv output on windows has an extra empty line between every single row",
    "piping my cli output into head dumps an ugly error at the end",
    "billing report prints 0.19999999999999998 instead of 0.2, whats going on?",
    "cron job says file missing even tho the exact same command works in terminal",
    "my torch training step crashes on the first forward pass on colab",
    "fresh venv cant fetch any https url, fails on every request",
    "second loop over my variable silently produces nothing?",
    "requests.get keeps timing out inside docker but works fine on my laptop",
]

DEBUG_WITH_CODE_SPECS: List[Tuple[str, str, str, bool, bool]] = [
    # (symptom_lead, code, traceback_tail, fenced, has_traceback) — 34 with TB, 22 without TB
    # 34 WITH traceback
    ("keeps blowing up on this call, help?",
     "def add_tax(price, rate=0.1):\n    return price + rate * price\nprint(add_tax('100'))",
     "TypeError: can't multiply sequence by non-int of type 'float'", True, True),
    ("print(len(items)) fails right here, why?",
     "items = [3, 1, 2]\nitems = items.sort()\nprint(len(items))",
     "TypeError: object of type 'NoneType' has no len()", False, True),
    ("crashes when building the greeting string",
     "def greet(name, age):\n    return 'Hi ' + name + ', age ' + age\nprint(greet('Asha', 21))",
     "TypeError: can only concatenate str (not \"int\") to str", True, True),
    ("this crashes right on the last line",
     "data = ['a', 'b', 'c', 'd']\nmid = len(data) / 2\nprint(data[:mid])",
     "TypeError: slice indices must be integers or None or have an __index__ method", True, True),
    ("wont even create this variable",
     "unique = {[1, 2], [3, 4]}",
     "TypeError: unhashable type: 'list'", False, True),
    ("sorting records blew up on me",
     "records = [{'n': 2}, {'n': '3'}]\nrecords.sort(key=lambda r: r['n'])",
     "TypeError: '<' not supported between instances of 'str' and 'int'", True, True),
    ("my word counter dies right away",
     "counts = {}\nfor word in ['a', 'b', 'a']:\n    counts[word] += 1",
     "KeyError: 'a'", False, True),
    ("get_port blows up on empty input, any fix?",
     "def get_port(cfg):\n    return cfg['server']['port']\nprint(get_port({}))",
     "KeyError: 'server'", True, True),
    ("this snippet crashes on line 2",
     "tags = {'python', 'ml'}\ntags.remove('web')",
     "KeyError: 'web'", True, True),
    ("this print line keeps failing",
     "'{name} scored {pts}'.format(name='Kiran')",
     "KeyError: 'pts'", False, True),
    ("loop crashes at the end",
     "arr = [10, 20, 30]\nfor i in range(len(arr) + 1):\n    print(arr[i])",
     "IndexError: list index out of range", True, True),
    ("pairwise diff crashes when i run it, why?",
     "def diffs(xs):\n    return [xs[i + 1] - xs[i] for i in range(len(xs))]\nprint(diffs([1, 4, 9]))",
     "IndexError: list index out of range", False, True),
    ("second line crashes every time",
     "stack = []\ntop = stack.pop()",
     "IndexError: pop from empty list", True, True),
    ("getting a crash on this one-liner",
     "a, b = [1, 2, 3]",
     "ValueError: too many values to unpack (expected 2)", False, True),
    ("converting raw strings blows up mid-list",
     "raw = ['1', '2', 'N/A', '4']\nnums = [int(x) for x in raw]",
     "ValueError: invalid literal for int() with base 10: 'N/A'", True, True),
    ("json.loads refuses to read this string",
     "import json\nprint(json.loads(\"{'a': 1}\"))",
     "json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes", True, True),
    ("date parsing fails on this input",
     "from datetime import datetime\ndt = datetime.strptime('2026/27/12', '%Y-%m-%d')",
     "ValueError: time data '2026/27/12' does not match format '%Y-%m-%d'", True, True),
    ("mean() crashes on my test case",
     "def mean(xs):\n    return sum(xs) / len(xs)\nprint(mean([]))",
     "ZeroDivisionError: division by zero", False, True),
    ("minmax crashes for [5, 5, 5]?",
     "def minmax(xs):\n    lo, hi = min(xs), max(xs)\n    return [(x - lo) / (hi - lo) for x in xs]\nprint(minmax([5, 5, 5]))",
     "ZeroDivisionError: division by zero", True, True),
    ("bucket(42, 0) blew up in prod",
     "def bucket(h, n):\n    return h % n\nprint(bucket(42, 0))",
     "ZeroDivisionError: integer division or modulo by zero", True, True),
    ("clean() throws right after starting, why?",
     "def clean(text):\n    return text.strip().lowr()\nprint(clean(' Hi '))",
     "AttributeError: 'str' object has no attribute 'lowr'", False, True),
    ("cant get pt updated, line 2 fails",
     "pt = (1, 2)\npt.append(3)",
     "AttributeError: 'tuple' object has no attribute 'append'", True, True),
    ("this loop fails before printing anything",
     "pairs = [('a', 1), ('b', 2)]\nfor k, v in pairs.items():\n    print(k, v)",
     "AttributeError: 'list' object has no attribute 'items'", True, True),
    ("my regex script dies on 'abc'",
     "import re\nm = re.search(r'\\d+', 'abc')\nprint(m.group(0))",
     "AttributeError: 'NoneType' object has no attribute 'group'", False, True),
    ("total_price crashes every time i call it",
     "def total_price(prices):\n    total = 0\n    for p in prices:\n        totl += p\n    return total\nprint(total_price([1, 2]))",
     "NameError: name 'totl' is not defined", True, True),
    ("inc() fails immediately when run",
     "count = 0\ndef inc():\n    count += 1\ninc()",
     "UnboundLocalError: cannot access local variable 'count' where it is not associated with a value", True, True),
    ("check(-1) crashes instead of returning, why?",
     "def check(x):\n    if x > 0:\n        result = 'pos'\n    return result\nprint(check(-1))",
     "UnboundLocalError: cannot access local variable 'result'", False, True),
    ("python refuses to run this snippet",
     "def is_even(n)\n    return n % 2 == 0",
     "SyntaxError: expected ':'", True, True),
    ("this file fails before executing line 1",
     "if x = 5:\n    print('five')",
     "SyntaxError: invalid syntax. Maybe you meant '==' or ':=' instead of '='?", False, True),
    ("python rejects this func before running it",
     "def hi():\nprint('hello')",
     "IndentationError: expected an indented block after function definition on line 1", True, True),
    ("this print line wont run at all",
     "print(sum([1, 2, 3]",
     "SyntaxError: '(' was never closed", False, True),
    ("fact(5) crashes instead of returning 120, help?",
     "def fact(n):\n    return n * fact(n - 1)\nprint(fact(5))",
     "RecursionError: maximum recursion depth exceeded", True, True),
    ("cleaning zero values crashes halfway through",
     "d = {'a': 0, 'b': 1, 'c': 0}\nfor k, v in d.items():\n    if v == 0:\n        del d[k]",
     "RuntimeError: dictionary changed size during iteration", True, True),
    ("removing evens from this set blows up",
     "s = {1, 2, 3}\nfor x in s:\n    if x % 2 == 0:\n        s.remove(x)",
     "RuntimeError: Set changed size during iteration", False, True),
    # 22 WITHOUT traceback (symptoms only — silent/logic bugs)
    ("expected a sorted list back but got None?",
     "def sort_copy(xs):\n    return xs.sort()",
     "", True, False),
    ("returns 0 whenever all inputs are negative",
     "def find_max(nums):\n    best = 0\n    for n in nums:\n        if n > best:\n            best = n\n    return best",
     "", False, False),
    ("some even numbers are still left in nums after this loop, why?",
     "nums = [2, 4, 6, 7, 8]\nfor n in nums:\n    if n % 2 == 0:\n        nums.remove(n)",
     "", True, False),
    ("setting grid[0][0] = 1 changed the whole first column!",
     "grid = [[0] * 3] * 3\ngrid[0][0] = 1",
     "", True, False),
    ("expected [0, 1, 2] but this prints [2, 2, 2]?",
     "fns = [lambda: i for i in range(3)]\nprint([f() for f in fns])",
     "", False, False),
    ("output keeps getting longer on every separate call",
     "def collect(x, bucket=[]):\n    bucket.append(x)\n    return bucket",
     "", True, False),
    ("sum_range(5) returns 10 instead of 15, pls help",
     "def sum_range(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total",
     "", False, False),
    ("sorted(vals) puts '10' ahead of '2'?",
     "vals = ['10', '2', '30', '4']\nprint(sorted(vals))",
     "", True, False),
    ("avg(4, 6) returns 7.0 instead of 5.0",
     "def avg(a, b):\n    return a + b / 2",
     "", False, False),
    ("always returns truthy even when i pass 'no'?",
     "def is_yes(ans):\n    return ans == 'yes' or 'y'",
     "", True, False),
    ("script hangs forever when n is 5",
     "def count_down(n):\n    while n != 0:\n        print(n)\n        n -= 2",
     "", True, False),
    ("is_pal('Racecar') returns False",
     "def is_pal(s):\n    return s == s[::-1]",
     "", False, False),
    ("gives 4 instead of 1 for [5, 2, 3, 2, 2] target 2?",
     "def first_pos(xs, target):\n    pos = -1\n    for i, x in enumerate(xs):\n        if x == target:\n            pos = i\n    return pos",
     "", True, False),
    ("hangs forever whenever target isnt in arr",
     "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid\n        else: hi = mid\n    return -1",
     "", False, False),
    ("matches(0.1, 0.2, 0.3) prints False?",
     "def matches(a, b, expected):\n    return a + b == expected",
     "", True, False),
    ("all_positive([1, -2, 3]) returns True?!",
     "def all_positive(xs):\n    for x in xs:\n        if x > 0: return True\n        else: return False",
     "", True, False),
    ("apply_discount(100, 10) gives 0 instead of 90",
     "def apply_discount(price, percent):\n    return price * (1 - percent / 10)",
     "", False, False),
    ("after these lines both a and b end up as 2",
     "a, b = 1, 2\na = b\nb = a",
     "", True, False),
    ("spaces arent getting replaced in the returned text",
     "def sanitize(s):\n    s.replace(' ', '_')\n    return s",
     "", False, False),
    ("result order changes randomly between runs",
     "def unique_in_order(xs):\n    return list(set(xs))",
     "", True, False),
    ("f() prints 2 instead of 1, why?",
     "def f():\n    try:\n        return 1\n    finally:\n        return 2",
     "", True, False),
    ("user settings arent taking effect over defaults here",
     "def merge_cfg(defaults, user):\n    return {**user, **defaults}",
     "", False, False),
]

# ---------------------------------------------------------------------------
# 80 ANALYSE prompts: 24 without code (30%) + 56 with code (70%: 44 smelly + 12 clean)
# Target: ~28/80 (35%) contain '?'
# ---------------------------------------------------------------------------
ANALYSE_NO_CODE: List[str] = [
    "is bare except: ever okay in a cli script, or always flag it in review?",
    "what are the biggest red flags when reviewing async python code?",
    "explain why linters warn about mutable default args in python",
    "how can i quickly spot O(n^2) bottlenecks during a PR review?",
    "list the safety checks that matter most when reviewing file-handling code",
    "is using assert for public api input validation bad practice?",
    "tell me why reviewers push back on `from module import *`",
    "describe signs that a python class is overly coupled or hard to test",
    "why do people avoid eval() and pickle.loads() on untrusted input?",
    "compare when `except Exception: pass` is harmful vs acceptable",
    "how strict should i be about function length and nesting depth in PRs?",
    "summarize whats risky about using floats for currency calculations",
    "explain why shadowing built-ins like list, id, or str is discouraged",
    "what should i check when reviewing regexes for performace or safety?",
    "is subprocess.run(..., shell=True) always a security smell?",
    "outline the pandas anti-patterns that slow data pipelines down most",
    "should we prefer pathlib.Path over os.path.join in new modules?",
    "why does ruff warn about zip() without strict=?",
    "explain the downside of catching Exception and doing `raise e`",
    "how do i tell if a helper is prematurely abstracted vs genuinely clean?",
    "note why code reviewers complain about string concat inside loops",
    "describe the risks of relying on global mutable lists across functions",
    "when is a broad # noqa comment worth pushing back on?",
    "give me a short checklist for what makes a docstring actually useful",
]

ANALYSE_WITH_CODE_SPECS: List[Tuple[str, str, bool]] = [
    # (lead, code, fenced) — 35 fenced, 21 unfenced = 56 total (44 smelly, 12 clean)
    ("anything sketchy in this function?",
     "def add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags", True),
    ("quick code review pls",
     "def parse(s):\n    try:\n        return int(s)\n    except:\n        return 0", False),
    ("critique the error handling here",
     "def load_item(d, k):\n    try:\n        return d[k]\n    except Exception:\n        pass", True),
    ("lint and style check on this pls",
     "import os, sys, json\ndef greet(name):\n    return f'hello {name}'", False),
    ("pr feedback on this helper",
     "def calc(x):\n    unused = x * 2\n    return x + 1", True),
    ("does this follow python best practices?",
     "def filter_names(list):\n    return [str(id) for id in list]", True),
    ("point out anything off with these ifs",
     "def check(flag, val):\n    if flag == True and val == None:\n        return False\n    return True", False),
    ("evaluate the perf of this loop",
     "def common(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out", True),
    ("review this string building code",
     "def join_csv(rows):\n    s = ''\n    for r in rows:\n        s = s + str(r) + ','\n    return s", True),
    ("is this nesting ok or too deep?",
     "def allow(u):\n    if u is not None:\n        if u.active:\n            if u.role == 'admin':\n                return True\n    return False", False),
    ("do a quick safety check on this reader",
     "def read_all(p):\n    f = open(p)\n    data = f.read()\n    f.close()\n    return data", True),
    ("list any smells you see here",
     "GLOBAL_RES = []\ndef push(v):\n    GLOBAL_RES.append(v)", False),
    ("can this be simplified?",
     "def is_big(n):\n    if n > 10:\n        return True\n    else:\n        return False", True),
    ("flag any subtle bug risks below",
     "def build_map(cfg={}):\n    cfg['ready'] = True\n    return cfg", True),
    ("review this comprehension for readability",
     "nums = list([x * 2 for x in range(10)])", False),
    ("anything weird about this dict call?",
     "def make_dict(pairs):\n    return dict([(k, v) for k, v in pairs])", True),
    ("critique the type check",
     "def is_list(x):\n    return type(x) == list", False),
    ("spot any dead code or weirdness",
     "def f(a, b):\n    c = a + b\n    if c > 0:\n        return c\n    return c", True),
    ("would you flag this in a PR?",
     "from math import *\ndef area(r):\n    return pi * r * r", True),
    ("check for security concerns here",
     "def compute(expr):\n    return eval(expr)", False),
    ("review this sql helper for risks",
     "def find_user(cur, name):\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")", True),
    ("is calling subprocess like this safe?",
     "import subprocess\ndef list_dir(path):\n    subprocess.run(f'ls {path}', shell=True)", True),
    ("give feedback on re-raising like this",
     "def step(fn):\n    try:\n        return fn()\n    except ValueError as e:\n        raise e", False),
    ("inspect this class for hidden risks",
     "class Store:\n    items = []\n    def add(self, x):\n        self.items.append(x)", True),
    ("spot the problem in this dict literal",
     "cfg = {'timeout': 5, 'retries': 3, 'timeout': 10}", False),
    ("review the time complexity here",
     "def has_dup(xs):\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] == xs[j]:\n                return True\n    return False", True),
    ("audit this pickle loader",
     "import pickle\ndef load_blob(raw):\n    return pickle.loads(raw)", True),
    ("is this logging call ideal?",
     "import logging\ndef work(user):\n    logging.info('User %s logged in' % user)", False),
    ("review any() usage here",
     "def any_even(xs):\n    return any([x % 2 == 0 for x in xs])", True),
    ("comment on range(len(...)) here",
     "def show(items):\n    for i in range(len(items)):\n        print(i, items[i])", False),
    ("looks ok or smelly?",
     "API_KEY = 'sk-live-example-12345'\ndef headers():\n    return {'Authorization': API_KEY}", True),
    ("flag redundant dict calls if any",
     "def has(d, k):\n    return k in d.keys()", False),
    ("check lock handling pls",
     "def update(lock, data):\n    lock.acquire()\n    data['x'] += 1\n    lock.release()", True),
    ("opening file inside loop — bad idea?",
     "def save_all(path, lines):\n    for ln in lines:\n        with open(path, 'a') as f:\n            f.write(ln + '\\n')", True),
    ("style feedback on double",
     "double = lambda x: x * 2", False),
    ("check this yaml loader for safety",
     "import yaml\ndef parse_cfg(s):\n    return yaml.load(s)", True),
    ("critique side effect inside list comp",
     "[print(x) for x in [1, 2, 3]]", False),
    ("thoughts on this retry loop?",
     "def retry(fn):\n    while True:\n        try:\n            return fn()\n        except Exception:\n            continue", True),
    ("review this naive fib perf",
     "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)", True),
    ("note any race or security risk in mktemp",
     "import tempfile\ndef tmp():\n    return tempfile.mktemp()", False),
    ("check if mutating input here is surprising",
     "def top(xs):\n    xs.pop()\n    return xs", True),
    ("review assert used for balance check",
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
    ("check if anything can be tightened up",
     "def unique_ordered(items: list) -> list:\n    return list(dict.fromkeys(items))", True),
    ("tell me if this looks clean or misses edge cases",
     "def normalize_spaces(text: str) -> str:\n    return ' '.join(text.split())", True),
    ("review this flag parser",
     "def parse_flag(raw: str) -> bool:\n    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}", False),
    ("any concern with this majority check?",
     "def has_majority(votes: list[str], candidate: str) -> bool:\n    return bool(votes) and votes.count(candidate) > len(votes) // 2", True),
    ("check this path helper",
     "from pathlib import Path\ndef python_files(root: Path) -> list[Path]:\n    return sorted(p for p in root.rglob('*.py') if p.is_file())", True),
    ("review truncate for maintainabilty and edge issues",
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
                "has_question_mark": "?" in prompt,
                "status": "reviewed",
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
        qmarks = sum(1 for r in sub if "?" in r["prompt"])
        info = {
            "total": len(sub),
            "with_code": with_code,
            "without_code": without_code,
            "fenced": fenced,
            "unfenced": unfenced,
            "with_question_mark": qmarks,
            "question_mark_pct": round(100.0 * qmarks / max(len(sub), 1), 1),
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
        "status": "reviewed",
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
