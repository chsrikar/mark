#!/usr/bin/env python3
"""
Phase 2: Generate 300 diverse, MBPP-decontaminated router prompts for user review.

Counts:
  - 100 write prompts   (task = 0)
  - 100 debug prompts   (task = 1; includes 35 WITHOUT tracebacks)
  - 100 analyse prompts (task = 2; includes clean & smelly snippets)
  - Split: 240 train (80/task) + 60 held-out (20/task)

All prompts are checked for:
  - Zero task-label leakage in prompt text
  - Zero exact duplicates
  - Zero overlap with MBPP (all splits of 'full' and 'sanitized')
  - Marked status='pending_user_review' for manual inspection before Phase 3/7.

Outputs go to `data/router/` (gitignored).
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Dict, List, Tuple

from prepare_corpus import MBPPIndex, exact_hash

FORBIDDEN_LABELS_RE = re.compile(
    r"(?:\[(?:write|debug|analyse|analyze)\]|###\s*task\b|\btask\s*:\s*(?:write|debug|analyse|analyze)\b|\bexpert\s+[012]\b)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 100 diverse WRITE prompts (no repetitive single prefix, natural phrasing)
# ---------------------------------------------------------------------------
WRITE_PROMPTS: List[str] = [
    # Data structures & collections (1-15)
    "Write a function that groups a list of dicts by a given key and preserves insertion order.",
    "Implement an LRU cache class supporting get and put in O(1) time without using functools.",
    "Create a Python function to flatten arbitrarily nested lists and tuples into a single list.",
    "Need a helper that merges overlapping [start, end] integer intervals sorted by start.",
    "Code a function that rotates a square 2D matrix 90 degrees clockwise in place.",
    "Give me a clean implementation of a min-heap backed priority queue using heapq.",
    "Build a Trie class with insert, search, and starts_with methods for lowercase strings.",
    "How do I invert a dictionary where multiple keys can share the same value (values become lists)?",
    "Implement a chunk(iterable, size) generator that yields fixed-size lists.",
    "Write a function that computes the symmetric difference of two sorted lists in linear time.",
    "Create a ring buffer class with fixed capacity that overwrites the oldest item when full.",
    "Need a helper to transpose a ragged 2D list by padding shorter rows with None.",
    "Implement a function that splits a list into n roughly equal contiguous partitions.",
    "Write a disjoint-set (union-find) structure with path compression and union by rank.",
    "Code a function that returns the top-k most frequent items from a stream of hashable values.",
    # Strings & parsing (16-30)
    "Write a function that converts snake_case identifiers into camelCase while keeping leading underscores.",
    "Implement a parser for simple key=value lines that ignores comments starting with # and blank lines.",
    "Create a helper that wraps prose text to a maximum column width without breaking words.",
    "Need a function to normalize whitespace and strip ANSI terminal color codes from a string.",
    "Code a slugifier that turns titles like 'Hello, World! 2026' into URL-safe lowercase slugs.",
    "Write a function that checks whether brackets (), [], and {} are properly balanced in an expression.",
    "Implement run-length encoding and decoding for ASCII strings.",
    "Give me a helper that extracts all unique email addresses from a block of text using regex.",
    "Create a function that formats a byte count (like 15360) into human-readable KB/MB/GB text.",
    "Need code that masks all but the last 4 characters of an account string with asterisks.",
    "Write a function that computes the Levenshtein edit distance between two strings.",
    "Implement a safe template formatter that substitutes {name} placeholders and leaves unknown keys intact.",
    "How can I detect whether two words are anagrams ignoring spaces, case, and punctuation?",
    "Code a function that parses HTTP-style 'Name: Value' header lines into a lowercase-keyed dict.",
    "Write a generator yielding sliding character n-grams from an input sentence.",
    # Math, stats & numbers (31-45)
    "Implement a function that calculates the median and interquartile range of a list of floats.",
    "Write a helper to compute a weighted moving average over a sequence of numeric readings.",
    "Create a Python function returning the prime factorization of a positive integer as a dict.",
    "Need a function that converts a positive integer into Roman numerals.",
    "Code a binary search function that returns the leftmost index where a target can be inserted.",
    "Write a function that evaluates a mathematical expression in Reverse Polish Notation.",
    "Implement a cosine similarity helper for two equal-length numeric vectors, handling zero vectors.",
    "Give me a function that approximates the square root of a non-negative float using Newton's method.",
    "Build a helper that computes compound interest year by year and returns a schedule of tuples.",
    "Create a function that rounds floats to the nearest multiple of a given step size (e.g. 0.05).",
    "Need a function to check if a float series is strictly increasing, non-decreasing, or neither.",
    "Write a function computing the greatest common divisor across a non-empty list of integers.",
    "Implement softmax numerically stably for a list of logits without numpy.",
    "Code a histogram bucketizer that counts values falling into equal-width bins between min and max.",
    "Write a helper returning all Fibonacci numbers up to a given inclusive limit using a generator.",
    # Files, CSV, JSON & config (46-60)
    "Write a function that reads a UTF-8 CSV file into a list of dicts with stripped header names.",
    "Implement a deep_merge(base, override) helper for nested configuration dictionaries.",
    "Create a function that writes JSON atomically via a temporary file and os.replace.",
    "Need a script function that walks a directory tree and groups files by lowercase extension.",
    "Code a helper that tails the last n lines of a large text file without loading it all into memory.",
    "Write a function that converts a flat dot-notation dict like {'a.b': 1} into nested dicts.",
    "Implement a helper that safely flattens nested dicts into dot-notation keys.",
    "Give me a function that compares two text files line by line and returns a unified diff string.",
    "Create a function to read JSONL records from disk while skipping blank lines and reporting line numbers of errors.",
    "Need a Python helper that computes the SHA-256 checksum of a file in 64 KB chunks.",
    "Write a function that loads .env style key=value files into a dict without mutating os.environ.",
    "Implement a function that finds duplicate files inside a folder by size first and hash second.",
    "Code a helper that ensures a directory exists and rotates old log files beyond a max count.",
    "Write a function that serializes dataclasses with datetime fields into JSON strings.",
    "Create a helper that parses simple INI sections into nested Python dictionaries.",
    # Dates, times & scheduling (61-70)
    "Write a function that counts business days (Mon-Fri) between two datetime.date objects.",
    "Implement a helper that parses ISO-8601 timestamps and normalizes them to UTC.",
    "Create a function returning a human-friendly relative time like '3 hours ago' or 'in 2 days'.",
    "Need a function that splits a start/end datetime range into daily UTC date intervals.",
    "Code a duration formatter that turns seconds (e.g. 3725) into '1h 2m 5s'.",
    "Write a function that finds the next occurrence of a given weekday after a date.",
    "Implement a simple rate limiter class using a token bucket algorithm and time.monotonic.",
    "Give me a helper to detect whether two time intervals overlap when endpoints touch.",
    "Create a function that rounds a timestamp down to the nearest 15-minute boundary.",
    "Need a Python helper that schedules daily tasks and returns remaining seconds until the next run.",
    # OOP, decorators, typing & functional (71-85)
    "Write a retry decorator with exponential backoff, jitter, and configurable exception types.",
    "Implement a context manager that measures elapsed wall time and stores it on an attribute.",
    "Create a frozen dataclass representing a semantic version (major, minor, patch) with ordering.",
    "Need a decorator that logs function name, call duration, and exception type when a call fails.",
    "Code a simple publish-subscribe event bus class supporting subscribe, unsubscribe, and emit.",
    "Write a memoize decorator with a configurable max cache size that accepts keyword arguments.",
    "Implement a Pipeline class that chains single-argument callables and applies them in sequence.",
    "Give me a lightweight state machine class with explicit allowed (state, event) -> next_state rules.",
    "Create a validator mixin or function that checks dict fields against a declarative type schema.",
    "Need a context manager that temporarily sets an attribute on an object and restores it on exit.",
    "Write a class representing a 2D vector supporting addition, subtraction, scaling, dot product, and norm.",
    "Implement a generator helper that batches an iterator and yields progress counts alongside each batch.",
    "Code a function that safely invokes a callback with only the kwargs listed in its signature.",
    "Write a tiny CLI progress bar formatter returning a fixed-width ASCII bar string for a percentage.",
    "Create an enum-based HTTP status classifier returning whether a code is info, success, redirect, or error.",
    # Algorithms, graphs & testing helpers (86-100)
    "Implement topological sort using Kahn's algorithm and raise ValueError on cycles.",
    "Write BFS shortest-path search on an unweighted adjacency-list graph.",
    "Create Dijkstra's shortest-path function using heapq for non-negative edge weights.",
    "Need a function that finds all connected components in an undirected graph.",
    "Code a knapsack solver (0/1) returning both the maximum value and selected item indices.",
    "Write a backtracking function generating all valid combinations summing to a target.",
    "Implement longest increasing subsequence length in O(n log n) time using bisect.",
    "Give me a function that checks if a directed graph contains any cycle using DFS colors.",
    "Create a helper that computes all subsets (power set) of a list without itertools.",
    "Need a function that solves a 2D grid maze with BFS and returns the path coordinates.",
    "Write a deterministic weighted random sampler function using cumulative weights and bisect.",
    "Implement a helper that generates random test fixtures matching a list of column specs.",
    "Code a function that compares two nested dicts/lists and reports every path where values differ.",
    "Write a tiny dependency resolver ordering tasks based on 'requires' lists.",
    "Create a helper that validates a Sudoku 9x9 board for row, column, and 3x3 box uniqueness.",
]

# ---------------------------------------------------------------------------
# 100 diverse DEBUG prompts: 65 WITH traceback + 35 WITHOUT traceback
# ---------------------------------------------------------------------------
DEBUG_WITH_TB: List[str] = [
    # TypeError (1-8)
    "Fix this code:\n```python\ndef add_tax(price, rate=0.1):\n    return price + rate * price\nprint(add_tax('100'))\n```\nTraceback (most recent call last):\n  File \"bill.py\", line 4, in <module>\n    print(add_tax('100'))\n  File \"bill.py\", line 2, in add_tax\n    return price + rate * price\nTypeError: can't multiply sequence by non-int of type 'float'",
    "My script crashes here:\n```python\nitems = [3, 1, 2]\nitems = items.sort()\nprint(len(items))\n```\nTypeError: object of type 'NoneType' has no len()",
    "Why am I getting this error when formatting the greeting?\n```python\ndef greet(name, age):\n    return 'Hi ' + name + ', age ' + age\nprint(greet('Asha', 21))\n```\nTypeError: can only concatenate str (not \"int\") to str",
    "Repair this snippet:\n```python\ndef scale(vals, factor):\n    return [v * factor for v in vals]\nprint(scale(5, 2))\n```\nTypeError: 'int' object is not iterable",
    "This fails on call:\n```python\ndef power(base, exp):\n    return base ** exp\nprint(power(3))\n```\nTypeError: power() missing 1 required positional argument: 'exp'",
    "Can you resolve the error in this set helper?\n```python\nunique = {[1, 2], [3, 4]}\n```\nTypeError: unhashable type: 'list'",
    "Fix the failing slice below:\n```python\ndata = ['a', 'b', 'c', 'd']\nmid = len(data) / 2\nprint(data[:mid])\n```\nTypeError: slice indices must be integers or None or have an __index__ method",
    "It blows up inside the sort key:\n```python\nrecords = [{'n': 2}, {'n': '3'}]\nrecords.sort(key=lambda r: r['n'])\n```\nTypeError: '<' not supported between instances of 'str' and 'int'",
    # KeyError (9-15)
    "Fix this traceback:\n```python\ncounts = {}\nfor word in ['a', 'b', 'a']:\n    counts[word] += 1\n```\nKeyError: 'a'",
    "Why does config lookup crash?\n```python\ndef get_port(cfg):\n    return cfg['server']['port']\nprint(get_port({}))\n```\nKeyError: 'server'",
    "Repair this mapping update:\n```python\nd = {'x': 1}\nd.pop('y')\n```\nKeyError: 'y'",
    "My JSON reader throws a KeyError:\n```python\ndef user_email(row):\n    return row['contact']['email']\nprint(user_email({'contact': {}}))\n```\nKeyError: 'email'",
    "Fix the lookup error:\n```python\nscores = {'math': 90, 'cs': 95}\nprint(scores['physics'])\n```\nKeyError: 'physics'",
    "Crashes when removing an absent tag:\n```python\ntags = {'python', 'ml'}\ntags.remove('web')\n```\nKeyError: 'web'",
    "This formatter fails with missing placeholder:\n```python\n'{name} scored {pts}'.format(name='Kiran')\n```\nKeyError: 'pts'",
    # IndexError (16-22)
    "Fix the loop below:\n```python\narr = [10, 20, 30]\nfor i in range(len(arr) + 1):\n    print(arr[i])\n```\nIndexError: list index out of range",
    "This fails on an empty list:\n```python\ndef first_item(seq):\n    return seq[0]\nprint(first_item([]))\n```\nIndexError: list index out of range",
    "Repair my pairwise difference function:\n```python\ndef diffs(xs):\n    return [xs[i + 1] - xs[i] for i in range(len(xs))]\nprint(diffs([1, 4, 9]))\n```\nIndexError: list index out of range",
    "Throws an error splitting lines without a colon:\n```python\nline = 'no_separator_here'\nkey, val = line.split(':')[0], line.split(':')[1]\n```\nIndexError: list index out of range",
    "Popping from an empty stack fails:\n```python\nstack = []\ntop = stack.pop()\n```\nIndexError: pop from empty list",
    "Matrix indexing crashes:\n```python\ngrid = [[1, 2], [3, 4]]\nprint(grid[2][0])\n```\nIndexError: list index out of range",
    "My CLI arg reader crashes when no filename is passed:\n```python\nimport sys\nfname = sys.argv[1]\n```\nIndexError: list index out of range",
    # ValueError (23-29)
    "Fix this unpacking crash:\n```python\na, b = [1, 2, 3]\n```\nValueError: too many values to unpack (expected 2)",
    "Parsing crashes on bad numeric text:\n```python\nraw = ['1', '2', 'N/A', '4']\nnums = [int(x) for x in raw]\n```\nValueError: invalid literal for int() with base 10: 'N/A'",
    "My JSON loader crashes:\n```python\nimport json\nprint(json.loads(\"{'a': 1}\"))\n```\njson.decoder.JSONDecodeError: Expecting property name enclosed in double quotes",
    "This search fails when the element isn't present:\n```python\nnames = ['ali', 'bea']\npos = names.index('zoe')\n```\nValueError: 'zoe' is not in list",
    "Repair the date parser:\n```python\nfrom datetime import datetime\ndt = datetime.strptime('2026/27/12', '%Y-%m-%d')\n```\nValueError: time data '2026/27/12' does not match format '%Y-%m-%d'",
    "Why does math.sqrt fail here?\n```python\nimport math\ndef dist_step(x):\n    return math.sqrt(x)\nprint(dist_step(-4))\n```\nValueError: math domain error",
    "Removing a missing value errors out:\n```python\nxs = [1, 2, 3]\nxs.remove(99)\n```\nValueError: list.remove(x): x not in list",
    # ZeroDivisionError (30-35)
    "Fix the crash on empty input:\n```python\ndef mean(xs):\n    return sum(xs) / len(xs)\nprint(mean([]))\n```\nZeroDivisionError: division by zero",
    "Normalization blows up when all values match:\n```python\ndef minmax(xs):\n    lo, hi = min(xs), max(xs)\n    return [(x - lo) / (hi - lo) for x in xs]\nprint(minmax([5, 5, 5]))\n```\nZeroDivisionError: division by zero",
    "This percentage helper crashed:\n```python\ndef pct(part, total):\n    return 100 * part / total\nprint(pct(3, 0))\n```\nZeroDivisionError: division by zero",
    "Why did modulo fail in my hash bucket?\n```python\ndef bucket(h, n):\n    return h % n\nprint(bucket(42, 0))\n```\nZeroDivisionError: integer division or modulo by zero",
    "Repair this ratio calculator:\n```python\nratios = [a / b for a, b in [(4, 2), (3, 0)]]\n```\nZeroDivisionError: division by zero",
    "Fails computing average word length for whitespace:\n```python\ndef avg_word_len(s):\n    words = s.split()\n    return sum(len(w) for w in words) / len(words)\nprint(avg_word_len('   '))\n```\nZeroDivisionError: division by zero",
    # AttributeError (36-42)
    "Fix this AttributeError:\n```python\ndef clean(text):\n    return text.strip().lowr()\nprint(clean(' Hi '))\n```\nAttributeError: 'str' object has no attribute 'lowr'",
    "Appending to a tuple crashes:\n```python\npt = (1, 2)\npt.append(3)\n```\nAttributeError: 'tuple' object has no attribute 'append'",
    "Why does `.items()` fail here?\n```python\npairs = [('a', 1), ('b', 2)]\nfor k, v in pairs.items():\n    print(k, v)\n```\nAttributeError: 'list' object has no attribute 'items'",
    "My None check is broken:\n```python\ndef get_len(msg):\n    return len(msg.strip())\nprint(get_len(None))\n```\nAttributeError: 'NoneType' object has no attribute 'strip'",
    "Dict `.add` raised an error:\n```python\nseen = {}\nseen.add('item')\n```\nAttributeError: 'dict' object has no attribute 'add'",
    "Regex group failed:\n```python\nimport re\nm = re.search(r'\\d+', 'abc')\nprint(m.group(0))\n```\nAttributeError: 'NoneType' object has no attribute 'group'",
    "Method name typo crashing the loop:\n```python\nout = []\nfor i in range(3):\n    out.appnd(i)\n```\nAttributeError: 'list' object has no attribute 'appnd'",
    # NameError & UnboundLocalError (43-49)
    "This keeps throwing NameError:\n```python\ndef total_price(prices):\n    total = 0\n    for p in prices:\n        totl += p\n    return total\nprint(total_price([1, 2]))\n```\nNameError: name 'totl' is not defined",
    "Fix the scoping error:\n```python\ncount = 0\ndef inc():\n    count += 1\ninc()\n```\nUnboundLocalError: cannot access local variable 'count' where it is not associated with a value",
    "Why is `result` unbound on the else branch?\n```python\ndef check(x):\n    if x > 0:\n        result = 'pos'\n    return result\nprint(check(-1))\n```\nUnboundLocalError: cannot access local variable 'result' where it is not associated with a value",
    "Missing import error:\n```python\nprint(Counter(['a', 'a', 'b']))\n```\nNameError: name 'Counter' is not defined",
    "True/False casing error:\n```python\nflag = true\nprint(flag)\n```\nNameError: name 'true' is not defined",
    "Variable used before assignment:\n```python\nprint(user_name)\nuser_name = 'sam'\n```\nNameError: name 'user_name' is not defined",
    "Path isn't defined here:\n```python\nfor p in Path('.').glob('*.py'):\n    print(p)\n```\nNameError: name 'Path' is not defined",
    # SyntaxError & IndentationError (50-57)
    "Python won't even parse this:\n```python\ndef is_even(n)\n    return n % 2 == 0\n```\nSyntaxError: expected ':'",
    "Fix the syntax error:\n```python\nif x = 5:\n    print('five')\n```\nSyntaxError: invalid syntax. Maybe you meant '==' or ':=' instead of '='?",
    "Unexpected indent failure:\n```python\ndef hi():\nprint('hello')\n```\nIndentationError: expected an indented block after function definition on line 1",
    "Missing closing paren:\n```python\nprint(sum([1, 2, 3]\n```\nSyntaxError: '(' was never closed",
    "Syntax crash on f-string quotes:\n```python\nuser = {'name': 'Ravi'}\nmsg = f'hi {user['name']}'\n```\nSyntaxError: invalid syntax",
    "Fix the broken list literal:\n```python\nnums = [1, 2, 3\n4, 5]\n```\nSyntaxError: invalid syntax. Perhaps you forgot a comma?",
    "My return fails outside a function:\n```python\nfor x in [1, 2]:\n    if x == 2:\n        return x\n```\nSyntaxError: 'return' outside function",
    "Indentation error in loop:\n```python\nfor i in range(3):\n    print(i)\n  print('done')\n```\nIndentationError: unindent does not match any outer indentation level",
    # RecursionError, StopIteration, File/IO & misc (58-65)
    "This factorial blows the stack:\n```python\ndef fact(n):\n    return n * fact(n - 1)\nprint(fact(5))\n```\nRecursionError: maximum recursion depth exceeded",
    "Generator raises StopIteration inside comprehension:\n```python\ndef read_one(it):\n    return next(it)\nprint(read_one(iter([])))\n```\nStopIteration",
    "My custom dict mutates during iteration:\n```python\nd = {'a': 0, 'b': 1, 'c': 0}\nfor k, v in d.items():\n    if v == 0:\n        del d[k]\n```\nRuntimeError: dictionary changed size during iteration",
    "Set mutation while looping:\n```python\ns = {1, 2, 3}\nfor x in s:\n    if x % 2 == 0:\n        s.remove(x)\n```\nRuntimeError: Set changed size during iteration",
    "Unicode error when reading a Windows text file:\n```python\ntext = open('notes.txt').read()\n```\nUnicodeDecodeError: 'charmap' codec can't decode byte 0x9d",
    "Missing file crash:\n```python\nwith open('missing_cfg.json') as f:\n    data = f.read()\n```\nFileNotFoundError: [Errno 2] No such file or directory: 'missing_cfg.json'",
    "Import error using relative import in script:\n```python\nfrom .utils import helper\n```\nImportError: attempted relative import with no known parent package",
    "This assertion failed in my binary search:\n```python\ndef square(x):\n    return x * 2\nassert square(3) == 9\n```\nAssertionError",
]

DEBUG_NO_TB: List[str] = [
    "Why does this return None instead of the sorted list?\n```python\ndef sort_copy(xs):\n    return xs.sort()\n```",
    "My total comes out wrong whenever the list has negative numbers:\n```python\ndef find_max(nums):\n    best = 0\n    for n in nums:\n        if n > best:\n            best = n\n    return best\n```",
    "This skips every other element when deleting evens. Can you fix it?\n```python\nnums = [2, 4, 6, 7, 8]\nfor n in nums:\n    if n % 2 == 0:\n        nums.remove(n)\n```",
    "Every row in my matrix changes when I update just grid[0][0]!\n```python\ngrid = [[0] * 3] * 3\ngrid[0][0] = 1\n```",
    "All the callbacks print 2 instead of 0, 1, 2:\n```python\nfns = [lambda: i for i in range(3)]\nprint([f() for f in fns])\n```",
    "This keeps adding items from previous calls:\n```python\ndef collect(x, bucket=[]):\n    bucket.append(x)\n    return bucket\n```",
    "My loop stops one element too early:\n```python\ndef sum_range(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n```",
    "It says '10' is less than '2'. Fix the comparison:\n```python\nvals = ['10', '2', '30', '4']\nprint(sorted(vals))\n```",
    "Why is my average always slightly lower than expected?\n```python\ndef avg(a, b):\n    return a + b / 2\n```",
    "This function is supposed to return True for 'yes' or 'y' but always returns True:\n```python\ndef is_yes(ans):\n    return ans == 'yes' or 'y'\n```",
    "My countdown hangs forever when n is odd:\n```python\ndef count_down(n):\n    while n != 0:\n        print(n)\n        n -= 2\n```",
    "The palindrome check fails on 'Racecar':\n```python\ndef is_pal(s):\n    return s == s[::-1]\n```",
    "This returns the wrong index for duplicates — it gives the last instead of first:\n```python\ndef first_pos(xs, target):\n    pos = -1\n    for i, x in enumerate(xs):\n        if x == target:\n            pos = i\n    return pos\n```",
    "Copying the dict didn't isolate nested lists:\n```python\ndef clone(cfg):\n    return cfg.copy()\n```",
    "My binary search loops forever on missing elements:\n```python\ndef bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return -1\n```",
    "Why does 0.1 + 0.2 == 0.3 evaluate to False in my check?\n```python\ndef matches(a, b, expected):\n    return a + b == expected\n```",
    "This drops the last word of the sentence:\n```python\ndef count_words(s):\n    return s.strip().count(' ')\n```",
    "The function only checks the first item and returns immediately:\n```python\ndef all_positive(xs):\n    for x in xs:\n        if x > 0:\n            return True\n        else:\n            return False\n```",
    "My discount subtracts too much (10x off):\n```python\ndef apply_discount(price, percent):\n    return price * (1 - percent / 10)\n```",
    "Swapping variables overwrites the first value:\n```python\na, b = 1, 2\na = b\nb = a\n```",
    "My recursive sum returns None for empty input:\n```python\ndef rec_sum(xs):\n    if not xs:\n        return\n    return xs[0] + rec_sum(xs[1:])\n```",
    "Why does `is` return False for equal strings built at runtime?\n```python\ndef same_text(a, b):\n    return a is b\n```",
    "This function reverses only half the list back onto itself:\n```python\ndef rev(xs):\n    for i in range(len(xs)):\n        xs[i], xs[-i - 1] = xs[-i - 1], xs[i]\n    return xs\n```",
    "Checking emptiness fails on 0 even though 0 is a valid number:\n```python\ndef format_val(v):\n    if not v:\n        return 'missing'\n    return str(v)\n```",
    "The loop overwrites `res` every iteration so only the last result survives:\n```python\ndef squares(xs):\n    for x in xs:\n        res = [x * x]\n    return res\n```",
    "This string replacement doesn't stick:\n```python\ndef sanitize(s):\n    s.replace(' ', '_')\n    return s\n```",
    "My dedup function scrambles the original order:\n```python\ndef unique_in_order(xs):\n    return list(set(xs))\n```",
    "Why does my `finally` block swallow the return value?\n```python\ndef f():\n    try:\n        return 1\n    finally:\n        return 2\n```",
    "This regex matches the whole line instead of the shortest tag:\n```python\nimport re\ntags = re.findall(r'<.*>', '<a><b>')\n```",
    "The file writer leaves the file empty because the handle wasn't closed or flushed:\n```python\ndef write_note(path, txt):\n    f = open(path, 'w')\n    f.write(txt)\n```",
    "My `round(2.5)` returns 2 instead of rounding half up to 3. How should I fix it for currency?\n```python\nprint(round(2.5))\n```",
    "This filter keeps False/None instead of dropping only None:\n```python\ndef drop_none(xs):\n    return [x for x in xs if x]\n```",
    "Using `defaultdict` silently creates empty keys during lookups:\n```python\nfrom collections import defaultdict\nmp = defaultdict(list)\nhas_k = len(mp['missing']) > 0\n```",
    "My bit check `x & 1 == 0` gives the wrong answer due to precedence:\n```python\ndef is_even(x):\n    return x & 1 == 0\n```",
    "This merges dicts backwards — defaults overwrite user overrides:\n```python\ndef merge_cfg(defaults, user):\n    return {**user, **defaults}\n```",
]

# ---------------------------------------------------------------------------
# 100 diverse ANALYSE prompts (quality review / lint / maintainability / clean)
# ---------------------------------------------------------------------------
ANALYSE_PROMPTS: List[str] = [
    # Mutable defaults, bare except, broad except, scoping (1-20)
    "Review this Python function for potential pitfalls:\n```python\ndef add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```",
    "Is there any code quality concern here?\n```python\ndef parse(s):\n    try:\n        return int(s)\n    except:\n        return 0\n```",
    "Critique this snippet for maintainability and error handling:\n```python\ndef load_item(d, k):\n    try:\n        return d[k]\n    except Exception:\n        pass\n```",
    "Check this code for style and bug risks:\n```python\nimport os, sys, json\ndef greet(name):\n    return f'hello {name}'\n```",
    "Look over this function and point out issues:\n```python\ndef calc(x):\n    unused = x * 2\n    return x + 1\n```",
    "Audit this helper for Python best practices:\n```python\ndef filter_names(list):\n    return [str(id) for id in list]\n```",
    "Anything wrong with these comparisons?\n```python\ndef check(flag, val):\n    if flag == True and val == None:\n        return False\n    return True\n```",
    "Review this loop for performance:\n```python\ndef common(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out\n```",
    "Check this string-building code for efficiency and clarity:\n```python\ndef join_csv(rows):\n    s = ''\n    for r in rows:\n        s = s + str(r) + ','\n    return s\n```",
    "Evaluate this nested conditional structure:\n```python\ndef allow(u):\n    if u is not None:\n        if u.active:\n            if u.role == 'admin':\n                return True\n    return False\n```",
    "Can you assess the readability and safety of this file reader?\n```python\ndef read_all(p):\n    f = open(p)\n    data = f.read()\n    f.close()\n    return data\n```",
    "What smells or anti-patterns appear here?\n```python\nGLOBAL_RES = []\ndef push(v):\n    GLOBAL_RES.append(v)\n```",
    "Inspect this function for dead code or redundancy:\n```python\ndef is_big(n):\n    if n > 10:\n        return True\n    else:\n        return False\n```",
    "Review this code for subtle bugs:\n```python\ndef build_map(cfg={}):\n    cfg['ready'] = True\n    return cfg\n```",
    "Give me a short quality review of this comprehension:\n```python\nnums = list([x * 2 for x in range(10)])\n```",
    "Check this dict creation pattern:\n```python\ndef make_dict(pairs):\n    return dict([(k, v) for k, v in pairs])\n```",
    "Point out any issues with this type check:\n```python\ndef is_list(x):\n    return type(x) == list\n```",
    "Assess this snippet for clarity and style:\n```python\ndef f(a, b):\n    c = a + b\n    if c > 0:\n        return c\n    return c\n```",
    "What would you flag in a PR review of this code?\n```python\nfrom math import *\ndef area(r):\n    return pi * r * r\n```",
    "Examine this snippet for potential security problems:\n```python\ndef compute(expr):\n    return eval(expr)\n```",
    # More real-world Python review patterns (21-50)
    "Spot maintainability problems in this pricing logic:\n```python\ndef total(x):\n    return x * 1.18 if x > 500 else x * 1.05 + 40\n```",
    "Review this SQL query builder for risks:\n```python\ndef find_user(cur, name):\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")\n```",
    "Is this subprocess invocation risky?\n```python\nimport subprocess\ndef list_dir(path):\n    subprocess.run(f'ls {path}', shell=True)\n```",
    "Critique this exception re-raise:\n```python\ndef step(fn):\n    try:\n        return fn()\n    except ValueError as e:\n        raise e\n```",
    "Review this loop variable usage:\n```python\ndef check_rows(rows):\n    for row in rows:\n        if row < 0:\n            return False\n    else:\n        return True\n```",
    "Any issues with this class definition?\n```python\nclass Store:\n    items = []\n    def add(self, x):\n        self.items.append(x)\n```",
    "Assess this duplicate-key dict literal:\n```python\ncfg = {'timeout': 5, 'retries': 3, 'timeout': 10}\n```",
    "Evaluate this nested loop for time complexity:\n```python\ndef has_dup(xs):\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] == xs[j]:\n                return True\n    return False\n```",
    "Review this function's error messages and edge cases:\n```python\ndef div(a, b):\n    assert b != 0\n    return a / b\n```",
    "Check this pickle loader for safety:\n```python\nimport pickle\ndef load_blob(raw):\n    return pickle.loads(raw)\n```",
    "Give feedback on this logging call:\n```python\nimport logging\ndef work(user):\n    logging.info('User %s logged in' % user)\n```",
    "Review this generator expression vs list usage:\n```python\ndef any_even(xs):\n    return any([x % 2 == 0 for x in xs])\n```",
    "Spot unnecessary indexing in this loop:\n```python\ndef show(items):\n    for i in range(len(items)):\n        print(i, items[i])\n```",
    "Check this manual dict counter:\n```python\ndef count(words):\n    c = {}\n    for w in words:\n        if w in c:\n            c[w] = c[w] + 1\n        else:\n            c[w] = 1\n    return c\n```",
    "Evaluate this ternary chain for readability:\n```python\ndef label(n):\n    return 'low' if n < 0 else 'zero' if n == 0 else 'mid' if n < 10 else 'high'\n```",
    "Review this hardcoded secret pattern:\n```python\nAPI_KEY = 'sk-live-example-12345'\ndef headers():\n    return {'Authorization': API_KEY}\n```",
    "Critique this redundant `keys()` check:\n```python\ndef has(d, k):\n    return k in d.keys()\n```",
    "Check this `range(0, n)` and empty return style:\n```python\ndef make(n):\n    res = []\n    for i in range(0, n):\n        res.append(i)\n    return res\n```",
    "Look for subtle issues in this context-free lock usage:\n```python\ndef update(lock, data):\n    lock.acquire()\n    data['x'] += 1\n    lock.release()\n```",
    "Review this old-style string formatting:\n```python\ndef fmt(a, b):\n    return 'a={}, b={}'.format(a, b)\n```",
    "Assess this repeated file open inside a loop:\n```python\ndef save_all(path, lines):\n    for ln in lines:\n        with open(path, 'a') as f:\n            f.write(ln + '\\n')\n```",
    "Point out problems with this equality check:\n```python\ndef empty(xs):\n    if len(xs) == 0:\n        return True\n    return False\n```",
    "Review this lambda assigned to a variable:\n```python\ndouble = lambda x: x * 2\n```",
    "Check this unused parameter and shadowing:\n```python\ndef run(input, debug=False):\n    return input.strip()\n```",
    "Evaluate this `try` block width:\n```python\ndef process(p):\n    try:\n        data = open(p).read()\n        val = int(data.strip())\n        return 100 / val\n    except Exception:\n        return None\n```",
    "Critique this manual min/max search:\n```python\ndef smallest(xs):\n    xs.sort()\n    return xs[0]\n```",
    "Check this redundant boolean negations logic:\n```python\ndef valid(x):\n    if not (x != 0):\n        return False\n    return True\n```",
    "Review this `isinstance` cascade:\n```python\ndef is_num(x):\n    return isinstance(x, int) or isinstance(x, float)\n```",
    "Inspect this loop with unreachable code:\n```python\ndef find(xs, t):\n    for x in xs:\n        return x == t\n        print('checking', x)\n```",
    "Look over this mutable class config:\n```python\nclass Config:\n    flags = {'verbose': False}\n```",
    # More style, API design, complexity & typing reviews (51-80)
    "Review this function signature and naming:\n```python\ndef do(a, b, c, d, e, f):\n    return a + b + c + d + e + f\n```",
    "Check this repeated dictionary lookup:\n```python\ndef summary(d):\n    if 'user' in d and 'name' in d['user']:\n        return d['user']['name']\n    return None\n```",
    "Any concerns with `yaml.load` here?\n```python\nimport yaml\ndef parse_cfg(s):\n    return yaml.load(s)\n```",
    "Review this comprehension used only for side effects:\n```python\n[print(x) for x in [1, 2, 3]]\n```",
    "Critique this manual set difference:\n```python\ndef diff(a, b):\n    return set([x for x in a if x not in b])\n```",
    "Check this overly broad `noqa` suppression:\n```python\nfrom foo import *  # noqa\n```",
    "Assess this code using `os.path.join` repeatedly:\n```python\nimport os\ndef target(root):\n    return os.path.join(os.path.join(root, 'a'), 'b.txt')\n```",
    "Review this `dict.get` followed by `None` check:\n```python\ndef port(cfg):\n    p = cfg.get('port')\n    if p is None:\n        p = 8080\n    return p\n```",
    "Spot any readability issues in this boolean branch:\n```python\ndef can_go(a, b):\n    if a:\n        if b:\n            return True\n    return False\n```",
    "Check this `zip` call without `strict`:\n```python\ndef pair_up(xs, ys):\n    return list(zip(xs, ys))\n```",
    "Review this unnecessary `f` prefix string:\n```python\ndef title():\n    return f'Report Summary'\n```",
    "Evaluate this `not in` vs `not x in` style:\n```python\ndef missing(k, d):\n    return not k in d\n```",
    "Critique this `open` without explicit encoding:\n```python\ndef read_utf(p):\n    with open(p) as f:\n        return f.read()\n```",
    "Check this bare `pass` inside `except`:\n```python\ndef safe_del(d, k):\n    try:\n        del d[k]\n    except KeyError:\n        pass\n```",
    "Review this redundant `else` after `return`:\n```python\ndef sign(x):\n    if x < 0:\n        return -1\n    else:\n        return 1\n```",
    "Assess this `== False` check:\n```python\ndef off(state):\n    return state == False\n```",
    "Look at this unused loop variable:\n```python\ndef repeat(n):\n    out = []\n    for i in range(n):\n        out.append('x')\n    return out\n```",
    "Check this `super()` old Python 2 syntax:\n```python\nclass Child(object):\n    def __init__(self):\n        super(Child, self).__init__()\n```",
    "Critique this `Optional` old typing import:\n```python\nfrom typing import List, Dict, Optional\ndef f(x: List[int]) -> Optional[Dict[str, int]]:\n    return None\n```",
    "Review this duplicated condition check:\n```python\ndef check(x):\n    if x > 0:\n        return 'ok'\n    if x > 0 and x < 10:\n        return 'small'\n    return 'other'\n```",
    "Spot any flaw in this naive retry loop:\n```python\ndef retry(fn):\n    while True:\n        try:\n            return fn()\n        except Exception:\n            continue\n```",
    "Evaluate this recursive Fibonacci for performance:\n```python\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n```",
    "Review this `float` money arithmetic:\n```python\ndef balance(items):\n    return sum(i['price'] for i in items) - 0.1\n```",
    "Check this `tempfile.mktemp` usage:\n```python\nimport tempfile\ndef tmp():\n    return tempfile.mktemp()\n```",
    "Assess this shadowed exception variable / broad message:\n```python\ndef load(fn):\n    try:\n        return fn()\n    except Exception:\n        print('error')\n```",
    "Critique this string comparison for paths:\n```python\ndef is_py(path):\n    return path[-3:] == '.py'\n```",
    "Review this redundant `str()` call inside f-string:\n```python\ndef msg(n):\n    return f'count={str(n)}'\n```",
    "Check this `list(sorted(...))` pattern:\n```python\ndef order(xs):\n    return list(sorted(xs))\n```",
    "Inspect this function mutating its input argument unexpectedly:\n```python\ndef top(xs):\n    xs.pop()\n    return xs\n```",
    "Review this `assert` used for input validation:\n```python\ndef withdraw(bal, amt):\n    assert amt <= bal, 'insufficient'\n    return bal - amt\n```",
    # Clean well-written snippets (81-100) so analyse also handles zero-defect reviews
    "Check this small function — is anything worth changing?\n```python\ndef clamp(value: float, low: float, high: float) -> float:\n    \"\"\"Restrict value to the inclusive [low, high] interval.\"\"\"\n    if low > high:\n        raise ValueError('low must be <= high')\n    return max(low, min(high, value))\n```",
    "Review this helper for clarity and edge cases:\n```python\ndef safe_divide(num: float, den: float, default: float = 0.0) -> float:\n    \"\"\"Divide num by den, returning default when den is zero.\"\"\"\n    return default if den == 0 else num / den\n```",
    "Do you see any bugs or style issues here?\n```python\nfrom collections import Counter\n\ndef word_counts(text: str) -> Counter[str]:\n    return Counter(text.lower().split())\n```",
    "Please audit this function:\n```python\ndef chunked(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i : i + size] for i in range(0, len(items), size)]\n```",
    "Does this implementation have any maintainability issues?\n```python\nfrom pathlib import Path\n\ndef read_lines(path: Path) -> list[str]:\n    return path.read_text(encoding='utf-8').splitlines()\n```",
    "Review this simple dataclass:\n```python\nfrom dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass Point:\n    x: float\n    y: float\n```",
    "Anything to improve in this dedup helper?\n```python\ndef unique_ordered(items: list) -> list:\n    return list(dict.fromkeys(items))\n```",
    "Quick PR review on this helper:\n```python\ndef normalize_spaces(text: str) -> str:\n    return ' '.join(text.split())\n```",
    "Check whether this function needs refactoring:\n```python\ndef is_weekend(weekday: int) -> bool:\n    return weekday in (5, 6)\n```",
    "Rate the quality of this small utility:\n```python\nfrom math import isclose\n\ndef approx_equal(a: float, b: float, tol: float = 1e-9) -> bool:\n    return isclose(a, b, rel_tol=tol, abs_tol=tol)\n```",
    "Review this dict merge helper:\n```python\ndef merge_defaults(defaults: dict, overrides: dict) -> dict:\n    return {**defaults, **overrides}\n```",
    "Can you spot any flaw in this counter check?\n```python\ndef has_majority(votes: list[str], candidate: str) -> bool:\n    return bool(votes) and votes.count(candidate) > len(votes) // 2\n```",
    "Any lint or readability problems here?\n```python\ndef parse_flag(raw: str) -> bool:\n    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}\n```",
    "Review this path helper:\n```python\nfrom pathlib import Path\n\ndef python_files(root: Path) -> list[Path]:\n    return sorted(p for p in root.rglob('*.py') if p.is_file())\n```",
    "Check this accumulator helper:\n```python\ndef running_totals(values: list[int]) -> list[int]:\n    from itertools import accumulate\n    return list(accumulate(values))\n```",
    "Please review this small cache wrapper:\n```python\nfrom functools import lru_cache\n\n@lru_cache(maxsize=128)\ndef tribonacci(n: int) -> int:\n    if n <= 1:\n        return 0\n    if n == 2:\n        return 1\n    return tribonacci(n - 1) + tribonacci(n - 2) + tribonacci(n - 3)\n```",
    "Does this string truncator look clean?\n```python\ndef truncate(text: str, limit: int) -> str:\n    if limit < 3:\n        raise ValueError('limit must be >= 3')\n    return text if len(text) <= limit else text[: limit - 3] + '...'\n```",
    "Evaluate this percentage helper:\n```python\ndef percentage(part: float, whole: float) -> float:\n    if whole == 0:\n        raise ValueError('whole must not be zero')\n    return 100.0 * part / whole\n```",
    "Check this context manager snippet:\n```python\nfrom contextlib import contextmanager\nfrom time import perf_counter\n\n@contextmanager\ndef timer(record: list[float]):\n    t0 = perf_counter()\n    try:\n        yield\n    finally:\n        record.append(perf_counter() - t0)\n```",
    "Review this small validation helper:\n```python\ndef require_non_empty(items: list, name: str = 'items') -> list:\n    if not items:\n        raise ValueError(f'{name} must not be empty')\n    return items\n```",
]


def build_records(seed: int = 42) -> Tuple[List[dict], List[dict]]:
    assert len(WRITE_PROMPTS) == 100, f"expected 100 write prompts, got {len(WRITE_PROMPTS)}"
    assert len(DEBUG_WITH_TB) == 65, f"expected 65 debug_with_tb, got {len(DEBUG_WITH_TB)}"
    assert len(DEBUG_NO_TB) == 35, f"expected 35 debug_no_tb, got {len(DEBUG_NO_TB)}"
    assert len(ANALYSE_PROMPTS) == 100, f"expected 100 analyse prompts, got {len(ANALYSE_PROMPTS)}"

    rng = random.Random(seed)
    all_records: List[dict] = []
    seen = set()

    task_specs = [
        ("write", 0, [(p, None) for p in WRITE_PROMPTS]),
        ("debug", 1, [(p, True) for p in DEBUG_WITH_TB] + [(p, False) for p in DEBUG_NO_TB]),
        ("analyse", 2, [(p, None) for p in ANALYSE_PROMPTS]),
    ]

    held_out_records: List[dict] = []
    for task_name, task_id, items in task_specs:
        # Shuffle deterministically; hold out 20 per task (for debug: 13 with TB + 7 without TB).
        if task_name == "debug":
            with_tb = [(p, True) for p in DEBUG_WITH_TB]
            no_tb = [(p, False) for p in DEBUG_NO_TB]
            rng.shuffle(with_tb)
            rng.shuffle(no_tb)
            ho_set = set(p for p, _ in with_tb[:13] + no_tb[:7])
            ordered = with_tb + no_tb
        else:
            ordered = list(items)
            rng.shuffle(ordered)
            ho_set = set(p for p, _ in ordered[:20])

        for idx, (prompt, has_tb) in enumerate(ordered):
            if FORBIDDEN_LABELS_RE.search(prompt):
                raise ValueError(f"Task-label leak detected in {task_name}[{idx}]: {prompt[:100]!r}")
            h = exact_hash(prompt)
            if h in seen:
                raise ValueError(f"Duplicate router prompt detected in {task_name}[{idx}]: {prompt[:80]!r}")
            seen.add(h)
            split = "held_out" if prompt in ho_set else "train"
            rec = {
                "id": f"{task_name}_{idx:03d}",
                "task": task_name,
                "task_id": task_id,
                "split": split,
                "has_traceback": has_tb,
                "status": "pending_user_review",
                "prompt": prompt,
            }
            all_records.append(rec)
            if split == "held_out":
                held_out_records.append(rec)

    return all_records, held_out_records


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

    records, held_out = build_records(seed=args.seed)

    overlaps = []
    mbpp_n = 0
    if not args.skip_mbpp:
        print("Building MBPP decontamination index (full + sanitized, all splits)...")
        mbpp = MBPPIndex.from_huggingface(ngram_size=10)
        mbpp_n = mbpp.n_entries
        overlaps = check_against_mbpp(records, mbpp)
        print(f"  Checked {len(records)} router prompts against {mbpp_n:,} MBPP entries -> {len(overlaps)} overlap(s)")
        if overlaps:
            for o in overlaps:
                print("  OVERLAP:", json.dumps(o))
            sys.exit(1)

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (
        ("router_prompts_300.jsonl", records),
        ("router_prompts_train_240.jsonl", [r for r in records if r["split"] == "train"]),
        ("router_prompts_heldout_60.jsonl", held_out),
    ):
        with (out / name).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "total": len(records),
        "train": len(records) - len(held_out),
        "held_out": len(held_out),
        "per_task": {t: sum(1 for r in records if r["task"] == t) for t in ("write", "debug", "analyse")},
        "held_out_per_task": {t: sum(1 for r in held_out if r["task"] == t) for t in ("write", "debug", "analyse")},
        "debug_no_traceback_total": sum(1 for r in records if r["task"] == "debug" and r["has_traceback"] is False),
        "debug_no_traceback_held_out": sum(1 for r in held_out if r["task"] == "debug" and r["has_traceback"] is False),
        "mbpp_entries_checked": mbpp_n,
        "mbpp_overlaps": len(overlaps),
        "status": "pending_user_review",
    }
    (out / "router_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
