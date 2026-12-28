"""Deterministic bug injector that executes buggy code to capture real Python tracebacks.

All execution runs through sandbox.run_python_isolated (scrubbed env, temp dir, `-I`, timeout,
static AST safety screen).

Note on `prompt_has_traceback=False`:
  We ALWAYS execute the buggy snippet to confirm a real exception & traceback (saved in the
  record's `traceback` field). For ~20% of records (`no_traceback_prob=0.20`), we intentionally
  omit that traceback from the *user prompt* so both the router and Expert 1 learn to handle
  real-world debug requests pasted without an error log.
"""
import ast
import random
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

from sandbox import is_safe_python_snippet, run_python_isolated


@dataclass
class DebugExample:
    bug_type: str
    exception_type: str
    fixed_code: str
    buggy_code: str
    traceback: str
    prompt_has_traceback: bool


METHOD_TYPOS = {
    ".append(": ".appnd(",
    ".extend(": ".extnd(",
    ".items(": ".itms(",
    ".keys(": ".kys(",
    ".values(": ".vals(",
    ".lower(": ".lowr(",
    ".upper(": ".uppr(",
    ".split(": ".splt(",
    ".strip(": ".strp(",
    ".replace(": ".replce(",
    ".startswith(": ".startwith(",
    ".endswith(": ".endwith(",
}


def _make_realistic_typo(name: str, rng: random.Random, avoid: Set[str]) -> Optional[str]:
    """Generate a plausible human typo (drop char, swap adjacent chars, duplicate char, or case flip)."""
    if len(name) < 2:
        return None
    ops = []
    # Drop one interior/end character (keep first char unless >= 3 chars)
    start_idx = 1 if len(name) >= 3 else 0
    for i in range(start_idx, len(name)):
        cand = name[:i] + name[i + 1 :]
        if cand and cand.isidentifier() and cand not in avoid and cand != name:
            ops.append(cand)
    # Swap two adjacent distinct characters
    for i in range(len(name) - 1):
        if name[i] != name[i + 1]:
            cand = name[:i] + name[i + 1] + name[i] + name[i + 2 :]
            if cand.isidentifier() and cand not in avoid and cand != name:
                ops.append(cand)
    # Duplicate one character
    for i in range(len(name)):
        cand = name[:i] + name[i] + name[i:]
        if cand.isidentifier() and cand not in avoid and cand != name:
            ops.append(cand)
    # Flip casing of one alphabetic character
    for i, ch in enumerate(name):
        if ch.isalpha():
            flipped = ch.upper() if ch.islower() else ch.lower()
            cand = name[:i] + flipped + name[i + 1 :]
            if cand.isidentifier() and cand not in avoid and cand != name:
                ops.append(cand)
    if not ops:
        return None
    return rng.choice(ops)


def _annotation_node_ids(tree: ast.AST) -> Set[int]:
    """Collect AST node ids inside type annotations so mutations never target type hints."""
    ids: Set[int] = set()
    for node in ast.walk(tree):
        ann = None
        if isinstance(node, ast.arg) and node.annotation is not None:
            ann = node.annotation
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            ann = node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            ann = node.returns
        if ann is not None:
            for sub in ast.walk(ann):
                ids.add(id(sub))
    return ids


def _mutate_name_error(code: str, rng: random.Random) -> Optional[str]:
    """Introduce a realistic typo in one loaded local/variable name."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    builtins_skip = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    assigned: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
        elif isinstance(node, ast.arg):
            assigned.add(node.arg)
    avoid = assigned | builtins_skip
    ann_ids = _annotation_node_ids(tree)
    candidates = []
    for node in ast.walk(tree):
        if id(node) in ann_ids:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in assigned and node.id not in builtins_skip and len(node.id) >= 3:
                if hasattr(node, "lineno") and hasattr(node, "col_offset"):
                    candidates.append((node.lineno, node.col_offset, node.id))
    if not candidates:
        return None
    rng.shuffle(candidates)
    lines = code.splitlines(keepends=True)
    for lineno, col, ident in candidates:
        line = lines[lineno - 1]
        if line[col : col + len(ident)] != ident:
            continue
        typo = _make_realistic_typo(ident, rng, avoid)
        if typo is None:
            continue
        lines[lineno - 1] = line[:col] + typo + line[col + len(ident) :]
        mutated = "".join(lines)
        if mutated != code:
            return mutated
    return None


def _mutate_zero_division(code: str, rng: random.Random) -> Optional[str]:
    """Turn an existing division/floor-division/modulo divisor expression into 0."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            r = node.right
            if (
                hasattr(r, "lineno")
                and hasattr(r, "end_lineno")
                and r.lineno == r.end_lineno
                and hasattr(r, "col_offset")
                and hasattr(r, "end_col_offset")
            ):
                candidates.append(r)
    if not candidates:
        return None
    target = rng.choice(candidates)
    lines = code.splitlines(keepends=True)
    line = lines[target.lineno - 1]
    lines[target.lineno - 1] = line[: target.col_offset] + "0" + line[target.end_col_offset :]
    mutated = "".join(lines)
    return mutated if mutated != code else None


def _mutate_attribute_error(code: str, rng: random.Random) -> Optional[str]:
    hits = [(old, new) for old, new in METHOD_TYPOS.items() if old in code]
    if not hits:
        return None
    old, new = rng.choice(hits)
    return code.replace(old, new, 1)


def _mutate_index_error(code: str, rng: random.Random) -> Optional[str]:
    """Shift an integer or variable subscript index out of bounds (skipping type annotations and dict keys)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    ann_ids = _annotation_node_ids(tree)
    candidates = []
    for node in ast.walk(tree):
        if id(node) in ann_ids or not isinstance(node, ast.Subscript):
            continue
        if not isinstance(node.ctx, ast.Load):
            continue
        sl = node.slice
        if isinstance(sl, ast.Slice):
            continue
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            continue
        if (
            hasattr(sl, "lineno")
            and hasattr(sl, "end_lineno")
            and sl.lineno == sl.end_lineno
            and hasattr(sl, "col_offset")
            and hasattr(sl, "end_col_offset")
        ):
            candidates.append(sl)
    if not candidates:
        return None
    rng.shuffle(candidates)
    lines = code.splitlines(keepends=True)
    for sl in candidates:
        line = lines[sl.lineno - 1]
        orig = line[sl.col_offset : sl.end_col_offset]
        if isinstance(sl, ast.Constant) and isinstance(sl.value, int) and not isinstance(sl.value, bool):
            repl = str(abs(sl.value) + 10)
        elif isinstance(sl, ast.UnaryOp) and isinstance(sl.op, ast.USub):
            repl = "10"
        elif isinstance(sl, ast.Name):
            repl = f"{orig} + 10"
        else:
            continue
        if repl == orig:
            continue
        new_line = line[: sl.col_offset] + repl + line[sl.end_col_offset :]
        out = "".join(lines[: sl.lineno - 1] + [new_line] + lines[sl.lineno :])
        if out != code:
            return out
    return None


def _mutate_key_error(code: str, rng: random.Random) -> Optional[str]:
    """Introduce a realistic typo in a string-literal dictionary subscript key."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    ann_ids = _annotation_node_ids(tree)
    candidates = []
    for node in ast.walk(tree):
        if id(node) in ann_ids or not isinstance(node, ast.Subscript):
            continue
        if not isinstance(node.ctx, ast.Load):
            continue
        sl = node.slice
        if (
            isinstance(sl, ast.Constant)
            and isinstance(sl.value, str)
            and len(sl.value) >= 2
            and hasattr(sl, "lineno")
            and hasattr(sl, "end_lineno")
            and sl.lineno == sl.end_lineno
            and hasattr(sl, "col_offset")
            and hasattr(sl, "end_col_offset")
        ):
            candidates.append(sl)
    if not candidates:
        return None
    rng.shuffle(candidates)
    lines = code.splitlines(keepends=True)
    for sl in candidates:
        line = lines[sl.lineno - 1]
        raw_lit = line[sl.col_offset : sl.end_col_offset]
        if len(raw_lit) < 4 or raw_lit[0] not in ("'", '"'):
            continue
        quote = raw_lit[0]
        key_text = sl.value
        # Realistic key typo: drop last char, swap adjacent chars, or flip case of first char
        typo = None
        if len(key_text) >= 3:
            i = rng.randrange(0, len(key_text) - 1)
            swapped = key_text[:i] + key_text[i + 1] + key_text[i] + key_text[i + 2 :]
            typo = swapped if swapped != key_text else key_text[:-1]
        else:
            typo = key_text[:-1]
        if not typo or typo == key_text:
            continue
        new_lit = f"{quote}{typo}{quote}"
        new_line = line[: sl.col_offset] + new_lit + line[sl.end_col_offset :]
        out = "".join(lines[: sl.lineno - 1] + [new_line] + lines[sl.lineno :])
        if out != code:
            return out
    return None


def _mutate_type_error(code: str, rng: random.Random) -> Optional[str]:
    """Drop one argument from a multi-argument function call."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and len(node.args) >= 2 and not node.keywords:
            if hasattr(node.args[-1], "lineno") and hasattr(node.args[-1], "end_col_offset"):
                candidates.append(node)
    if not candidates:
        return None
    call = rng.choice(candidates)
    lines = code.splitlines(keepends=True)
    last_arg = call.args[-1]
    prev_arg = call.args[-2]
    if last_arg.lineno != prev_arg.end_lineno:
        return None
    line = lines[last_arg.lineno - 1]
    lines[last_arg.lineno - 1] = line[: prev_arg.end_col_offset] + line[last_arg.end_col_offset :]
    mutated = "".join(lines)
    return mutated if mutated != code else None


def _mutate_syntax_error(code: str, rng: random.Random) -> Optional[str]:
    """Remove trailing colon from a def/if/for/while/else header line."""
    lines = code.splitlines(keepends=True)
    hits = [
        i for i, line in enumerate(lines)
        if re.match(r"^\s*(def|class|if|elif|else|for|while|try|except|finally)\b.*:\s*(?:#.*)?$", line)
    ]
    if not hits:
        return None
    i = rng.choice(hits)
    idx = lines[i].rfind(":")
    lines[i] = lines[i][:idx] + lines[i][idx + 1 :]
    return "".join(lines)


def _mutate_indentation_error(code: str, rng: random.Random) -> Optional[str]:
    """Unindent the first non-empty indented body line after a block header."""
    lines = code.splitlines(keepends=True)
    hits = []
    for i in range(len(lines) - 1):
        if re.match(r"^\s*(def|if|for|while)\b.*:\s*$", lines[i]):
            nxt = lines[i + 1]
            if nxt.startswith("    ") and nxt.strip():
                hits.append(i + 1)
    if not hits:
        return None
    j = rng.choice(hits)
    lines[j] = lines[j][4:]
    return "".join(lines)


MUTATORS: List[Tuple[str, Callable[[str, random.Random], Optional[str]]]] = [
    ("name_error", _mutate_name_error),
    ("zero_division", _mutate_zero_division),
    ("attribute_error", _mutate_attribute_error),
    ("index_error", _mutate_index_error),
    ("key_error", _mutate_key_error),
    ("type_error", _mutate_type_error),
    ("syntax_error", _mutate_syntax_error),
    ("indentation_error", _mutate_indentation_error),
]

EXPECTED_EXCEPTIONS = {
    "name_error": ("NameError", "UnboundLocalError"),
    "zero_division": ("ZeroDivisionError",),
    "attribute_error": ("AttributeError",),
    "index_error": ("IndexError",),
    "key_error": ("KeyError",),
    "type_error": ("TypeError",),
    "syntax_error": ("SyntaxError", "IndentationError"),
    "indentation_error": ("IndentationError", "SyntaxError"),
}


def synthesize_smoke_call(code: str) -> Optional[str]:
    """
    If `code` defines a single function with no top-level execution, append a simple
    deterministic call with safe dummy values to test execution and capture real errors.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    has_top_exec = any(
        not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Expr))
        or (isinstance(stmt, ast.Expr) and not isinstance(stmt.value, ast.Constant))
        for stmt in tree.body
    )
    if has_top_exec:
        return code

    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if len(funcs) != 1:
        return None
    fn = funcs[0]
    n_req = len(fn.args.args) - len(fn.args.defaults)
    if n_req > 3 or fn.args.vararg or fn.args.kwonlyargs:
        return None

    arg_candidates = []
    for arg in fn.args.args[:n_req]:
        name = arg.arg.lower()
        if any(k in name for k in ("nums", "arr", "lst", "list", "items", "seq", "vals", "data")):
            arg_candidates.append("[1, 2, 3, 4]")
        elif any(k in name for k in ("str", "text", "word", "name", "msg", "char", "sentence", "s")):
            arg_candidates.append("'hello world'")
        elif any(k in name for k in ("dict", "map", "mapping", "cfg", "counts", "d")):
            arg_candidates.append("{'a': 1, 'b': 2}")
        else:
            arg_candidates.append("5")
    call_expr = f"{fn.name}({', '.join(arg_candidates)})"
    return f"{code.rstrip()}\n\nif __name__ == '__main__':\n    print({call_expr})\n"


def inject_and_capture(
    code: str,
    *,
    rng: random.Random,
    preferred_types: Optional[List[str]] = None,
    allowed_types: Optional[Set[str]] = None,
    timeout: float = 2.0,
    no_traceback_prob: float = 0.20,
) -> Optional[DebugExample]:
    """
    Verify `code` is safe and runs cleanly (exit 0), inject a bug from `allowed_types`
    (respecting caller per-type caps), execute in isolation, confirm expected exception,
    and return a DebugExample.
    """
    safe, _ = is_safe_python_snippet(code)
    if not safe:
        return None

    runnable = synthesize_smoke_call(code)
    if not runnable:
        return None

    orig_res = run_python_isolated(runnable, timeout=timeout, check_ast_safe=True)
    if orig_res.returncode != 0 or orig_res.timed_out:
        return None

    mutators = [m for m in MUTATORS if allowed_types is None or m[0] in allowed_types]
    if not mutators:
        return None
    if preferred_types:
        order = {t: i for i, t in enumerate(preferred_types)}
        mutators.sort(key=lambda pair: (order.get(pair[0], len(order)), rng.random()))
    else:
        rng.shuffle(mutators)

    for bug_type, fn in mutators:
        buggy = fn(runnable, rng)
        if not buggy or buggy == runnable:
            continue
        check_safe = bug_type not in ("syntax_error", "indentation_error")
        res = run_python_isolated(buggy, timeout=timeout, check_ast_safe=check_safe)
        if res.returncode == 0 or res.timed_out or not res.stderr.strip():
            continue
        exc_type = res.exception_type or ""
        if exc_type not in EXPECTED_EXCEPTIONS[bug_type]:
            continue
        return DebugExample(
            bug_type=bug_type,
            exception_type=exc_type,
            fixed_code=runnable.strip(),
            buggy_code=buggy.strip(),
            traceback=res.stderr.strip(),
            prompt_has_traceback=(rng.random() >= no_traceback_prob),
        )
    return None
