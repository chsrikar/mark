"""Deterministic bug injector that executes buggy code to capture real Python tracebacks.

All execution runs through sandbox.run_python_isolated (scrubbed env, temp dir, `-I`, timeout,
static AST safety screen).
"""
import ast
import random
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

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


def _mutate_name_error(code: str, rng: random.Random) -> Optional[str]:
    """Misspell one loaded local/variable name inside the script."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    builtins_skip = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    assigned = set()
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
        elif isinstance(node, ast.arg):
            assigned.add(node.arg)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in assigned and node.id not in builtins_skip and len(node.id) >= 2:
                if hasattr(node, "lineno") and hasattr(node, "col_offset"):
                    candidates.append((node.lineno, node.col_offset, node.id))
    if not candidates:
        return None
    lineno, col, ident = rng.choice(candidates)
    lines = code.splitlines(keepends=True)
    line = lines[lineno - 1]
    if line[col : col + len(ident)] != ident:
        return None
    lines[lineno - 1] = line[:col] + f"{ident}_val" + line[col + len(ident) :]
    mutated = "".join(lines)
    return mutated if mutated != code else None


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
    """Replace an integer subscript index with an out-of-range index."""
    matches = list(re.finditer(r"(\[)(\s*[0-9]+\s*)(\])", code))
    if not matches:
        return None
    m = rng.choice(matches)
    return code[: m.start(2)] + "999" + code[m.end(2) :]


def _mutate_key_error(code: str, rng: random.Random) -> Optional[str]:
    """Corrupt a string literal dictionary subscript key."""
    matches = list(re.finditer(r'(\[)(["\'])([A-Za-z0-9_ -]+)\2(\])', code))
    if not matches:
        return None
    m = rng.choice(matches)
    return code[: m.start(3)] + m.group(3) + "_missing" + code[m.end(3) :]


def _mutate_type_error(code: str, rng: random.Random) -> Optional[str]:
    """Drop one argument from a multi-argument function call or add a string to a numeric literal."""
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
    If `code` defines a function with no top-level execution, append a simple deterministic
    call with safe dummy values so we can test execution and capture real runtime errors.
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
    timeout: float = 2.0,
    no_traceback_prob: float = 0.20,
) -> Optional[DebugExample]:
    """
    Verify `code` is safe and runs cleanly (exit 0), inject a bug, run the buggy code in
    isolation, confirm it crashes with the expected exception, and return a DebugExample.
    """
    safe, _ = is_safe_python_snippet(code)
    if not safe:
        return None

    runnable = synthesize_smoke_call(code)
    if not runnable:
        return None

    # Original must succeed cleanly with exit code 0 before injecting any bug.
    orig_res = run_python_isolated(runnable, timeout=timeout, check_ast_safe=True)
    if orig_res.returncode != 0 or orig_res.timed_out:
        return None

    mutators = list(MUTATORS)
    if preferred_types:
        order = {t: i for i, t in enumerate(preferred_types)}
        mutators.sort(key=lambda pair: (order.get(pair[0], len(order)), rng.random()))
    else:
        rng.shuffle(mutators)

    for bug_type, fn in mutators:
        buggy = fn(runnable, rng)
        if not buggy or buggy == runnable:
            continue
        # Syntax/Indentation errors won't pass ast.parse, so skip AST safety screen ONLY for
        # those two mutations derived directly from an already AST-verified safe runnable script.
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
