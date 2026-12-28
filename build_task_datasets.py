#!/usr/bin/env python3
"""
Phase 2: Build write, debug, and analyse task datasets (pilot 100/task first).

Sources:
  - write   : flytech/python-codes-25k (MIT, small function-level valid Python, MBPP-removed)
  - debug   : AST-safe runnable scripts from flytech/python-codes-25k + bug_injector.py
              (realistic typos, per-type caps, real captured Python tracebacks)
  - analyse : Nan-Do/code-search-net-python (Apache-2.0) + flytech/python-codes-25k (MIT),
              short code-quality reviews grounded in real `ruff` findings
              (F821 ignored ONLY for isolated functions without module-level imports)

Safety:
  - Default mode is 'pilot' (100 kept samples per task). Full runs require BOTH
    '--mode full --approved-full-run' AND running inside Docker with --network none
    (or '--docker-verified' after verifying container isolation).
  - Strict MBPP decontamination applied to every task (both prompt & code/answer).
  - Never puts a task label inside the input prompt text.
  - All data outputs go to `data/` (gitignored).
"""
import argparse
import ast
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from bug_injector import MUTATORS, inject_and_capture
from prepare_corpus import SPECIAL_TOKENS, MBPPIndex, exact_hash
from sandbox import is_safe_python_snippet, run_ruff_check, sandbox_limits

BOS = "<|bos|>"
EOS = "<|eos|>"

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FORBIDDEN_LABELS_RE = re.compile(
    r"(?:\[(?:write|debug|analyse|analyze)\]|###\s*task\b|\btask\s*:\s*(?:write|debug|analyse|analyze)\b|\bexpert\s+[012]\b)",
    re.IGNORECASE,
)
# Drop instructions that START with fix/correct/resolve/debug (not every mention of "error"/"bug").
WRITE_DEBUG_START_RE = re.compile(r"^\s*(?:fix|correct|resolve|debug)\b", re.IGNORECASE)

WRITE_PROMPT_TEMPLATES = (
    "{inst}",
    "Implement the following in Python:\n{inst}",
    "Write clean Python code for the following:\n{inst}",
)

DEBUG_WITH_TB_TEMPLATES = (
    "Fix this Python code:\n```python\n{buggy}\n```\n\nError:\n```\n{tb}\n```",
    "This script fails with the traceback below. Return the fixed version:\n```python\n{buggy}\n```\n\n```\n{tb}\n```",
    "Something is broken in this snippet and it raises an error:\n```python\n{buggy}\n```\n\n{tb}",
)

DEBUG_NO_TB_TEMPLATES = (
    "This Python snippet is broken. Please fix it:\n```python\n{buggy}\n```",
    "Can you find and fix the bug in this code?\n```python\n{buggy}\n```",
)

ANALYSE_TEMPLATES = (
    "Review this Python code for bugs, style issues, and maintainability:\n```python\n{code}\n```",
    "Check this snippet for code quality problems and suggest fixes:\n```python\n{code}\n```",
    "Take a look at this Python code. Is there anything worth cleaning up?\n```python\n{code}\n```",
)

DOCKER_FULL_RUN_CMD = (
    "docker run --rm --network none --read-only "
    "--tmpfs /tmp:rw,noexec,size=128m --memory 512m --cpus 1 --pids-limit 64 "
    "--user 65534:65534 -e MARK_IN_DOCKER=1 "
    "-v <data_dir>:/data:ro -v <out_dir>:/out python:3.11-slim "
    "python /app/build_task_datasets.py --mode full --approved-full-run --docker-verified"
)


def in_docker_container() -> bool:
    return os.path.exists("/.dockerenv") or os.environ.get("MARK_IN_DOCKER") == "1"


def format_training_text(prompt: str, answer: str) -> str:
    """Exact Mark prompt schema; asserts zero task-label leakage."""
    if FORBIDDEN_LABELS_RE.search(prompt):
        raise ValueError(f"Task label leaked into prompt: {prompt[:120]!r}")
    return f"{BOS}### Request\n{prompt.strip()}\n### Response\n{answer.strip()}{EOS}"


def extract_python_code(raw: str) -> str:
    """Extract Python source from raw or markdown-fenced output."""
    if not raw:
        return ""
    m = FENCE_RE.search(raw)
    code = m.group(1) if m else raw
    return code.strip()


def has_special_token(text: str) -> bool:
    return any(tok in text for tok in SPECIAL_TOKENS)


def is_isolated_function(code: str) -> bool:
    """
    Return True when `code` is an extracted function/class snippet without module-level
    imports or global setup (so missing imports/sibling names are context omissions, not bugs).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    has_def = False
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            has_def = True
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        return False
    return has_def


def classify_write_candidate(
    instruction: str,
    raw_output: str,
    *,
    max_chars: int = 1200,
    max_lines: int = 45,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate a `write` candidate, preferring small function-level tasks.
    Returns (cleaned_code, None) if kept, or (None, exact_drop_reason) if rejected.
    """
    inst = (instruction or "").strip()
    if len(inst) < 15 or len(inst) > 600:
        return None, "drop_inst_len"
    if WRITE_DEBUG_START_RE.match(inst):
        return None, "drop_debug_start"
    if has_special_token(inst) or has_special_token(raw_output or ""):
        return None, "drop_special_token"
    if FORBIDDEN_LABELS_RE.search(inst):
        return None, "drop_label_leak"

    code = extract_python_code(raw_output)
    if len(code) < 50:
        return None, "drop_code_too_short"
    if len(code) > max_chars:
        return None, "drop_code_too_long"
    if len(code.splitlines()) > max_lines:
        return None, "drop_too_many_lines"
    if "input(" in code:
        return None, "drop_input_call"
    if "while True:" in code:
        return None, "drop_daemon_loop"
    if "def " not in code:
        return None, "drop_no_def"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, "drop_syntax_error"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)):
        return None, "drop_no_def"
    return code, None


def is_clean_write_candidate(instruction: str, raw_output: str) -> Optional[str]:
    code, _ = classify_write_candidate(instruction, raw_output)
    return code


def format_ruff_review(findings: List[dict], *, is_isolated: bool = False, max_findings: int = 8) -> str:
    """Turn real `ruff` JSON findings into a concise, accurate, grounded review."""
    if not findings:
        scope = (
            "static checks (excluding F821 undefined-name since this is an isolated function without imports)"
            if is_isolated
            else "checked static rules (syntax/flakes, warnings, bugbear, simplifications, comprehensions, pyupgrade)"
        )
        return f"No issues found by the {scope}. The code looks clean under these checks."
    shown = findings[:max_findings]
    lines = [f"Found {len(findings)} issue(s):"]
    for f in shown:
        line_no = f.get("row", 0)
        code = f.get("code", "")
        msg = f.get("message", "").rstrip(".")
        hint = f.get("fix_hint", "").strip()
        if hint:
            lines.append(f"- Line {line_no} ({code}): {msg}. Suggestion: {hint}.")
        else:
            lines.append(f"- Line {line_no} ({code}): {msg}.")
    if len(findings) > max_findings:
        lines.append(f"- ...and {len(findings) - max_findings} more finding(s) omitted for brevity.")
    return "\n".join(lines)


def split_label(key: str, val_pct: float = 0.10, test_pct: float = 0.10) -> str:
    digest = hashlib.blake2b(key.encode("utf-8", errors="ignore"), digest_size=8).digest()
    frac = int.from_bytes(digest, "little") / float(1 << 64)
    if frac < test_pct:
        return "test"
    if frac < test_pct + val_pct:
        return "val"
    return "train"


def iter_flytech_stream() -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("flytech/python-codes-25k", split="train", streaming=True)
    for row in ds:
        yield {
            "source": "flytech/python-codes-25k",
            "license": "mit",
            "instruction": row.get("instruction") or "",
            "input": row.get("input") or "",
            "output": row.get("output") or "",
        }


def iter_csn_stream() -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("Nan-Do/code-search-net-python", split="train", streaming=True)
    for row in ds:
        yield {
            "source": "Nan-Do/code-search-net-python",
            "license": "apache-2.0",
            "code": row.get("original_string") or row.get("code") or "",
            "repo": str(row.get("repo") or ""),
        }


def iter_interleaved_analyse_stream() -> Iterator[dict]:
    """Mix isolated CodeSearchNet functions with self-contained flytech scripts."""
    csn = iter_csn_stream()
    fly = iter_flytech_stream()
    csn_done = fly_done = False
    toggle = 0
    while not (csn_done and fly_done):
        if toggle % 2 == 0 and not csn_done:
            try:
                yield next(csn)
            except StopIteration:
                csn_done = True
        elif not fly_done:
            try:
                yield next(fly)
            except StopIteration:
                fly_done = True
        toggle += 1


def _record_mbpp_hit(removed: List[dict], task: str, source: str, hit: dict, preview: str) -> None:
    if len(removed) < 100:
        removed.append({
            "task": task,
            "source": source,
            "match_type": hit["match_type"],
            "matched_text": hit["matched_text"],
            "mbpp_task_id": hit["task_id"],
            "mbpp_config": hit["config"],
            "mbpp_split": hit["split"],
            "preview": preview[:300],
        })


def build_write_dataset(
    stream: Iterable[dict],
    mbpp_index: MBPPIndex,
    *,
    target_n: int,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    seen = set()
    kept, removed_mbpp = [], []
    counts = Counter()

    for row in stream:
        if len(kept) >= target_n:
            break
        counts["seen"] += 1
        inst = (row.get("instruction") or "").strip()
        extra_in = (row.get("input") or "").strip()
        if extra_in and not extra_in.endswith("...") and len(extra_in) < 200:
            inst = f"{inst}\nContext: {extra_in}"
        code, drop_reason = classify_write_candidate(inst, row.get("output") or "")
        if drop_reason is not None:
            counts[drop_reason] += 1
            continue
        hit = mbpp_index.check(inst) or mbpp_index.check(code)
        if hit is not None:
            counts["drop_mbpp"] += 1
            _record_mbpp_hit(removed_mbpp, "write", row.get("source", ""), hit, inst + "\n" + code)
            continue
        h = exact_hash(inst + "\n" + code)
        if h in seen:
            counts["drop_dup"] += 1
            continue
        seen.add(h)
        prompt = rng.choice(WRITE_PROMPT_TEMPLATES).format(inst=inst)
        kept.append({
            "source": row.get("source", ""),
            "license": row.get("license", ""),
            "prompt": prompt,
            "answer": code,
            "formatted": format_training_text(prompt, code),
        })
        counts["kept"] += 1
    return {"items": kept, "mbpp_removed": removed_mbpp, "counts": dict(counts)}


def build_debug_dataset(
    stream: Iterable[dict],
    mbpp_index: MBPPIndex,
    *,
    target_n: int,
    per_type_cap: Optional[int] = None,
    seed: int = 42,
    timeout: float = 2.0,
    max_seen: int = 6000,
) -> dict:
    rng = random.Random(seed + 1)
    seen = set()
    kept, removed_mbpp = [], []
    counts = Counter()
    bug_counts = Counter()
    exc_counts = Counter()

    all_bug_types = [name for name, _ in MUTATORS]
    cap = per_type_cap if per_type_cap is not None else max(1, math.ceil(target_n / len(all_bug_types)) + 2)
    # Prefer index_error and key_error first when under cap because they are rarer in small scripts.
    rarity_boost = {"index_error": 0, "key_error": 0, "zero_division": 1}

    for row in stream:
        if len(kept) >= target_n or counts["seen"] >= max_seen:
            break
        allowed = {b for b in all_bug_types if bug_counts[b] < cap}
        if not allowed:
            break
        counts["seen"] += 1
        code = extract_python_code(row.get("output") or row.get("code") or "")
        if len(code) < 50 or len(code) > 2000 or has_special_token(code):
            counts["drop_filter"] += 1
            continue
        if "input(" in code or "while True:" in code:
            counts["drop_filter"] += 1
            continue
        safe, _ = is_safe_python_snippet(code)
        if not safe:
            counts["drop_unsafe_or_syntax"] += 1
            continue
        hit = mbpp_index.check(code)
        if hit is not None:
            counts["drop_mbpp"] += 1
            _record_mbpp_hit(removed_mbpp, "debug", row.get("source", ""), hit, code)
            continue
        h = exact_hash(code)
        if h in seen:
            counts["drop_dup"] += 1
            continue

        pref = sorted(
            allowed,
            key=lambda b: (rarity_boost.get(b, 2) if bug_counts[b] < 5 else 2, bug_counts[b], rng.random()),
        )
        ex = inject_and_capture(
            code,
            rng=rng,
            preferred_types=pref,
            allowed_types=allowed,
            timeout=timeout,
            no_traceback_prob=0.20,
        )
        if ex is None:
            counts["drop_no_valid_bug"] += 1
            continue

        hit2 = mbpp_index.check(ex.buggy_code) or mbpp_index.check(ex.fixed_code)
        if hit2 is not None:
            counts["drop_mbpp"] += 1
            _record_mbpp_hit(removed_mbpp, "debug", row.get("source", ""), hit2, ex.buggy_code)
            continue

        seen.add(h)
        if ex.prompt_has_traceback:
            prompt = rng.choice(DEBUG_WITH_TB_TEMPLATES).format(buggy=ex.buggy_code, tb=ex.traceback)
        else:
            prompt = rng.choice(DEBUG_NO_TB_TEMPLATES).format(buggy=ex.buggy_code)
        if FORBIDDEN_LABELS_RE.search(prompt):
            counts["drop_label_leak"] += 1
            continue
        kept.append({
            "source": row.get("source", ""),
            "license": row.get("license", ""),
            "bug_type": ex.bug_type,
            "exception_type": ex.exception_type,
            "prompt_has_traceback": ex.prompt_has_traceback,
            "traceback": ex.traceback,
            "prompt": prompt,
            "answer": ex.fixed_code,
            "formatted": format_training_text(prompt, ex.fixed_code),
        })
        bug_counts[ex.bug_type] += 1
        exc_counts[ex.exception_type] += 1
        counts["kept"] += 1
        counts["kept_with_tb" if ex.prompt_has_traceback else "kept_no_tb"] += 1

    return {
        "items": kept,
        "mbpp_removed": removed_mbpp,
        "counts": dict(counts),
        "per_type_cap": cap,
        "bug_types": dict(bug_counts),
        "exception_types": dict(exc_counts),
    }


def build_analyse_dataset(
    stream: Iterable[dict],
    mbpp_index: MBPPIndex,
    *,
    target_n: int,
    seed: int = 42,
    clean_ratio: float = 0.25,
    max_seen: int = 4000,
) -> dict:
    rng = random.Random(seed + 2)
    seen = set()
    kept, removed_mbpp = [], []
    counts = Counter()
    rule_counts = Counter()
    max_clean = max(1, int(target_n * clean_ratio))
    n_clean = 0

    for row in stream:
        if len(kept) >= target_n or counts["seen"] >= max_seen:
            break
        counts["seen"] += 1
        code = extract_python_code(row.get("code") or row.get("output") or "")
        if len(code) < 80 or len(code) > 2200 or has_special_token(code):
            counts["drop_filter"] += 1
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            counts["drop_syntax"] += 1
            continue
        hit = mbpp_index.check(code)
        if hit is not None:
            counts["drop_mbpp"] += 1
            _record_mbpp_hit(removed_mbpp, "analyse", row.get("source", ""), hit, code)
            continue
        h = exact_hash(code)
        if h in seen:
            counts["drop_dup"] += 1
            continue

        isolated = is_isolated_function(code)
        ignore_rules = "W292,E501,F821" if isolated else "W292,E501"
        findings = run_ruff_check(code, ignore=ignore_rules)
        if not findings:
            if n_clean >= max_clean:
                counts["drop_excess_clean"] += 1
                continue
            n_clean += 1
            counts["kept_clean"] += 1
        else:
            counts["kept_with_findings"] += 1
            for f in findings:
                rule_counts[f["code"]] += 1

        seen.add(h)
        counts["kept_isolated" if isolated else "kept_self_contained"] += 1
        review = format_ruff_review(findings, is_isolated=isolated)
        prompt = rng.choice(ANALYSE_TEMPLATES).format(code=code)
        if FORBIDDEN_LABELS_RE.search(prompt):
            counts["drop_label_leak"] += 1
            continue
        kept.append({
            "source": row.get("source", ""),
            "license": row.get("license", ""),
            "is_isolated_function": isolated,
            "ruff_ignore": ignore_rules,
            "num_findings": len(findings),
            "ruff_findings": findings,
            "prompt": prompt,
            "answer": review,
            "formatted": format_training_text(prompt, review),
        })
        counts["kept"] += 1

    return {
        "items": kept,
        "mbpp_removed": removed_mbpp,
        "counts": dict(counts),
        "top_ruff_rules": dict(rule_counts.most_common(15)),
    }


def write_splits(out_dir: pathlib.Path, task: str, items: List[dict], val_pct: float, test_pct: float) -> dict:
    buckets: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for item in items:
        s = split_label(item["prompt"], val_pct=val_pct, test_pct=test_pct)
        buckets[s].append(item)
    if len(items) >= 10:
        for s in ("val", "test"):
            if not buckets[s] and len(buckets["train"]) > 2:
                buckets[s].append(buckets["train"].pop())
    counts = {}
    for s, rows in buckets.items():
        p = out_dir / f"{task}_{s}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[s] = len(rows)
    return counts


def save_and_report(out_dir: pathlib.Path, mode: str, results: Dict[str, dict], mbpp_n: int, elapsed: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    val_pct, test_pct = (0.10, 0.10) if mode == "pilot" else (0.05, 0.05)
    summary = {
        "mode": mode,
        "mbpp_entries_indexed": mbpp_n,
        "elapsed_seconds": round(elapsed, 2),
        "sandbox_limits": sandbox_limits(),
        "tasks": {},
    }
    for task, res in results.items():
        splits = write_splits(out_dir, task, res["items"], val_pct=val_pct, test_pct=test_pct)
        mbpp_path = out_dir / f"{task}_mbpp_removed.jsonl"
        with mbpp_path.open("w", encoding="utf-8") as f:
            for r in res["mbpp_removed"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info = {
            "counts": res["counts"],
            "splits": splits,
            "mbpp_removed_saved": len(res["mbpp_removed"]),
        }
        for extra_k in ("per_type_cap", "bug_types", "exception_types", "top_ruff_rules"):
            if extra_k in res:
                info[extra_k] = res[extra_k]
        summary["tasks"][task] = info

    (out_dir / f"phase2_{mode}_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(cli_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--approved-full-run", action="store_true")
    ap.add_argument("--docker-verified", action="store_true",
                    help="Required alongside --mode full to confirm isolated Docker --network none execution.")
    ap.add_argument("--per-task", type=int, default=100)
    ap.add_argument("--per-type-cap", type=int, default=None)
    ap.add_argument("--out-dir", default="data/phase2_pilot")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(cli_args)

    if args.mode == "full" and not args.approved_full_run:
        sys.exit("Refusing --mode full without --approved-full-run. Review the 100/task pilot first.")
    if args.mode == "full" and not (args.docker_verified and in_docker_container()):
        sys.exit(
            "Refusing --mode full outside Docker (--network none). Run full dataset/debug builds in Docker:\n  "
            + DOCKER_FULL_RUN_CMD
        )
    if args.mode == "pilot" and args.per_task > 200:
        sys.exit("Pilot mode capped at 200 samples per task.")

    t0 = time.perf_counter()
    print("Building MBPP decontamination index (full + sanitized, all splits)...")
    mbpp = MBPPIndex.from_huggingface(ngram_size=10)
    print(f"  Indexed {mbpp.n_entries:,} MBPP entries")

    print(f"\n[1/3] Building write ({args.per_task} samples)...")
    write_res = build_write_dataset(iter_flytech_stream(), mbpp, target_n=args.per_task, seed=args.seed)
    print("  write:", write_res["counts"])

    print(f"\n[2/3] Building debug ({args.per_task} samples with real tracebacks)...")
    debug_res = build_debug_dataset(
        iter_flytech_stream(),
        mbpp,
        target_n=args.per_task,
        per_type_cap=args.per_type_cap,
        seed=args.seed,
    )
    print("  debug:", debug_res["counts"], "bug_types:", debug_res["bug_types"])

    print(f"\n[3/3] Building analyse ({args.per_task} samples grounded in ruff)...")
    analyse_res = build_analyse_dataset(iter_interleaved_analyse_stream(), mbpp, target_n=args.per_task, seed=args.seed)
    print("  analyse:", analyse_res["counts"], "top_rules:", analyse_res["top_ruff_rules"])

    out_dir = pathlib.Path(args.out_dir)
    summary = save_and_report(
        out_dir, args.mode, {"write": write_res, "debug": debug_res, "analyse": analyse_res},
        mbpp.n_entries, time.perf_counter() - t0,
    )
    print("\nManifest saved to", out_dir / f"phase2_{args.mode}_manifest.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
