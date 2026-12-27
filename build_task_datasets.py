#!/usr/bin/env python3
"""
Phase 2: Build write, debug, and analyse task datasets (pilot 100/task first).

Sources:
  - write   : flytech/python-codes-25k (MIT, cleaned valid Python functions, MBPP-removed)
  - debug   : AST-safe runnable scripts from flytech/python-codes-25k + bug_injector.py
              (real captured Python tracebacks via sandbox.run_python_isolated)
  - analyse : Nan-Do/code-search-net-python (Apache-2.0) + flytech/python-codes-25k (MIT),
              short code-quality reviews generated strictly from real `ruff` findings

Safety:
  - Default mode is 'pilot' (100 kept samples per task). Full runs require
    '--mode full --approved-full-run'.
  - Strict MBPP decontamination applied to every task (both prompt & code/answer).
  - Never puts a task label inside the input prompt text.
  - All data outputs go to `data/` (gitignored).
"""
import argparse
import ast
import hashlib
import json
import pathlib
import random
import re
import sys
import time
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional

from bug_injector import inject_and_capture
from prepare_corpus import SPECIAL_TOKENS, MBPPIndex, exact_hash
from sandbox import is_safe_python_snippet, run_ruff_check, sandbox_limits

BOS = "<|bos|>"
EOS = "<|eos|>"

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FORBIDDEN_LABELS_RE = re.compile(
    r"(?:\[(?:write|debug|analyse|analyze)\]|###\s*task\b|\btask\s*:\s*(?:write|debug|analyse|analyze)\b|\bexpert\s+[012]\b)",
    re.IGNORECASE,
)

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


def is_clean_write_candidate(instruction: str, raw_output: str) -> Optional[str]:
    """Return cleaned Python code if valid for `write`, else None."""
    inst = (instruction or "").strip()
    if len(inst) < 15 or len(inst) > 600:
        return None
    if has_special_token(inst) or has_special_token(raw_output or ""):
        return None
    if FORBIDDEN_LABELS_RE.search(inst):
        return None

    code = extract_python_code(raw_output)
    if len(code) < 50 or len(code) > 2500:
        return None
    if "input(" in code:
        return None
    if "def " not in code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    return code


def format_ruff_review(findings: List[dict], max_findings: int = 8) -> str:
    """Turn real `ruff` JSON findings into a concise, accurate, grounded review."""
    if not findings:
        return (
            "No issues found by the checked rules (syntax/flakes, warnings, bugbear, "
            "simplifications, comprehensions, pyupgrade). The code is clean under these static checks."
        )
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
        code = is_clean_write_candidate(inst, row.get("output") or "")
        if code is None:
            counts["drop_filter"] += 1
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
    seed: int = 42,
    timeout: float = 2.0,
) -> dict:
    rng = random.Random(seed + 1)
    seen = set()
    kept, removed_mbpp = [], []
    counts = Counter()
    bug_counts = Counter()
    exc_counts = Counter()

    # Rotate preferred bug types for diverse coverage across the 100-sample pilot.
    bug_rotation = [
        "name_error", "zero_division", "attribute_error", "index_error",
        "key_error", "type_error", "syntax_error", "indentation_error",
    ]

    for row in stream:
        if len(kept) >= target_n:
            break
        counts["seen"] += 1
        code = extract_python_code(row.get("output") or row.get("code") or "")
        if len(code) < 50 or len(code) > 2000 or has_special_token(code):
            counts["drop_filter"] += 1
            continue
        if "input(" in code:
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

        # Prefer under-represented bug type next.
        pref = sorted(bug_rotation, key=lambda b: (bug_counts[b], rng.random()))
        ex = inject_and_capture(
            code, rng=rng, preferred_types=pref, timeout=timeout, no_traceback_prob=0.20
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

    return {
        "items": kept,
        "mbpp_removed": removed_mbpp,
        "counts": dict(counts),
        "bug_types": dict(bug_counts),
        "exception_types": dict(exc_counts),
    }


def build_analyse_dataset(
    stream: Iterable[dict],
    mbpp_index: MBPPIndex,
    *,
    target_n: int,
    seed: int = 42,
    clean_ratio: float = 0.20,
) -> dict:
    rng = random.Random(seed + 2)
    seen = set()
    kept, removed_mbpp = [], []
    counts = Counter()
    rule_counts = Counter()
    max_clean = max(1, int(target_n * clean_ratio))
    n_clean = 0

    for row in stream:
        if len(kept) >= target_n:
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

        findings = run_ruff_check(code)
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
        review = format_ruff_review(findings)
        prompt = rng.choice(ANALYSE_TEMPLATES).format(code=code)
        if FORBIDDEN_LABELS_RE.search(prompt):
            counts["drop_label_leak"] += 1
            continue
        kept.append({
            "source": row.get("source", ""),
            "license": row.get("license", ""),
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
    # Guarantee non-empty val & test on small 100-item pilots when deterministic hashing leaves one empty.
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
        for extra_k in ("bug_types", "exception_types", "top_ruff_rules"):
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
    ap.add_argument("--per-task", type=int, default=100)
    ap.add_argument("--out-dir", default="data/phase2_pilot")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(cli_args)

    if args.mode == "full" and not args.approved_full_run:
        sys.exit("Refusing --mode full without --approved-full-run. Review the 100/task pilot first.")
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
    debug_res = build_debug_dataset(iter_flytech_stream(), mbpp, target_n=args.per_task, seed=args.seed)
    print("  debug:", debug_res["counts"], "bug_types:", debug_res["bug_types"])

    print(f"\n[3/3] Building analyse ({args.per_task} samples grounded in ruff)...")
    analyse_res = build_analyse_dataset(iter_csn_stream(), mbpp, target_n=args.per_task, seed=args.seed)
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
