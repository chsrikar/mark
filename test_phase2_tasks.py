import json
import os
import random
import subprocess
import sys

import pytest

import bug_injector as bi
import build_router_prompts as brp
import build_task_datasets as btd
import sandbox as sb
from prepare_corpus import MBPPIndex


def test_sandbox_ast_screen_blocks_dangerous_code():
    assert sb.is_safe_python_snippet("import math\nprint(math.sqrt(9))")[0] is True
    assert sb.is_safe_python_snippet("import os\nos.listdir('.')")[0] is False
    assert sb.is_safe_python_snippet("import socket\n")[0] is False
    assert sb.is_safe_python_snippet("open('secret.txt').read()")[0] is False
    assert sb.is_safe_python_snippet("eval('1+1')")[0] is False
    assert sb.is_safe_python_snippet("().__class__.__bases__")[0] is False


def test_sandbox_scrubs_env_and_enforces_timeout(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_leak")
    res = sb.run_python_isolated(
        "import os\nprint(os.environ.get('HF_TOKEN', 'MISSING'))\n",
        check_ast_safe=False,
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "MISSING"

    timed = sb.run_python_isolated("while True:\n    pass\n", timeout=0.5)
    assert timed.timed_out is True
    assert timed.exception_type == "TimeoutError"


def test_ruff_check_detects_findings_and_clean():
    smelly = "import os\ndef f(x=[]):\n    y = 1\n    return x\n"
    findings = sb.run_ruff_check(smelly)
    codes = {f["code"] for f in findings}
    assert {"F401", "B006", "F841"}.issubset(codes)

    clean = "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert sb.run_ruff_check(clean) == []


def test_bug_injector_captures_real_traceback():
    code = (
        "def compute_ratio(items):\n"
        "    total = 0\n"
        "    for v in items:\n"
        "        total += v\n"
        "    return total / len(items)\n"
    )
    ex = bi.inject_and_capture(code, rng=random.Random(0), preferred_types=["zero_division"])
    assert ex is not None
    assert ex.bug_type == "zero_division"
    assert ex.exception_type == "ZeroDivisionError"
    assert "ZeroDivisionError" in ex.traceback
    assert "mark_sandbox_" not in ex.traceback

    ex_syn = bi.inject_and_capture(code, rng=random.Random(0), preferred_types=["syntax_error"])
    assert ex_syn is not None
    assert ex_syn.exception_type in ("SyntaxError", "IndentationError")


def test_task_builders_apply_mbpp_and_format():
    mbpp = MBPPIndex(ngram_size=10)
    leak_fn = (
        "def unique_alpha_beta_gamma(first_items, second_items, third_items):\n"
        "    combined_result = []\n"
        "    for element in first_items:\n"
        "        if element in second_items and element not in third_items:\n"
        "            combined_result.append(element)\n"
        "    return combined_result\n"
    )
    mbpp.add(task_id=7, config="full", split="test", prompt="Unique alpha beta gamma filter.", code=leak_fn)

    clean_fn = (
        "def double_positive_numbers(nums):\n"
        "    out = []\n"
        "    for n in nums:\n"
        "        if n > 0:\n"
        "            out.append(n * 2)\n"
        "    return out\n"
    )
    stream_w = [
        {"source": "t", "license": "mit", "instruction": "Filter unique alpha beta gamma items.", "input": "", "output": leak_fn},
        {"source": "t", "license": "mit", "instruction": "Write a function to double positive numbers in a list.", "input": "", "output": f"```python\n{clean_fn}\n```"},
    ]
    wr = btd.build_write_dataset(stream_w, mbpp, target_n=10)
    assert wr["counts"]["kept"] == 1
    assert wr["counts"]["drop_mbpp"] == 1
    assert wr["items"][0]["formatted"].startswith("<|bos|>### Request\n")
    assert wr["items"][0]["formatted"].endswith("<|eos|>")

    stream_a = [
        {"source": "t", "license": "apache-2.0", "code": leak_fn},
        {"source": "t", "license": "apache-2.0", "code": "import sys\ndef keep_even(nums):\n    unused = 123\n    return [n for n in nums if n % 2 == 0]\n"},
    ]
    ar = btd.build_analyse_dataset(stream_a, mbpp, target_n=10)
    assert ar["counts"]["kept"] == 1
    assert ar["counts"]["drop_mbpp"] == 1
    assert "F401" in ar["items"][0]["answer"] and "F841" in ar["items"][0]["answer"]


def test_task_builders_full_mode_requires_approval():
    proc = subprocess.run(
        [sys.executable, "build_task_datasets.py", "--mode", "full"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "approved-full-run" in (proc.stdout + proc.stderr)


def test_router_prompts_counts_splits_and_no_leaks():
    records, held_out = brp.build_records(seed=42)
    assert len(records) == 300
    assert len(held_out) == 60
    for task in ("write", "debug", "analyse"):
        assert sum(1 for r in records if r["task"] == task) == 100
        assert sum(1 for r in held_out if r["task"] == task) == 20
    assert sum(1 for r in records if r["task"] == "debug" and r["has_traceback"] is False) == 35
    assert sum(1 for r in held_out if r["task"] == "debug" and r["has_traceback"] is False) == 7
    assert all(not brp.FORBIDDEN_LABELS_RE.search(r["prompt"]) for r in records)
    assert all(r["status"] == "pending_user_review" for r in records)
