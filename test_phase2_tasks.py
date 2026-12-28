import random
import subprocess
import sys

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


def test_ruff_check_isolated_vs_self_contained():
    # Isolated function without imports: F821 ignored when requested, real bugs kept
    isolated_fn = "def foo(x=[]):\n    y = 1\n    return np.array(x)\n"
    assert btd.is_isolated_function(isolated_fn) is True
    iso_codes = {f["code"] for f in sb.run_ruff_check(isolated_fn, ignore="W292,E501,F821")}
    assert "F821" not in iso_codes
    assert "W292" not in iso_codes
    assert {"B006", "F841"}.issubset(iso_codes)

    # Self-contained script with imports: F821 stays ACTIVE
    script = "import os\ndef f(x=[]):\n    y = 1\n    return missing_name + x[0]\n"
    assert btd.is_isolated_function(script) is False
    scr_codes = {f["code"] for f in sb.run_ruff_check(script, ignore="W292,E501")}
    assert {"F401", "B006", "F841", "F821"}.issubset(scr_codes)

    clean = "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert sb.run_ruff_check(clean, ignore="W292,E501,F821") == []


def test_bug_injector_realistic_typos_and_index_key_errors():
    code = (
        "def compute_ratio(items):\n"
        "    total = 0\n"
        "    for v in items:\n"
        "        total += v\n"
        "    return total / len(items)\n"
    )
    ex_name = bi.inject_and_capture(code, rng=random.Random(1), preferred_types=["name_error"], allowed_types={"name_error"})
    assert ex_name is not None and ex_name.exception_type == "NameError"
    assert "_val" not in ex_name.buggy_code

    idx_code = "nums = [10, 20, 30]\nprint(nums[1])\n"
    ex_idx = bi.inject_and_capture(idx_code, rng=random.Random(0), preferred_types=["index_error"], allowed_types={"index_error"})
    assert ex_idx is not None and ex_idx.exception_type == "IndexError"

    key_code = "cfg = {'host': 'localhost', 'port': 8080}\nprint(cfg['host'])\n"
    ex_key = bi.inject_and_capture(key_code, rng=random.Random(0), preferred_types=["key_error"], allowed_types={"key_error"})
    assert ex_key is not None and ex_key.exception_type == "KeyError"
    assert "_missing" not in ex_key.buggy_code

    ex_zero = bi.inject_and_capture(code, rng=random.Random(0), preferred_types=["zero_division"], allowed_types={"zero_division"})
    assert ex_zero is not None and ex_zero.exception_type == "ZeroDivisionError"


def test_write_filter_only_drops_debug_starts():
    fn = "def parse_num(raw):\n    try:\n        return int(raw)\n    except ValueError:\n        return 0\n"
    # Mentions "error" / "bug" -> KEPT
    code_ok, reason_ok = btd.classify_write_candidate("Handle ValueError error cleanly when parsing ints", fn)
    assert code_ok is not None and reason_ok is None
    code_bug, reason_bug = btd.classify_write_candidate("Count bug reports by severity label", fn)
    assert code_bug is not None and reason_bug is None

    # Starts with fix/correct/resolve/debug -> DROPPED
    for bad in ("Fix the bug in this parser", "Correct the UnboundLocalError", "Resolve the RecursionError", "Debug my infinite while loop"):
        _, r = btd.classify_write_candidate(bad, fn)
        assert r == "drop_debug_start"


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


def test_task_builders_full_mode_requires_approval_and_docker():
    proc = subprocess.run(
        [sys.executable, "build_task_datasets.py", "--mode", "full"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "approved-full-run" in (proc.stdout + proc.stderr)

    proc2 = subprocess.run(
        [sys.executable, "build_task_datasets.py", "--mode", "full", "--approved-full-run"],
        capture_output=True, text=True,
        env={**__import__("os").environ, "MARK_IN_DOCKER": "1"},
    )
    assert proc2.returncode != 0
    assert "/.dockerenv" in (proc2.stdout + proc2.stderr) or "Docker" in (proc2.stdout + proc2.stderr)


def test_router_train_240_counts_mix_and_no_leaks():
    records = brp.build_train_records(seed=42)
    assert len(records) == 240
    assert all(r["split"] == "train" for r in records)
    assert all(not brp.FORBIDDEN_LABELS_RE.search(r["prompt"]) for r in records)
    assert all(r["status"] == "reviewed" for r in records)

    s = brp.summarize(records, mbpp_n=0, overlaps=0)["per_task"]
    assert s["write"]["with_code"] == 40 and s["write"]["without_code"] == 40
    assert s["debug"]["with_code"] == 56 and s["debug"]["without_code"] == 24
    assert s["analyse"]["with_code"] == 56 and s["analyse"]["without_code"] == 24
    for t in ("write", "debug", "analyse"):
        assert s[t]["fenced"] > 0 and s[t]["unfenced"] > 0
        assert 24 <= s[t]["with_question_mark"] <= 32, f"{t}: {s[t]['with_question_mark']} outside 30-40%"
