"""Isolated Python execution helper and ruff wrapper for Phase 2 data prep.

Security note:
  - On Windows without Docker, subprocess + AST screening + scrubbed env + `python -I`
    + timeout is a BEST-EFFORT local guard, NOT a hard OS/network kernel sandbox.
  - For running untrusted model-generated code (Phase 4 KD and Phase 6 CLI), use Docker
    with `--network none --read-only --memory 512m --cpus 1 --pids-limit 64`.
"""
import ast
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

BLOCKED_MODULES = frozenset({
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "pathlib",
    "tempfile",
    "glob",
    "pickle",
    "dill",
    "marshal",
    "ctypes",
    "cffi",
    "multiprocessing",
    "threading",
    "concurrent",
    "signal",
    "importlib",
    "builtins",
    "io",
    "webbrowser",
    "ftplib",
    "smtplib",
    "ssl",
    "sqlite3",
    "asyncio",
    "pty",
    "resource",
    "psutil",
    "winreg",
    "msvcrt",
    "fcntl",
    "mmap",
    "codecs",
    "site",
    "pkgutil",
    "inspect",
    "gc",
    "zipfile",
    "tarfile",
    "gzip",
    "bz2",
    "lzma",
    "shlex",
    "code",
    "codeop",
    "runpy",
    "venv",
    "pip",
})

BLOCKED_CALLS = frozenset({
    "open",
    "exec",
    "eval",
    "__import__",
    "input",
    "compile",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "exit",
    "quit",
    "help",
})

BLOCKED_ATTRS = frozenset({
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__class__",
    "__dict__",
    "__import__",
    "system",
    "popen",
})


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    exception_type: Optional[str]


def sandbox_limits() -> dict:
    """Report honestly what this environment enforces and does NOT enforce."""
    is_posix = os.name == "posix"
    return {
        "platform": platform.system(),
        "isolated_python_flag": True,
        "scrubbed_env_tokens_removed": True,
        "temp_workdir": True,
        "timeout_enforced": True,
        "ast_allowlist_screen": True,
        "memory_limit_enforced": is_posix,
        "cpu_limit_enforced": is_posix,
        "network_blocked_by_os": False,
        "drive_isolation_note": (
            "No Google Drive mount in local environment and env vars stripped, "
            "but subprocesses share OS filesystem/network without Docker (--network none)."
        ),
    }


def is_safe_python_snippet(code: str) -> Tuple[bool, str]:
    """Static AST screen before running any dataset snippet in the bug injector."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_MODULES:
                    return False, f"blocked_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BLOCKED_MODULES:
                return False, f"blocked_import:{mod}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return False, f"blocked_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_ATTRS:
                return False, f"blocked_attr:{node.func.attr}"
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
            return False, f"blocked_attr:{node.attr}"
    return True, "ok"


def _scrubbed_env(tmp_dir: str) -> dict:
    """Minimal environment with all tokens, keys, and Drive/cloud creds removed."""
    env = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "TEMP": tmp_dir,
        "TMP": tmp_dir,
        "TMPDIR": tmp_dir,
    }
    if os.name == "nt":
        # Minimal OS vars required for CPython DLL initialization on Windows.
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
        env["PATH"] = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32")
    else:
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
    return env


def _make_preexec(memory_mb: int, cpu_seconds: int):
    if os.name != "posix":
        return None
    import resource

    def _limit():
        mem_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))

    return _limit


def extract_exception_type(stderr: str) -> Optional[str]:
    """Pull final exception class name (e.g. ZeroDivisionError) from a Python traceback."""
    for line in reversed(stderr.strip().splitlines()):
        s = line.strip()
        if not s:
            continue
        head = s.split(":", 1)[0].strip()
        if head.endswith(("Error", "Exception")) and head.isidentifier():
            return head
    return None


def scrub_paths(text: str, tmp_dir: str, replacement: str = "script.py") -> str:
    """Remove temporary directory paths so tracebacks look clean and leak no usernames."""
    if not text:
        return ""
    out = text.replace(str(pathlib.Path(tmp_dir) / "script.py"), replacement)
    out = out.replace(tmp_dir, "<workdir>")
    out = out.replace(tmp_dir.replace("\\", "/"), "<workdir>")
    return out


def run_python_isolated(
    code: str,
    *,
    timeout: float = 2.0,
    memory_mb: int = 256,
    max_output_chars: int = 4000,
    check_ast_safe: bool = True,
) -> RunResult:
    """Run Python code in a temp dir with `-I`, scrubbed env, timeout, and POSIX rlimits."""
    if check_ast_safe:
        safe, reason = is_safe_python_snippet(code)
        if not safe:
            return RunResult(
                returncode=-2,
                stdout="",
                stderr=f"Blocked by static safety screen: {reason}",
                timed_out=False,
                exception_type="SafetyScreenBlocked",
            )

    with tempfile.TemporaryDirectory(prefix="mark_sandbox_") as tmp_dir:
        script_path = pathlib.Path(tmp_dir) / "script.py"
        script_path.write_text(code, encoding="utf-8")
        env = _scrubbed_env(tmp_dir)
        preexec = _make_preexec(memory_mb, max(1, int(timeout) + 1))
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                preexec_fn=preexec,
            )
            stdout = scrub_paths(proc.stdout[:max_output_chars], tmp_dir)
            stderr = scrub_paths(proc.stderr[:max_output_chars], tmp_dir)
            return RunResult(
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                exception_type=extract_exception_type(stderr) if proc.returncode != 0 else None,
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return RunResult(
                returncode=-1,
                stdout=scrub_paths(out[:max_output_chars], tmp_dir),
                stderr=scrub_paths(err[:max_output_chars], tmp_dir) + f"\nTimeoutError: exceeded {timeout}s",
                timed_out=True,
                exception_type="TimeoutError",
            )


def _find_ruff_bin() -> Optional[str]:
    found = shutil.which("ruff")
    if found:
        return found
    try:
        import ruff  # noqa: PLC0415
        if hasattr(ruff, "find_ruff_bin"):
            return ruff.find_ruff_bin()
    except Exception:
        pass
    return None


def run_ruff_check(
    code: str,
    *,
    select: str = "E,F,W,B,SIM,C4,UP",
    ignore: str = "W292,E501",
    timeout: float = 5.0,
) -> List[dict]:
    """Run ruff over Python source via stdin and return structured findings."""
    ruff_bin = _find_ruff_bin()
    if not ruff_bin:
        raise RuntimeError("ruff executable not found. Install with: pip install ruff")
    # Ensure a trailing newline so stripped snippets never trigger spurious W292.
    source = code.rstrip("\r\n") + "\n"
    cmd = [
        ruff_bin, "check",
        "--output-format=json",
        "--select", select,
        "--no-cache",
        "--stdin-filename=snippet.py",
    ]
    if ignore:
        cmd.extend(["--ignore", ignore])
    cmd.append("-")
    with tempfile.TemporaryDirectory(prefix="mark_ruff_") as tmp_dir:
        env = _scrubbed_env(tmp_dir)
        proc = subprocess.run(
            cmd,
            input=source,
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"ruff failed (exit {proc.returncode}): {proc.stderr[:300]}")
        raw = proc.stdout.strip()
        if not raw:
            return []
        try:
            items = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"ruff returned invalid JSON: {exc}") from exc
        findings = []
        for item in items:
            loc = item.get("location") or {}
            fix = item.get("fix") or {}
            findings.append({
                "code": item.get("code", ""),
                "name": item.get("name", ""),
                "row": loc.get("row", 0),
                "col": loc.get("column", 0),
                "message": item.get("message", ""),
                "fix_hint": fix.get("message", ""),
            })
        return findings
