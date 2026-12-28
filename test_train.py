import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

import train as tr
from model import Config, Mark


def _write_tiny_dataset(data_dir: pathlib.Path, vocab_size: int = 128, n_train: int = 4000, n_val: int = 512):
    data_dir.mkdir(parents=True, exist_ok=True)
    # First half tokens in [0, 64), second half tokens in [64, 128) to test uniform whole-file sampling.
    rng = np.random.default_rng(0)
    first = rng.integers(0, vocab_size // 2, size=n_train // 2, dtype=np.uint16)
    second = rng.integers(vocab_size // 2, vocab_size, size=n_train - n_train // 2, dtype=np.uint16)
    np.concatenate([first, second]).tofile(data_dir / "train.bin")
    rng.integers(0, vocab_size, size=n_val, dtype=np.uint16).tofile(data_dir / "val.bin")


def _write_tiny_config(path: pathlib.Path) -> Config:
    cfg = Config(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        max_seq_len=32,
        shared_layers=1,
        expert_layers=2,
        num_experts=3,
    )
    path.write_text(yaml.safe_dump({"model": cfg.__dict__}), encoding="utf-8")
    return cfg


def test_memmap_loader_samples_whole_file(tmp_path):
    _write_tiny_dataset(tmp_path, vocab_size=128, n_train=4000, n_val=256)
    loader = tr.MemmapWindowLoader(str(tmp_path), seq_len=16, vocab_size=128, device="cpu", seed=7)
    assert loader.spot_check_vocab() < 128
    x, y = loader.batch("train", batch_size=64)
    assert x.shape == (64, 16) and y.shape == (64, 16)
    # Uniform across both halves -> some windows strictly in low half (<64) and some in high half (>=64)
    low_windows = int((x < 64).all(dim=1).sum())
    high_windows = int((x >= 64).all(dim=1).sum())
    assert low_windows > 10 and high_windows > 10


def test_stage_pretrain_freezes_unused_experts_and_router():
    cfg = Config(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, ffn_hidden=128,
                 max_seq_len=32, shared_layers=1, expert_layers=2, num_experts=3)
    m = Mark(cfg)
    n_train = tr.configure_stage(m, "pretrain")
    assert n_train == m.active_params() - sum(p.numel() for p in m.router_norm.parameters()) - sum(p.numel() for p in m.router_head.parameters())
    assert all(p.requires_grad for p in m.embed.parameters())
    assert all(p.requires_grad for p in m.shared.parameters())
    assert all(p.requires_grad for p in m.experts[0].parameters())
    assert all(not p.requires_grad for p in m.experts[1].parameters())
    assert all(not p.requires_grad for p in m.experts[2].parameters())
    assert all(not p.requires_grad for p in m.router_norm.parameters())
    assert all(not p.requires_grad for p in m.router_head.parameters())


def test_grad_checkpoint_matches_standard():
    torch.manual_seed(0)
    cfg = Config(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, ffn_hidden=128,
                 max_seq_len=32, shared_layers=1, expert_layers=2, num_experts=3)
    m1 = Mark(cfg)
    m2 = Mark(cfg)
    m2.load_state_dict(m1.state_dict())
    tr.configure_stage(m1, "pretrain")
    tr.configure_stage(m2, "pretrain")
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    l1 = tr.compute_lm_loss(tr.forward_pretrain(m1, x, use_grad_checkpoint=False), y)
    l1.backward()
    l2 = tr.compute_lm_loss(tr.forward_pretrain(m2, x, use_grad_checkpoint=True), y)
    l2.backward()
    assert torch.allclose(l1, l2, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)
        else:
            assert p1.grad is None and p2.grad is None


def test_checkpoint_resume_roundtrip_and_unused_experts_untouched(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "cfg.yaml"
    _write_tiny_dataset(data_dir)
    _write_tiny_config(cfg_path)

    # First run: steps 0..3
    r1 = tr.train([
        "--config", str(cfg_path),
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--seq-len", "16",
        "--micro-batch", "4",
        "--grad-accum", "2",
        "--max-steps", "3",
        "--eval-interval", "2",
        "--eval-iters", "2",
        "--save-interval", "2",
        "--log-interval", "1",
        "--grad-checkpoint",
        "--device", "cpu",
    ])
    assert r1["final_step"] == 3
    ck1 = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    assert "opt" in ck1 and "scaler" in ck1 and "scheduler" in ck1 and "data_rng_state" in ck1
    exp1_before = {k: v.clone() for k, v in ck1["model"].items() if k.startswith("experts.1.")}

    # Resume: steps 3..6
    r2 = tr.train([
        "--config", str(cfg_path),
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--seq-len", "16",
        "--micro-batch", "4",
        "--grad-accum", "2",
        "--max-steps", "6",
        "--eval-interval", "2",
        "--eval-iters", "2",
        "--save-interval", "2",
        "--log-interval", "1",
        "--grad-checkpoint",
        "--resume",
        "--device", "cpu",
    ])
    assert r2["resumed_from_step"] == 3
    assert r2["final_step"] == 6
    assert r2["tokens_seen"] == 6 * 4 * 2 * 16
    assert r2["estimated_hours_1_epoch_100m"] is not None

    ck2 = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    for k, v0 in exp1_before.items():
        assert torch.equal(v0, ck2["model"][k]), f"Unused expert param {k} changed!"

    # smoke_report.json written cleanly
    rep = json.loads((out_dir / "smoke_report.json").read_text(encoding="utf-8"))
    assert rep["final_step"] == 6


def test_max_steps_guard_above_200():
    proc = subprocess.run(
        [sys.executable, "train.py", "--max-steps", "201"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "approved-full-run" in (proc.stdout + proc.stderr)
