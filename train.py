#!/usr/bin/env python3
"""
Phase 3: Pretraining loop for Mark Design A (Stage 1: shared layer + expert 0, i.e. 1+8).

Features:
  - Memmap uint16 train.bin / val.bin with uniform random windows across the ENTIRE file
    (required because .bin files are written source by source).
  - Freezes unused experts (1..N-1) and router during 1+8 pretraining to save Colab T4 VRAM.
  - AdamW (weight decay on matrices only), linear warmup + cosine decay.
  - FP16 mixed precision + GradScaler on CUDA (T4 SM 7.5), FP32 on CPU.
  - Gradient accumulation, gradient checkpointing, gradient clipping, NaN/Inf abort guard.
  - Atomic resumable checkpoints (model, opt, scaler, scheduler, step, best_val,
    tokens_seen, data RNG state, torch RNG state).
  - Safety gate: refuses --max-steps > 200 unless --approved-full-run is passed.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from model import Config, Mark

FULL_CORPUS_TOKENS = 100_000_801


def configure_stage(model: Mark, stage: str = "pretrain") -> int:
    """
    Freeze/unfreeze parameters for the given training stage.
    Returns count of trainable parameters.
    """
    for p in model.parameters():
        p.requires_grad = False

    if stage == "pretrain":
        # Train embedding (tied output head), shared layer(s), expert 0, and final RMSNorm.
        # Keep experts[1:] and router frozen so AdamW allocates zero optimizer states for them.
        for mod in (model.embed, model.shared, model.norm):
            for p in mod.parameters():
                p.requires_grad = True
        if len(model.experts) > 0:
            for p in model.experts[0].parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"Unsupported stage '{stage}'. Phase 3 implements stage='pretrain' (1+8) only.")

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def forward_pretrain(
    model: Mark,
    ids: torch.Tensor,
    *,
    use_grad_checkpoint: bool = False,
) -> torch.Tensor:
    """
    Exact forward pass for Stage 1 (shared + expert 0), matching Mark.forward(ids, None, None),
    with optional activation gradient checkpointing (without modifying model.py).
    """
    if not use_grad_checkpoint:
        logits, _ = model(ids, prompt_end=None, task=None)
        return logits

    _, T = ids.shape
    assert T <= model.c.max_seq_len, f"sequence length {T} > max_seq_len {model.c.max_seq_len}"
    cos, sin = model.cos[:T], model.sin[:T]
    x = model.embed(ids)
    for blk in model.shared:
        x = grad_ckpt(blk, x, cos, sin, use_reentrant=False)
    if len(model.experts) > 0:
        for blk in model.experts[0]:
            x = grad_ckpt(blk, x, cos, sin, use_reentrant=False)
    return F.linear(model.norm(x), model.embed.weight)


def compute_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-100)


class MemmapWindowLoader:
    """
    Reads uint16 .bin files via np.memmap and draws uniform random windows across the
    ENTIRE file using an isolated torch.Generator whose state is checkpointed for exact resume.
    """

    def __init__(
        self,
        data_dir: str,
        seq_len: int,
        vocab_size: int,
        device: str,
        seed: int = 1337,
        dtype=np.uint16,
    ):
        self.data_dir = pathlib.Path(data_dir)
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.device = device
        self.dtype = np.dtype(dtype)
        self.paths = {
            "train": self.data_dir / "train.bin",
            "val": self.data_dir / "val.bin",
        }
        self.lengths: Dict[str, int] = {}
        self.memmaps: Dict[str, np.memmap] = {}
        for split, p in self.paths.items():
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}. Check --data-dir.")
            mm = np.memmap(p, dtype=self.dtype, mode="r")
            if len(mm) <= seq_len + 1:
                raise ValueError(f"{p} has only {len(mm)} tokens, need > seq_len+1 ({seq_len + 1})")
            self.memmaps[split] = mm
            self.lengths[split] = len(mm)

        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(seed)

    def spot_check_vocab(self, samples: int = 4096) -> int:
        max_id = 0
        for split, mm in self.memmaps.items():
            n = len(mm)
            step = max(1, n // samples)
            max_id = max(max_id, int(mm[::step].max()))
            if max_id >= self.vocab_size:
                raise ValueError(f"{split}.bin contains token id {max_id} >= vocab_size {self.vocab_size}")
        return max_id

    def get_state(self) -> torch.Tensor:
        return self.gen.get_state()

    def set_state(self, state: torch.Tensor) -> None:
        self.gen.set_state(state.cpu())

    def batch(self, split: str, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        mm = self.memmaps[split]
        hi = self.lengths[split] - self.seq_len - 1
        starts = torch.randint(0, hi, (batch_size,), generator=self.gen).tolist()
        x = torch.stack([torch.from_numpy(mm[i : i + self.seq_len].astype(np.int64)) for i in starts])
        y = torch.stack([torch.from_numpy(mm[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in starts])
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x, y


def lr_at(step: int, lr: float, min_lr_ratio: float, warmup: int, schedule_steps: int) -> float:
    min_lr = lr * min_lr_ratio
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    if step >= schedule_steps:
        return min_lr
    ratio = (step - warmup) / max(1, schedule_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


def save_checkpoint(
    path: pathlib.Path,
    *,
    model: Mark,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler_state: dict,
    step: int,
    best_val: float,
    tokens_seen: int,
    cfg: Config,
    stage: str,
    loader: MemmapWindowLoader,
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler_state,
        "step": step,
        "best_val": best_val,
        "tokens_seen": tokens_seen,
        "stage": stage,
        "config": cfg.__dict__,
        "data_rng_state": loader.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_optimizer(model: Mark, lr: float, weight_decay: float, device: str) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    try:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def _make_scaler(use_fp16: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_fp16)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=use_fp16)


def parse_args(cli_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stage", choices=("pretrain",), default="pretrain")
    ap.add_argument("--data-dir", default="data/full_100m")
    ap.add_argument("--out-dir", default="checkpoints/pretrain_1p8_smoke")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--schedule-steps", type=int, default=None,
                    help="Cosine schedule horizon (defaults to max-steps).")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-iters", type=int, default=10)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--time-budget-hours", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--approved-full-run", action="store_true",
                    help="Required safety flag for --max-steps > 200.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args(cli_args)


def train(cli_args=None) -> dict:
    args = parse_args(cli_args)
    if args.max_steps > 200 and not args.approved_full_run:
        sys.exit(
            f"Refusing --max-steps {args.max_steps} (> 200 smoke test limit) without --approved-full-run."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    use_fp16 = device == "cuda"
    if use_fp16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        autocast = lambda: torch.autocast("cuda", dtype=torch.float16)
        torch.cuda.reset_peak_memory_stats()
    else:
        autocast = contextlib.nullcontext
    scaler = _make_scaler(use_fp16)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"
    best_path = out_dir / "best.pt"
    log_path = out_dir / "log.csv"

    ckpt = None
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt.get("stage") == args.stage, f"Checkpoint stage {ckpt.get('stage')} != {args.stage}"
        cfg = Config(**ckpt["config"])
        print(f"Resuming from {ckpt_path} at step {ckpt['step']} (tokens_seen={ckpt['tokens_seen']:,})")
    else:
        if args.resume:
            print(f"No checkpoint found at {ckpt_path}; starting fresh.")
        cfg = Config.load(args.config)

    assert args.seq_len <= cfg.max_seq_len, f"seq_len {args.seq_len} > max_seq_len {cfg.max_seq_len}"

    model = Mark(cfg).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    trainable_params = configure_stage(model, args.stage)
    total_params = model.num_params()
    active_params = model.active_params()
    print(
        f"Device={device} | precision={'fp16+GradScaler' if use_fp16 else 'fp32'} | "
        f"grad_checkpoint={args.grad_checkpoint}"
    )
    print(
        f"Params: total={total_params:,} | active={active_params:,} | trainable({args.stage})={trainable_params:,}"
    )

    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, device=device)
    loader = MemmapWindowLoader(
        args.data_dir, seq_len=args.seq_len, vocab_size=cfg.vocab_size, device=device, seed=args.seed
    )
    max_id = loader.spot_check_vocab()
    print(
        f"Data: train={loader.lengths['train']:,} tok | val={loader.lengths['val']:,} tok | "
        f"spot-checked max_id={max_id} (< {cfg.vocab_size})"
    )

    schedule_steps = args.schedule_steps if args.schedule_steps is not None else args.max_steps
    step = 0
    best_val = float("inf")
    tokens_seen = 0
    resumed_from_step = None

    if ckpt is not None:
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        best_val = float(ckpt["best_val"])
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        resumed_from_step = step
        if "data_rng_state" in ckpt:
            loader.set_state(ckpt["data_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device == "cuda" and "cuda_rng_state" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
        del ckpt

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    print(
        f"Schedule: seq_len={args.seq_len}, micro_batch={args.micro_batch}, grad_accum={args.grad_accum} "
        f"-> {tokens_per_step:,} tok/step | max_steps={args.max_steps}"
    )

    @torch.no_grad()
    def estimate_loss() -> Dict[str, float]:
        model.eval()
        out: Dict[str, float] = {}
        # Preserve training data RNG state so eval never perturbs training sampling order.
        saved_state = loader.get_state()
        eval_gen = torch.Generator(device="cpu").manual_seed(args.seed + 999)
        loader.gen = eval_gen
        try:
            for split in ("train", "val"):
                vals = []
                for _ in range(args.eval_iters):
                    x, y = loader.batch(split, args.micro_batch)
                    with autocast():
                        logits = forward_pretrain(model, x, use_grad_checkpoint=False)
                        loss = compute_lm_loss(logits, y)
                    vals.append(loss.item())
                out[split] = sum(vals) / len(vals)
        finally:
            loader.gen = torch.Generator(device="cpu")
            loader.set_state(saved_state)
            model.train()
        return out

    new_log = not log_path.exists()
    log_f = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen", "elapsed_s"])

    start_step = step
    initial_loss: Optional[float] = None
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None
    loss_history: List[dict] = []

    t_wall = time.perf_counter()
    train_step_time_s = 0.0
    train_tokens_timed = 0
    lr_now = lr_at(step, args.lr, args.min_lr_ratio, args.warmup, schedule_steps)

    def _sched_state(cur_lr: float) -> dict:
        return {
            "lr": args.lr,
            "min_lr_ratio": args.min_lr_ratio,
            "warmup": args.warmup,
            "schedule_steps": schedule_steps,
            "last_lr": cur_lr,
        }

    model.train()
    try:
        while step < args.max_steps:
            lr_now = lr_at(step, args.lr, args.min_lr_ratio, args.warmup, schedule_steps)
            for group in opt.param_groups:
                group["lr"] = lr_now

            if step % args.eval_interval == 0 and not (step == start_step and start_step > 0):
                losses = estimate_loss()
                if initial_loss is None:
                    initial_loss = losses["val"]
                last_train_loss = losses["train"]
                last_val_loss = losses["val"]
                print(
                    f"== step {step:6d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                    f"(ppl {math.exp(min(losses['val'], 20)):.1f}) | lr {lr_now:.2e}"
                )
                writer.writerow([
                    step, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                    f"{lr_now:.2e}", tokens_seen, f"{time.perf_counter() - t_wall:.2f}",
                ])
                log_f.flush()
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": cfg.__dict__,
                            "stage": args.stage,
                            "step": step,
                            "val_loss": best_val,
                            "tokens_seen": tokens_seen,
                        },
                        best_path,
                    )

            t_step0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            for _ in range(args.grad_accum):
                x, y = loader.batch("train", args.micro_batch)
                with autocast():
                    logits = forward_pretrain(model, x, use_grad_checkpoint=args.grad_checkpoint)
                    loss = compute_lm_loss(logits, y) / args.grad_accum
                loss_acc += loss.detach()
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip
            )
            scaler.step(opt)
            scaler.update()

            lv = float(loss_acc.item())
            if not math.isfinite(lv):
                print(f"Non-finite loss ({lv}) at step {step + 1}. Stopping without overwriting checkpoint.")
                log_f.close()
                sys.exit(1)

            step += 1
            tokens_seen += tokens_per_step
            dt = time.perf_counter() - t_step0
            train_step_time_s += dt
            train_tokens_timed += tokens_per_step
            last_train_loss = lv
            if step == 1 or step % args.log_interval == 0 or step == args.max_steps:
                tps = train_tokens_timed / max(train_step_time_s, 1e-9)
                loss_history.append({"step": step, "loss": round(lv, 4), "lr": round(lr_now, 8), "tok_per_s": round(tps, 1)})
                print(
                    f"step {step:6d} | loss {lv:.4f} | lr {lr_now:.2e} | gnorm {float(gnorm):.2f} | "
                    f"{tps:,.0f} tok/s"
                )

            if args.save_interval > 0 and step % args.save_interval == 0 and step < args.max_steps:
                save_checkpoint(
                    ckpt_path,
                    model=model, opt=opt, scaler=scaler,
                    scheduler_state=_sched_state(lr_now),
                    step=step, best_val=best_val, tokens_seen=tokens_seen,
                    cfg=cfg, stage=args.stage, loader=loader,
                )

            if args.time_budget_hours and (time.perf_counter() - t_wall) >= args.time_budget_hours * 3600:
                save_checkpoint(
                    ckpt_path,
                    model=model, opt=opt, scaler=scaler,
                    scheduler_state=_sched_state(lr_now),
                    step=step, best_val=best_val, tokens_seen=tokens_seen,
                    cfg=cfg, stage=args.stage, loader=loader,
                )
                print(f"Time budget reached at step {step}. Saved checkpoint to {ckpt_path}.")
                break
    except KeyboardInterrupt:
        save_checkpoint(
            ckpt_path,
            model=model, opt=opt, scaler=scaler,
            scheduler_state=_sched_state(lr_now),
            step=step, best_val=best_val, tokens_seen=tokens_seen,
            cfg=cfg, stage=args.stage, loader=loader,
        )
        print(f"Interrupted. Saved checkpoint at step {step} to {ckpt_path}.")
        log_f.close()
        return {"step": step, "interrupted": True, "ckpt_path": str(ckpt_path)}

    final_losses = estimate_loss()
    last_val_loss = final_losses["val"]
    if final_losses["val"] < best_val:
        best_val = final_losses["val"]
        torch.save(
            {
                "model": model.state_dict(),
                "config": cfg.__dict__,
                "stage": args.stage,
                "step": step,
                "val_loss": best_val,
                "tokens_seen": tokens_seen,
            },
            best_path,
        )
    save_checkpoint(
        ckpt_path,
        model=model, opt=opt, scaler=scaler,
        scheduler_state=_sched_state(lr_now),
        step=step, best_val=best_val, tokens_seen=tokens_seen,
        cfg=cfg, stage=args.stage, loader=loader,
    )
    writer.writerow([
        step, f"{final_losses['train']:.4f}", f"{final_losses['val']:.4f}",
        f"{lr_now:.2e}", tokens_seen, f"{time.perf_counter() - t_wall:.2f}",
    ])
    log_f.close()

    tokens_per_sec = train_tokens_timed / max(train_step_time_s, 1e-9)
    est_hours_100m = (FULL_CORPUS_TOKENS / tokens_per_sec / 3600.0) if tokens_per_sec > 0 else None
    est_hours_300m = (3 * FULL_CORPUS_TOKENS / tokens_per_sec / 3600.0) if tokens_per_sec > 0 else None
    peak_alloc_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else None
    peak_res_gb = (torch.cuda.max_memory_reserved() / 1e9) if device == "cuda" else None

    report = {
        "stage": args.stage,
        "device": device,
        "precision": "fp16+GradScaler" if use_fp16 else "fp32",
        "grad_checkpoint": args.grad_checkpoint,
        "config": cfg.__dict__,
        "total_params": total_params,
        "active_params": active_params,
        "trainable_params": trainable_params,
        "seq_len": args.seq_len,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "tokens_per_step": tokens_per_step,
        "resumed_from_step": resumed_from_step,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "expected_init_loss_ln_vocab": round(math.log(cfg.vocab_size), 4),
        "initial_val_loss": round(initial_loss, 4) if initial_loss is not None else None,
        "final_train_loss": round(final_losses["train"], 4),
        "final_val_loss": round(last_val_loss, 4),
        "best_val_loss": round(best_val, 4),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "peak_gpu_mem_allocated_gb": round(peak_alloc_gb, 3) if peak_alloc_gb is not None else None,
        "peak_gpu_mem_reserved_gb": round(peak_res_gb, 3) if peak_res_gb is not None else None,
        "estimated_hours_1_epoch_100m": round(est_hours_100m, 2) if est_hours_100m is not None else None,
        "estimated_hours_3_epochs_300m": round(est_hours_300m, 2) if est_hours_300m is not None else None,
        "wall_seconds": round(time.perf_counter() - t_wall, 2),
        "loss_history": loss_history,
        "ckpt_path": str(ckpt_path),
        "best_path": str(best_path),
    }
    report_name = "smoke_report.json" if args.max_steps <= 200 else "train_report.json"
    (out_dir / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    train()
