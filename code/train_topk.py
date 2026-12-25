#!/usr/bin/env python3
"""Top-K soft-target SFT + scalar value on Qwen3.5 chess model."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qtokens as q
from qdata_topk import TopKDataset
from qmodel_topk import ChessQwenTopK, build_base
from qmodel_split import ChessQwenSplit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", default="")
    ap.add_argument("--teacher-labels", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--ce-teacher", action="store_true")
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--zero-features", default="")
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--split-tokens", action="store_true")
    ap.add_argument("--teacher-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed + rank)
    torch.set_float32_matmul_precision("high")

    tok = q.build_tokenizer(a.model)
    maps = q.token_maps(tok)
    if rank == 0:
        print(f"tokenizer={len(tok)} move_vocab={len(maps['move'])}", flush=True)

    base = build_base(a.model, len(tok))
    model = (ChessQwenSplit(base, maps) if a.split_tokens
             else ChessQwenTopK(base, maps)).to(device)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if rank == 0:
            print(f"resumed {a.resume} step={ck.get('step')} "
                  f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if a.zero_features:
        for name in a.zero_features.split(","):
            name = name.strip()
            emb = getattr(model, f"{name}_emb", None)
            if emb is not None:
                emb.weight.data.zero_()
                emb.weight.requires_grad_(False)
                if rank == 0:
                    print(f"zeroed feature {name}", flush=True)
    if world > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True,
                    broadcast_buffers=False)

    ds = TopKDataset(a.train, a.teacher_labels, rows=a.rows)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
    loader = DataLoader(
        ds, batch_size=a.batch, shuffle=(sampler is None), sampler=sampler,
        num_workers=a.workers, pin_memory=True, drop_last=True,
        persistent_workers=(a.workers > 0),
    )
    if rank == 0:
        print(f"rows={len(ds):,} steps/epoch={len(loader):,} world={world} batch={a.batch}", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay,
    )
    total_steps = a.max_steps if a.max_steps else len(loader) * a.epochs
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(total_steps, 1), eta_min=a.lr * 0.1) if a.cosine else None)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        tok.save_pretrained(out)
        base.config.save_pretrained(out)
    log_path = out / "train_log.jsonl"
    step = 0
    t0 = time.time()
    for epoch in range(a.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, v = model(b)
                if a.ce_teacher and "t_ids" in b:
                    ct = b["t_ids"][:, 0].long()
                    ct = torch.where(ct >= 0, ct, b["target"].long())
                    ploss = F.cross_entropy(logits, ct)
                else:
                    ploss = F.cross_entropy(logits, b["target"].long())
                lk = logits.gather(1, b["targets"].long())
                lk = lk.masked_fill(~b["mask"], -1e9)
                qsoft = torch.softmax(b["cps"].float() / a.temp, dim=1) * b["mask"].float()
                qsoft = qsoft / qsoft.sum(1, keepdim=True).clamp_min(1e-9)
                kl = (qsoft * (torch.log(qsoft.clamp_min(1e-9)) -
                               torch.log_softmax(lk, dim=1))).sum(1).mean()
                if "t_ids" in b:
                    t_ids = b["t_ids"].long()
                    tmask = t_ids >= 0
                    lt = logits.gather(1, t_ids.clamp_min(0))
                    lt = lt.masked_fill(~tmask, -1e9)
                    qt = b["t_p"].float() * tmask.float()
                    qt = qt / qt.sum(1, keepdim=True).clamp_min(1e-9)
                    klt = (qt * (torch.log(qt.clamp_min(1e-9)) -
                                 torch.log_softmax(lt, dim=1))).sum(1).mean()
                else:
                    klt = torch.zeros((), device=device)
                vloss = F.mse_loss(v, b["value"].float())
                loss = (a.ce_weight * ploss + a.kl_weight * kl + a.teacher_weight * klt
                        + a.value_weight * vloss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
            if rank == 0 and a.save_every and step % a.save_every == 0:
                state = model.module.state_dict() if world > 1 else model.state_dict()
                torch.save({"model": state, "step": step, "tokenizer_len": len(tok)},
                           out / f"adapter_step{step}.pt")
                print(f"CKPT step={step}", flush=True)
            if rank == 0 and (step % a.log_every == 0 or step == 1):
                rec = {"step": step, "epoch": epoch,
                       "loss": float(loss.detach().cpu()),
                       "policy_loss": float(ploss.detach().cpu()),
                       "kl": float(kl.detach().cpu()),
                       "kl_t": float(klt.detach().cpu()),
                       "value_loss": float(vloss.detach().cpu()),
                       "lr": opt.param_groups[0]["lr"], "elapsed": time.time() - t0}
                print(json.dumps(rec), flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break

    if rank == 0:
        state = model.module.state_dict() if world > 1 else model.state_dict()
        torch.save({"model": state, "tokenizer_len": len(tok)}, out / "adapter.pt")
        meta = {"rows": len(ds), "steps": step, "world": world, "batch": a.batch,
                "model": a.model, "tokenizer_len": len(tok),
                "elapsed": time.time() - t0, "move_vocab": len(maps["move"]),
                "kl_weight": a.kl_weight, "value_weight": a.value_weight,
                "temp": a.temp}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print("SAVED", out, json.dumps(meta), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
