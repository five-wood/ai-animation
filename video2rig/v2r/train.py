"""Teach DINOv2 one new job: find every joint of this one monster."""
import os
import json
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets, decode, backbone_patch


def dense_loss(dn, coord, mask, fast=None):
    """dn (B,5,h,w): xyz, foreground logit, log-scale.  coord (B,3,h,w) rest-pose surface coordinates (-1..1),
    mask (B,h,w) creature pixels.  Foreground: BCE on every cell.  Coordinates: Laplace negative log-likelihood
    with the predicted per-pixel scale (the reader learns where it is unsure, e.g. motion blur), creature cells
    only; pictures rendered with motion blur (fast) count half.  Returns (fg, coord) losses and the median
    coordinate error (body-box units) for logging."""
    xyz, fg, ls = dn[:, :3], dn[:, 3], dn[:, 4].clamp(-6, 3)
    l_fg = F.binary_cross_entropy_with_logits(fg, mask)
    w = mask if fast is None else mask * (1 - 0.5 * fast[:, None, None])
    err = (xyz - coord).abs().sum(1)
    nll = err * torch.exp(-ls) + ls
    l_c = (nll * w).sum() / w.sum().clamp(min=1)
    med = err[mask > 0].median() if (mask > 0).any() else err.new_zeros(())
    return l_fg, l_c, med


class SpikeGuard:
    """Skip optimiser steps whose gradient norm is far above normal.

    A gradient many times larger than the recent ones is almost never a real signal for this task: on the
    training server it came from corrupted GPU memory (work/dinov3/重训变好原因分析_20261114.md).  Clipping
    alone keeps the size in check but still applies a wrong DIRECTION, so such steps are skipped instead.
    The reference is the median of the last `window` accepted (not skipped) norms; during the first `warmup`
    steps everything is accepted (the scale settles).  Non-finite norms are always skipped."""

    def __init__(self, factor=20.0, window=200, warmup=100):
        self.factor, self.window, self.warmup = float(factor), int(window), int(warmup)
        self.hist, self.seen = [], 0
        self.skipped, self.skipped_epoch, self.norms_epoch, self.events = 0, 0, [], []

    def ref(self):
        return float(np.median(self.hist)) if self.hist else None

    def check(self, norm, step):
        """True = apply this step."""
        self.seen += 1
        finite = math.isfinite(norm)
        if finite:
            self.norms_epoch.append(norm)
        ref = self.ref()
        bad = (not finite) or (self.factor > 0 and self.seen > self.warmup and ref and norm > self.factor * ref)
        if bad:
            self.skipped += 1
            self.skipped_epoch += 1
            if len(self.events) < 200:
                self.events.append({"step": step, "norm": norm if finite else None, "ref": ref})
            return False
        self.hist.append(norm)
        if len(self.hist) > self.window:
            self.hist.pop(0)
        return True

    def epoch_summary(self):
        n = np.array(self.norms_epoch) if self.norms_epoch else np.zeros(1)
        out = {"grad_norm_median": float(np.median(n)), "grad_norm_p99": float(np.percentile(n, 99)),
               "grad_norm_max": float(n.max()), "skipped_steps": self.skipped_epoch,
               "skipped_steps_total": self.skipped}
        self.skipped_epoch, self.norms_epoch = 0, []
        return out


def train(project, epochs=40, batch=32, lr=3e-4, backbone="vit_base_patch14_dinov2.lvd142m", img=448,
          workers=12, sigma=2.0, device="cuda", steps=None, hidden_empty=False, smear_frac=0.0, dense=0.0,
          dense_from=None, grad_ckpt=True, spike_factor=20.0):
    """steps: total optimiser steps (overrides epochs; the run ends after exactly that many).
    hidden_empty: keypoints hidden by the body in a view (vis = 0 in the labels) get an EMPTY target
    heatmap instead of a peak, so the reader learns to report low confidence there rather than a
    confident guess; depth is still trained at their true place.  smear_frac: share of training pictures
    with a limb smeared into a see-through streak (data.smear_segment).  dense > 0: also train the dense
    correspondence head (labels from v2r.dense_labels) with this loss weight.
    dense_from: path of a trained keypoint reader (best.pt).  Two-step training: the reader is loaded and
    everything it has (backbone, keypoint and depth heads) is FROZEN; only a new dense head is trained, so the
    keypoints read exactly as before.  Implies dense > 0.
    grad_ckpt: gradient checkpointing of the backbone blocks, ON by default (same results; peak GPU memory at
    batch 32 about 18.3 -> 6.9 GiB, about 10-20% slower).  False keeps all activations (old behaviour).
    No effect with dense_from (the backbone is frozen there).
    spike_factor: skip an optimiser step whose gradient norm (before clipping) is above this many times the
    median of the recent steps, or not finite (SpikeGuard; counted in train_log.jsonl).  0 = never skip.
    Defaults keep the old behaviour apart from the spike guard and gradient checkpointing."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if dense_from and dense <= 0:
        dense = 1.0
    use_dense = dense > 0
    base = None
    if dense_from:
        base = torch.load(dense_from, map_location="cpu", weights_only=False)
        backbone = base["backbone"]
    patch = backbone_patch(backbone)
    tr = PoseViews(project, "train", target_w=img, smear_frac=smear_frac, dense=use_dense, patch=patch)
    va = PoseViews(project, "val", target_w=img, dense=use_dense, patch=patch)
    K = tr.K
    print(f"[v2r] train items={len(tr)} val items={len(va)} K={K} net={tr.W}x{tr.H} heat={tr.hw}x{tr.hh}"
          f" backbone={backbone} (patch {patch}, {tr.W // patch}x{tr.H // patch} tokens)"
          + (f" dense head weight {dense}" if use_dense else ""))
    if base is not None:
        if base["K"] != K or list(base["net_wh"]) != [tr.W, tr.H] or base.get("dense"):
            raise ValueError("dense_from must be a keypoint-only reader of this project (same keypoints and size)")
    model = JointReader(K, n_views=len(tr.views), backbone=backbone, img_size=(tr.H, tr.W), dense=use_dense,
                        pretrained=base is None, dense_decoder=base is not None).to(device)
    model.grad_ckpt = bool(grad_ckpt)
    if grad_ckpt:
        print("[v2r] gradient checkpointing on (backbone blocks)" + (" - no effect, backbone frozen" if dense_from else ""))
    else:
        print("[v2r] gradient checkpointing OFF (--no-grad-ckpt): about 18 GiB peak GPU memory at batch 32")
    DENSE_PARTS = ("dn.", "dproj.", "dup1.", "dup2.")
    if base is not None:
        missing, unexpected = model.load_state_dict(base["model"], strict=False)
        if unexpected or any(not k.startswith(DENSE_PARTS) for k in missing):
            raise ValueError(f"reader mismatch: missing {missing} unexpected {unexpected}")
        # the dense decoder starts as a copy of the trained keypoint decoder (good features for this creature)
        model.dproj.load_state_dict(model.proj.state_dict())
        model.dup1.load_state_dict(model.up1.state_dict())
        model.dup2.load_state_dict(model.up2.state_dict())
        train_p = [p for n, p in model.named_parameters() if n.startswith(DENSE_PARTS)]
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(DENSE_PARTS)
        hidden_empty = bool(base.get("hidden_empty", hidden_empty))
        print(f"[v2r] two-step: keypoint reader {dense_from} frozen (epoch {base.get('epoch')}), training the dense "
              f"decoder + head only ({sum(p.numel() for p in train_p)} parameters)")
        opt = torch.optim.AdamW(train_p, lr=lr, weight_decay=0.03)
    else:
        bb_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        opt = torch.optim.AdamW([{"params": bb_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}],
                                weight_decay=0.03)
    per_epoch = math.ceil(len(tr) / batch)
    if steps:
        epochs = math.ceil(int(steps) / max(per_epoch - 1, 1))  # drop_last: per_epoch - 1 full batches at least
    steps = int(steps) if steps else epochs * per_epoch
    print(f"[v2r] {steps} optimiser steps ({epochs} epochs max), hidden_empty={hidden_empty}, smear={smear_frac}")
    warm = min(500, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.cuda.amp.GradScaler()
    ckpt_dir = os.path.join(project, "model")
    os.makedirs(ckpt_dir, exist_ok=True)
    stride_x, stride_y = tr.W / tr.hw, tr.H / tr.hh
    log = open(os.path.join(ckpt_dir, "train_log.jsonl"), "a")
    best = 1e9
    t0 = time.time()
    step = 0
    guard = SpikeGuard(factor=spike_factor)
    print(f"[v2r] gradient spike guard: skip steps above {spike_factor:g}x the recent median gradient norm"
          if spike_factor > 0 else "[v2r] gradient spike guard off (only non-finite gradients are skipped)")
    for ep in range(epochs):
        tr.epoch = ep
        dl = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                        pin_memory=True, persistent_workers=False)
        model.train()
        if base is not None:  # frozen parts behave exactly as at inference
            model.eval()
            for part in (model.dn, model.dproj, model.dup1, model.dup2):
                part.train()
        tl = []
        for b in dl:
            x = b["img"].to(device, non_blocking=True)
            view = b["view"].to(device)
            uv = b["uv"].to(device)
            inside = b["inside"].to(device)
            depth = b["depth"].to(device)
            uv_hm = torch.stack([uv[..., 0] / stride_x, uv[..., 1] / stride_y], -1) - 0.5
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model(x, view, with_dense=use_dense, frozen_trunk=base is not None)
            hm, dp = outs[0].float(), outs[1].float()
            seen = inside * b["vis"].to(device) if hidden_empty else inside
            tgt = gaussian_targets(uv_hm, seen, tr.hh, tr.hw, sigma)
            # focal-style weighted BCE on heatmaps (a hidden keypoint's map is all background -> low peak)
            pos_w = 1 + 40 * tgt
            l_hm = (F.binary_cross_entropy_with_logits(hm, tgt, reduction="none") * pos_w).mean()
            # depth: read at the true joint location (hidden keypoints too: they have a depth all the same)
            g = gaussian_targets(uv_hm, inside, tr.hh, tr.hw, sigma) if hidden_empty else tgt
            g = g / g.sum((-1, -2), keepdim=True).clamp(min=1e-6)
            d_pred = (dp * g).sum((-1, -2))
            l_d = (F.smooth_l1_loss(d_pred, depth, reduction="none", beta=0.05) * inside).sum() / inside.sum().clamp(min=1)
            loss = l_hm * 10 + l_d if base is None else l_hm.detach() * 0  # frozen keypoints: dense loss only
            dn_log = [0.0, 0.0, 0.0]
            if use_dense:
                l_fg, l_c, med = dense_loss(outs[2].float(), b["dense_coord"].to(device), b["dense_mask"].to(device),
                                            b["dense_fast"].to(device).float())
                loss = loss + dense * (l_fg + l_c)
                dn_log = [l_fg.item(), l_c.item(), med.item()]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
            if guard.check(gnorm, step):
                opt.step()
            else:
                print(f"[v2r] step {step}: gradient norm {gnorm:.4g} vs recent median {guard.ref() or 0:.4g} "
                      f"- step SKIPPED (spike guard; {guard.skipped} so far)", flush=True)
            sched.step()  # the schedule follows the step count either way
            step += 1
            tl.append([l_hm.item(), l_d.item()] + dn_log)
            if step % 50 == 0:
                m = np.mean(tl[-50:], 0)
                print(f"[v2r] ep {ep} step {step}/{steps} hm {m[0]:.4f} depth {m[1]:.4f} "
                      + (f"dense fg {m[2]:.4f} coord {m[3]:.3f} err {m[4]:.3f} " if use_dense else "")
                      + f"{(time.time() - t0) / 60:.1f}min", flush=True)
            if step >= steps:
                break
        if ep == 0 and torch.cuda.is_available():
            print(f"[v2r] peak GPU memory (training) {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        ev = evaluate(model, va, device, batch, dense=use_dense)
        gs = guard.epoch_summary()
        rec = {"epoch": ep, "train_hm": float(np.mean(tl, 0)[0]), "train_depth": float(np.mean(tl, 0)[1]), **ev,
               **gs, "minutes": (time.time() - t0) / 60}
        if gs["skipped_steps"] > 0.01 * len(tl):
            print(f"[v2r] WARNING: {gs['skipped_steps']} of {len(tl)} steps in this epoch had abnormal gradients "
                  f"and were skipped. This usually means faulty GPU memory or a broken training batch; "
                  f"check gpu_health.jsonl (python -m v2r.gpuguard).", flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[v2r] == epoch {ep}: val px err median {ev['px_med']:.2f} p90 {ev['px_p90']:.2f} "
              f"(visible {ev['px_med_vis']:.2f}) depth-order acc {ev['depth_order']:.3f} "
              f"conf visible {ev['conf_visible'] or 0:.2f} hidden {ev['conf_hidden'] or 0:.2f} "
              f"| grad norm median {gs['grad_norm_median']:.3g} p99 {gs['grad_norm_p99']:.3g}, "
              f"skipped {gs['skipped_steps']}"
              + (f" | dense err median {ev['dense_err_med']:.3f} (body box) fg IoU {ev['dense_fg_iou']:.3f}"
                 if use_dense else ""), flush=True)
        state = {"model": model.state_dict(), "K": K, "views": tr.views, "backbone": backbone,
                 "net_wh": [tr.W, tr.H], "heat_wh": [tr.hw, tr.hh], "img": img, "epoch": ep, "val": ev,
                 "hidden_empty": bool(hidden_empty), "smear_frac": float(smear_frac), "dense": float(dense),
                 "grad_ckpt": bool(grad_ckpt), "spike_factor": float(spike_factor),
                 "skipped_steps": guard.skipped, "skip_events": guard.events[:50]}
        try:
            from v2r import gpuguard
            if gpuguard._REPORT is not None:
                state["gpu_guard"] = {k: gpuguard._REPORT.get(k) for k in
                                      ("bad_chunks", "bad_mb", "bad_words", "tested_mb", "action")}
        except ImportError:
            pass
        if use_dense:
            state["dense_meta"] = json.load(open(os.path.join(project, "train_data", "dense_meta.json")))
        if base is not None:
            state["dense_from"] = os.path.abspath(dense_from)
            state["dense_decoder"] = True
        torch.save(state, os.path.join(ckpt_dir, "last.pt"))
        # a reader taught to answer "not here" for hidden keypoints is judged on the visible ones;
        # with frozen keypoints (two-step) the dense head is judged on its own coordinate error
        crit = ev["dense_err_med"] if base is not None else (ev["px_mean_vis"] if hidden_empty else ev["px_mean"])
        if crit < best:
            best = crit
            torch.save(state, os.path.join(ckpt_dir, "best.pt"))
        if step >= steps:
            break
    print(f"[v2r] training done in {(time.time() - t0) / 60:.1f} min ({step} steps), best "
          + ("dense err median" if base is not None else "val px mean") + f" {best:.3f}; "
          + f"{guard.skipped} step(s) skipped by the gradient spike guard")


@torch.no_grad()
def evaluate(model, ds, device, batch, dense=False):
    model.eval()
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=8)
    errs, errs_vis, order, conf_vis, conf_hid = [], [], [], [], []
    d_err, d_inter, d_union = [], 0.0, 0.0
    sx, sy = ds.W / ds.hw, ds.H / ds.hh
    for b in dl:
        x = b["img"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model(x, b["view"].to(device), with_dense=dense)
        hm, dp = outs[0], outs[1]
        if dense:
            dn = outs[2].float().cpu()
            m = b["dense_mask"] > 0
            pf = dn[:, 3] > 0
            d_inter += float((pf & m).sum())
            d_union += float((pf | m).sum())
            d_err.append((dn[:, :3] - b["dense_coord"]).norm(dim=1)[m])
        uv, conf, d = decode(hm.float(), dp.float())
        uv = (uv + 0.5) * torch.tensor([sx, sy], device=device)
        e = (uv.cpu() - b["uv"]).norm(dim=-1) * b["px_scale"].float()[:, None]  # in panel pixels
        m = b["inside"] > 0
        errs.append(e[m])
        errs_vis.append(e[m & (b["vis"] > 0)])
        conf_vis.append(conf.cpu()[m & (b["vis"] > 0)])
        conf_hid.append(conf.cpu()[m & (b["vis"] <= 0)])
        # pairwise depth ordering among mirror pairs (near vs far leg)
        for i, k in enumerate(ds.rig["keypoints"]):
            j = k["mirror"]
            if j > i:
                gt = b["depth"][:, i] - b["depth"][:, j]
                pr = d.cpu()[:, i] - d.cpu()[:, j]
                sel = gt.abs() > 0.02
                order.append((torch.sign(gt[sel]) == torch.sign(pr[sel])).float())
    e = torch.cat(errs).numpy()
    ev = torch.cat(errs_vis).numpy()
    o = torch.cat(order).numpy() if order else np.array([1.0])
    cv, ch = torch.cat(conf_vis).numpy(), torch.cat(conf_hid).numpy()
    model.train()
    out = {"px_mean": float(e.mean()), "px_med": float(np.median(e)), "px_p90": float(np.percentile(e, 90)),
           "px_med_vis": float(np.median(ev)), "px_mean_vis": float(ev.mean()), "depth_order": float(o.mean()),
           "conf_visible": float(cv.mean()) if cv.size else None, "conf_hidden": float(ch.mean()) if ch.size else None}
    if dense:
        de = torch.cat(d_err).numpy()
        out.update({"dense_err_med": float(np.median(de)), "dense_err_p90": float(np.percentile(de, 90)),
                    "dense_fg_iou": d_inter / max(d_union, 1.0)})
    return out
