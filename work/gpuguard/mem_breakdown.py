"""Where does the training memory go?  Real lizard batch (32), real model, same autocast as train.py.
1. peak right after the guard scan (what train.py's 'peak GPU memory' line includes)
2. per training step, with stats reset: weights, optimiser state, activations after forward, peak in backward
   - with and without gradient checkpointing."""
import math, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from v2r import gpuguard
from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets

G = 2 ** 30
gpuguard.reserve_bad_memory()
print(f"after guard scan: allocated {torch.cuda.memory_allocated() / G:.2f} GiB, "
      f"peak since start {torch.cuda.max_memory_allocated() / G:.2f} GiB   <- what train.py reported", flush=True)

P = "/data/video2rig/projects/lizard"
ds = PoseViews(P, "train")
b = next(iter(DataLoader(ds, batch_size=32, shuffle=True, num_workers=8, generator=torch.Generator().manual_seed(0))))
sx, sy = ds.W / ds.hw, ds.H / ds.hh
x, view, uv, inside, depth = (b[k].cuda() for k in ("img", "view", "uv", "inside", "depth"))
uv_hm = torch.stack([uv[..., 0] / sx, uv[..., 1] / sy], -1) - 0.5
tgt = gaussian_targets(uv_hm, inside, ds.hh, ds.hw, 2.0)
base_alloc = torch.cuda.memory_allocated()


def mb(v):
    return f"{v / G:5.2f}"


for ckpt in (False, True):
    torch.manual_seed(0)
    m = JointReader(ds.K, backbone="vit_base_patch14_dinov2.lvd142m", img_size=(ds.H, ds.W)).cuda().train()
    m.grad_ckpt = ckpt
    bb = list(m.backbone.parameters())
    hd = [p for n, p in m.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": 3e-5}, {"params": hd, "lr": 3e-4}], weight_decay=0.03)
    w = torch.cuda.memory_allocated() - base_alloc
    for it in range(2):  # 2nd step: optimiser state exists, the steady state of training
        torch.cuda.reset_peak_memory_stats()
        a0 = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f0 = m.features(x, view)
            a_bb = torch.cuda.memory_allocated()
            f = m.up2(m.up1(m.proj(f0)))
            hm, dp = m.hm(f), m.dp(f)
        a_fwd = torch.cuda.memory_allocated()
        hm, dp = hm.float(), dp.float()
        l_hm = (F.binary_cross_entropy_with_logits(hm, tgt, reduction="none") * (1 + 40 * tgt)).mean()
        g = tgt / tgt.sum((-1, -2), keepdim=True).clamp(min=1e-6)
        l_d = (F.smooth_l1_loss((dp * g).sum((-1, -2)), depth, reduction="none", beta=0.05) * inside).sum() / inside.sum()
        loss = l_hm * 10 + l_d
        a_loss = torch.cuda.memory_allocated()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        peak = torch.cuda.max_memory_allocated()
    st = sum(t.numel() * t.element_size() for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
    print(f"\n== grad checkpointing {'ON ' if ckpt else 'OFF'} (batch 32, {ds.W}x{ds.H}, {(ds.W // 14) * (ds.H // 14)} tokens)")
    print(f"  weights                         {mb(w)} GiB")
    print(f"  AdamW state (2 x fp32 / param)  {mb(st)} GiB")
    print(f"  activations kept by backbone    {mb(a_bb - a0)} GiB")
    print(f"  activations kept by decoder     {mb(a_fwd - a_bb)} GiB  (128x144 heatmap grid, 192/128 channels)")
    print(f"  loss tensors (fp32 heatmaps)    {mb(a_loss - a_fwd)} GiB")
    print(f"  PEAK during the step            {mb(peak - base_alloc)} GiB  (+ {mb(base_alloc)} GiB batch/targets/guard)")
    del m, opt, hm, dp, f, f0, loss, l_hm, l_d, g
    torch.cuda.empty_cache()
