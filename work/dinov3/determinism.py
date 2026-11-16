"""Strict test: deterministic algorithms + MATH attention, fp32 and bf16, real lizard batch, pretrained DINOv2.
If the same forward/backward repeated gives different numbers here, the hardware (or driver) is at fault.
Also a CPU fp32 reference on 2 images for the true gradient norm."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.data import DataLoader
from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
P = "/data/video2rig/projects/lizard"
ds = PoseViews(P, "train")
b = next(iter(DataLoader(ds, batch_size=2, shuffle=True, num_workers=2, generator=torch.Generator().manual_seed(0))))
sx, sy = ds.W / ds.hw, ds.H / ds.hh
torch.manual_seed(0)
cpu_model = JointReader(ds.K, backbone="vit_base_patch14_dinov2.lvd142m", img_size=(ds.H, ds.W)).train()


def run(m, dev, amp, ckpt, backend=SDPBackend.MATH):
    m.zero_grad(set_to_none=True)
    m.grad_ckpt = ckpt
    x, view, uv, inside = (b[k].to(dev) for k in ("img", "view", "uv", "inside"))
    uv_hm = torch.stack([uv[..., 0] / sx, uv[..., 1] / sy], -1) - 0.5
    tgt = gaussian_targets(uv_hm, inside, ds.hh, ds.hw, 2.0)
    with sdpa_kernel([backend]):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            hm, dp = m(x, view)
        loss = (F.binary_cross_entropy_with_logits(hm.float(), tgt, reduction="none") * (1 + 40 * tgt)).mean() * 10
        loss.backward()
    bb = [p for n, p in m.named_parameters() if n.startswith("backbone.")]
    return loss.item(), torch.sqrt(sum(p.grad.double().square().sum() for p in bb)).item(), \
        {n: p.grad.detach().double().cpu().clone() for n, p in m.named_parameters() if n.startswith("backbone.blocks.0.")}


lc, gc, dc = run(cpu_model, "cpu", False, False)
lc2, gc2, _ = run(cpu_model, "cpu", False, True)
print(f"CPU fp32 reference: loss {lc:.6f} |g_bb| {gc:.6f}; ckpt {lc2:.6f} {gc2:.6f}", flush=True)
gm = cpu_model.cuda()
for amp in (False, True):
    for ckpt in (False, True):
        for be in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION):
            rs = [run(gm, "cuda", amp, ckpt, be) for _ in range(6)]
            g = [r[1] for r in rs]
            l = [r[0] for r in rs]
            print(f"GPU {'bf16' if amp else 'fp32'} ckpt={ckpt!s:5s} {be.name:20s} loss {min(l):.6f}..{max(l):.6f} "
                  f"|g_bb| {', '.join(f'{v:.4f}' for v in g)}", flush=True)
