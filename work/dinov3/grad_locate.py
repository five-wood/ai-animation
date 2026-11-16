"""Locate the huge backbone gradient seen without checkpointing on real batches.
For one real batch: per-parameter grad norms, plain vs ckpt, under bf16 autocast and fp32, and with SDPA kernels
restricted one at a time."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.data import DataLoader
from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets

P = "/data/video2rig/projects/lizard"
ds = PoseViews(P, "train")
dl = DataLoader(ds, batch_size=8, shuffle=True, num_workers=4, generator=torch.Generator().manual_seed(0))
it = iter(dl)
batches = [next(it) for _ in range(6)]
sx, sy = ds.W / ds.hw, ds.H / ds.hh
torch.manual_seed(0)
m = JointReader(ds.K, backbone="vit_base_patch14_dinov2.lvd142m", img_size=(ds.H, ds.W)).cuda().train()


def grads(b, ckpt, amp=True, backend=None):
    m.zero_grad(set_to_none=True)
    m.grad_ckpt = ckpt
    x, view, uv, inside = (b[k].cuda() for k in ("img", "view", "uv", "inside"))
    uv_hm = torch.stack([uv[..., 0] / sx, uv[..., 1] / sy], -1) - 0.5
    ctx = sdpa_kernel([backend]) if backend is not None else torch.autocast("cuda", enabled=False)
    with ctx:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            hm, dp = m(x, view)
    tgt = gaussian_targets(uv_hm, inside, ds.hh, ds.hw, 2.0)
    loss = (F.binary_cross_entropy_with_logits(hm.float(), tgt, reduction="none") * (1 + 40 * tgt)).mean() * 10
    loss.backward()
    return {n: p.grad.float().norm().item() for n, p in m.named_parameters() if p.grad is not None and n.startswith("backbone.")}


def tot(g):
    return sum(v * v for v in g.values()) ** 0.5


print("batch | bf16 plain | bf16 ckpt | fp32 plain | bf16 plain MATH | bf16 plain EFFICIENT | bf16 plain FLASH")
for i, b in enumerate(batches):
    row = [tot(grads(b, False)), tot(grads(b, True)), tot(grads(b, False, amp=False))]
    for be in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
        try:
            row.append(tot(grads(b, False, backend=be)))
        except Exception as e:
            row.append(float("nan"))
    print(f"{i:5d} | " + " | ".join(f"{v:10.3f}" for v in row))
b = batches[0]
gp, gc = grads(b, False), grads(b, True)
print("\nlargest backbone grads, bf16 plain vs ckpt (batch 0):")
for n in sorted(gp, key=lambda n: -gp[n])[:12]:
    print(f"  {n:45s} plain {gp[n]:10.3f}  ckpt {gc[n]:8.3f}")
