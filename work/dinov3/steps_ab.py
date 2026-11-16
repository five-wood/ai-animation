"""Same init, same batches, same optimiser: N training steps with and without gradient checkpointing.
Reports the loss trajectories, per-step |grad| before clipping, and where the two runs part ways."""
import sys, math, torch, random, numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets

P = "/data/video2rig/projects/lizard"
N, B = int(sys.argv[1]) if len(sys.argv) > 1 else 60, 8
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
ds = PoseViews(P, "train")
dl = DataLoader(ds, batch_size=B, shuffle=True, num_workers=8, generator=torch.Generator().manual_seed(0), drop_last=True)
batches = []
for b in dl:
    batches.append(b)
    if len(batches) == N:
        break
sx, sy = ds.W / ds.hw, ds.H / ds.hh


def run(ckpt, seed=0):
    torch.manual_seed(seed)
    m = JointReader(ds.K, backbone="vit_base_patch14_dinov2.lvd142m", img_size=(ds.H, ds.W)).cuda()
    m.grad_ckpt = ckpt
    m.train()
    bb = list(m.backbone.parameters())
    hd = [p for n, p in m.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": 3e-5}, {"params": hd, "lr": 3e-4}], weight_decay=0.03)
    warm, steps = 179, 3580
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    out = []
    for b in batches:
        x, view, uv, inside, depth = (b[k].cuda() for k in ("img", "view", "uv", "inside", "depth"))
        uv_hm = torch.stack([uv[..., 0] / sx, uv[..., 1] / sy], -1) - 0.5
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm, dp = m(x, view)
        hm, dp = hm.float(), dp.float()
        tgt = gaussian_targets(uv_hm, inside, ds.hh, ds.hw, 2.0)
        l_hm = (F.binary_cross_entropy_with_logits(hm, tgt, reduction="none") * (1 + 40 * tgt)).mean()
        g = tgt / tgt.sum((-1, -2), keepdim=True).clamp(min=1e-6)
        l_d = (F.smooth_l1_loss((dp * g).sum((-1, -2)), depth, reduction="none", beta=0.05) * inside).sum() / inside.sum().clamp(min=1)
        loss = l_hm * 10 + l_d
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gb = torch.sqrt(sum(p.grad.float().square().sum() for p in bb if p.grad is not None)).item()
        gh = torch.sqrt(sum(p.grad.float().square().sum() for p in hd if p.grad is not None)).item()
        nb = sum(1 for p in bb if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        out.append((l_hm.item(), l_d.item(), gb, gh, nb))
    del m, opt
    torch.cuda.empty_cache()
    return np.array(out)


a = run(False)
b = run(True)
a2 = run(False)
print("backbone params with grad: plain", int(a[0, 4]), "ckpt", int(b[0, 4]))
print(" step | plain hm  dep   |g_bb|  |g_head| | ckpt hm  dep   |g_bb|  |g_head| | plain(rerun) hm")
for i in list(range(0, 10)) + list(range(10, N, 5)):
    print(f"{i:5d} | {a[i,0]:.4f} {a[i,1]:.4f} {a[i,2]:7.3f} {a[i,3]:7.3f} | {b[i,0]:.4f} {b[i,1]:.4f} {b[i,2]:7.3f} {b[i,3]:7.3f} | {a2[i,0]:.4f}")
for lo, hi in [(0, 10), (10, 30), (30, N)]:
    print(f"mean hm steps {lo}-{hi}: plain {a[lo:hi,0].mean():.4f}  rerun {a2[lo:hi,0].mean():.4f}  ckpt {b[lo:hi,0].mean():.4f}")
