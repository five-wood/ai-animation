"""Same weights, same batch, backward repeated 12 times: is the backbone gradient deterministic?
Per attention backend, bf16 autocast and fp32."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.data import DataLoader
from v2r.data import PoseViews
from v2r.model import JointReader, gaussian_targets

P = "/data/video2rig/projects/lizard"
ds = PoseViews(P, "train")
b = next(iter(DataLoader(ds, batch_size=8, shuffle=True, num_workers=4, generator=torch.Generator().manual_seed(0))))
sx, sy = ds.W / ds.hw, ds.H / ds.hh
torch.manual_seed(0)
m = JointReader(ds.K, backbone="vit_base_patch14_dinov2.lvd142m", img_size=(ds.H, ds.W)).cuda().train()
x, view, uv, inside = (b[k].cuda() for k in ("img", "view", "uv", "inside"))
uv_hm = torch.stack([uv[..., 0] / sx, uv[..., 1] / sy], -1) - 0.5
tgt = gaussian_targets(uv_hm, inside, ds.hh, ds.hw, 2.0)
bb = list(m.backbone.parameters())


def once(amp, backend, ckpt=False):
    m.zero_grad(set_to_none=True)
    m.grad_ckpt = ckpt
    with sdpa_kernel([backend]):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            hm, dp = m(x, view)
        loss = (F.binary_cross_entropy_with_logits(hm.float(), tgt, reduction="none") * (1 + 40 * tgt)).mean() * 10
        loss.backward()
    g = torch.sqrt(sum(p.grad.float().square().sum() for p in bb)).item()
    fin = all(torch.isfinite(p.grad).all().item() for p in bb)
    return g, fin


for amp in (True, False):
    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        for ckpt in (False, True):
            try:
                r = [once(amp, be, ckpt) for _ in range(12)]
            except Exception as e:
                print(f"{'bf16' if amp else 'fp32'} {be.name:20s} ckpt={ckpt}: n/a ({type(e).__name__})")
                continue
            g = [v for v, _ in r]
            print(f"{'bf16' if amp else 'fp32'} {be.name:20s} ckpt={ckpt}: |g_bb| min {min(g):10.3f} median "
                  f"{sorted(g)[6]:10.3f} max {max(g):14.3f}  nonfinite {sum(not f for _, f in r)}")
