"""GPU + bf16 autocast (the real training setting): do gradients differ with / without checkpointing?
Also: which attention kernel is used, and how big is the total gradient norm vs the clip threshold 1.0."""
import torch
import torch.nn.functional as F
from v2r.model import JointReader

torch.manual_seed(0)
dev = "cuda"
m = JointReader(28, backbone="vit_base_patch14_dinov2.lvd142m", pretrained=True, img_size=(504, 448)).to(dev)
m.train()
print("fused_attn:", getattr(m.backbone.blocks[0].attn, "fused_attn", None))
B = 8
x = torch.randn(B, 3, 504, 448, device=dev)
v = torch.arange(B, device=dev) % 2
tgt = torch.rand(B, 28, 144, 128, device=dev) * 0.05


def run(ckpt):
    m.zero_grad(set_to_none=True)
    m.grad_ckpt = ckpt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hm, dp = m(x, v)
    loss = F.binary_cross_entropy_with_logits(hm.float(), tgt) * 10 + dp.float().square().mean()
    loss.backward()
    return loss.item(), {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}


def rel(a, b):
    return ((a - b).norm() / a.norm().clamp(min=1e-12)).item()


def norm(g, pre=None):
    return torch.sqrt(sum(t.square().sum() for n, t in g.items() if pre is None or n.startswith(pre))).item()


res = {k: run(k == "ckpt") for k in ["plain", "plain2", "ckpt", "ckpt2"]}
for k, (l, g) in res.items():
    print(f"{k:7s} loss {l:.6f}  total |g| {norm(g):.4f}  backbone {norm(g, 'backbone.'):.4f}  "
          f"head {torch.sqrt(torch.tensor(norm(g) ** 2 - norm(g, 'backbone.') ** 2)).item():.4f}  n {len(g)}")
g0, g0b, g1 = res["plain"][1], res["plain2"][1], res["ckpt"][1]
for name in ["backbone.patch_embed.proj.weight", "backbone.blocks.0.attn.qkv.weight", "backbone.blocks.6.mlp.fc1.weight",
             "backbone.blocks.11.attn.proj.weight", "backbone.pos_embed", "view_emb.weight", "proj.0.weight", "hm.weight"]:
    print(f"{name:38s} |g| {g0[name].norm():.3e}  plain-vs-plain {rel(g0[name], g0b[name]):.2e}  "
          f"plain-vs-ckpt {rel(g0[name], g1[name]):.2e}  ckpt |g| {g1[name].norm():.3e}")
