"""Does gradient checkpointing change the gradients of the real reader (DINOv2-B, bf16 autocast, GPU)?"""
import torch
import torch.nn.functional as F
from v2r.model import JointReader

torch.manual_seed(0)
dev = "cuda"
m = JointReader(28, backbone="vit_base_patch14_dinov2.lvd142m", pretrained=True, img_size=(504, 448)).to(dev)
m.train()
x = torch.randn(4, 3, 504, 448, device=dev)
v = torch.tensor([0, 1, 0, 1], device=dev)
tgt = torch.rand(4, 28, 144, 128, device=dev) * 0.05


def grads(ckpt):
    m.zero_grad(set_to_none=True)
    m.grad_ckpt = ckpt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hm, dp = m(x, v)
    loss = F.binary_cross_entropy_with_logits(hm.float(), tgt) * 10 + dp.float().square().mean()
    loss.backward()
    return loss.item(), {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}


l0, g0 = grads(False)
l0b, g0b = grads(False)
l1, g1 = grads(True)
print("loss plain/plain/ckpt", l0, l0b, l1)
print("params with grad: plain", len(g0), "ckpt", len(g1))
missing = [n for n in g0 if n not in g1]
print("grads missing with ckpt:", len(missing), missing[:8])


def rel(a, b):
    return ((a - b).norm() / a.norm().clamp(min=1e-12)).item()


for name in ["backbone.patch_embed.proj.weight", "backbone.blocks.0.attn.qkv.weight", "backbone.blocks.6.mlp.fc1.weight",
             "backbone.blocks.11.attn.proj.weight", "backbone.cls_token", "backbone.pos_embed", "view_emb.weight",
             "proj.0.weight", "hm.weight"]:
    if name in g0:
        print(f"{name:40s} |g| {g0[name].norm():.4e}  plain-vs-plain {rel(g0[name], g0b[name]):.2e}  "
              f"plain-vs-ckpt {rel(g0[name], g1.get(name, torch.zeros_like(g0[name]))):.2e}")
tot0 = torch.sqrt(sum(g.square().sum() for n, g in g0.items() if n.startswith("backbone.")))
tot1 = torch.sqrt(sum(g.square().sum() for n, g in g1.items() if n.startswith("backbone.")))
print("backbone grad norm plain", tot0.item(), "ckpt", tot1.item())
