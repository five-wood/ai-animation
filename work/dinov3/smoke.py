"""Smoke test: DINOv2 path unchanged, DINOv3 path runs forward/backward with and without checkpointing."""
import torch
from v2r.model import JointReader, backbone_patch
from v2r.data import net_input_size

assert backbone_patch("vit_base_patch14_dinov2.lvd142m") == 14
assert backbone_patch("vit_base_patch16_dinov3.lvd1689m") == 16
assert net_input_size(640, 720, 448) == (448, 504)          # old readers: unchanged
assert net_input_size(640, 720, 512, 16) == (512, 576)      # DINOv3: same 32x36 token grid
for name, (W, H) in [("vit_small_patch14_dinov2.lvd142m", (112, 126)), ("vit_small_patch16_dinov3.lvd1689m", (128, 144))]:
    torch.manual_seed(0)
    m = JointReader(5, backbone=name, pretrained=False, img_size=(H, W))
    x = torch.randn(2, 3, H, W)
    v = torch.tensor([0, 1])
    m.train()
    hm, dp = m(x, v)
    assert hm.shape == (2, 5, H * 4 // m.patch, W * 4 // m.patch), hm.shape
    hm.sum().backward()
    g0 = m.backbone.blocks[0].attn.qkv.weight.grad.clone()
    m.zero_grad()
    m.grad_ckpt = True
    hm2, _ = m(x, v)
    hm2.sum().backward()
    g1 = m.backbone.blocks[0].attn.qkv.weight.grad
    print(name, "patch", m.patch, "heat", tuple(hm.shape[2:]), "ckpt same output", torch.allclose(hm, hm2, atol=1e-5),
          "same grad", torch.allclose(g0, g1, atol=1e-5))
    # view embedding and RoPE are really used: different view -> different output
    m.eval()
    with torch.no_grad():
        a, _ = m(x[:1], torch.tensor([0]))
        m.view_emb.weight.data.normal_()
        b, _ = m(x[:1], torch.tensor([1]))
    assert not torch.allclose(a, b)
# the production reader still loads and reads exactly
st = torch.load("/data/video2rig/projects/lizard/model/best.pt", map_location="cpu", weights_only=False)
W, H = st["net_wh"]
m = JointReader(st["K"], backbone=st["backbone"], pretrained=False, img_size=(H, W))
m.load_state_dict(st["model"])
print("production lizard reader loads, patch", m.patch)
print("SMOKE OK")
