import time, torch, timm, inspect
for name in ["vit_base_patch16_dinov3.lvd1689m", "vit_base_patch14_dinov2.lvd142m"]:
    t0 = time.time()
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=(512, 448), dynamic_img_size=True)
    cfg = m.pretrained_cfg
    print(name, "load", round(time.time() - t0, 1), "s", type(m).__name__)
    print("  mean", cfg.get("mean"), "std", cfg.get("std"), "patch", m.patch_embed.patch_size,
          "prefix", m.num_prefix_tokens, "dim", m.embed_dim, "depth", len(m.blocks),
          "params", round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "M")
    print("  has rope", getattr(m, "rope", None) is not None, "norm_pre", type(m.norm_pre).__name__,
          "norm", type(m.norm).__name__)
    if hasattr(m.blocks[0], "forward"):
        print("  block sig", inspect.signature(m.blocks[0].forward))
    x = torch.randn(2, 3, 512, 448)
    with torch.no_grad():
        t = m.patch_embed(x)
        print("  patch_embed out", tuple(t.shape))
