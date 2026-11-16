import torch, timm, inspect
m = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, img_size=(576, 512),
                      dynamic_img_size=True)
r = m.rope
print(type(r).__name__, {k: v for k, v in vars(r).items() if not k.startswith("_") and not torch.is_tensor(v)})
print("rope_mixed", getattr(m, "rope_mixed", None), "pos_embed", m.pos_embed is None)
src = inspect.getsource(type(r))
i = src.find("def get_embed")
print(src[i:i + 2500])
m.train(); a = r.get_embed(shape=(36, 32)); b = r.get_embed(shape=(36, 32))
print("train-mode embeds equal:", torch.equal(a, b), tuple(a.shape))
m.eval(); c = r.get_embed(shape=(36, 32)); print("eval equal train:", torch.equal(a, c))
