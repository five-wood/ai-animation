"""Minimal repro without any v2r code: timm DINOv2-B forward_features on 504x448, loss = mean square of patch tokens,
backward.  GPU vs CPU fp32 backbone gradient norm, repeated; per attention backend; batch 2 and 8 (GPU only for 8)."""
import os, sys, torch, timm
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(0)
m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=(504, 448),
                      dynamic_img_size=True).train()
x8 = torch.randn(8, 3, 504, 448)
w = torch.randn(1, 1, 768) * 0.1


def gnorm(model, x, dev, backend=None, amp=False):
    model.zero_grad(set_to_none=True)
    ctx = sdpa_kernel([backend]) if backend is not None else torch.autocast("cpu", enabled=False)
    with ctx:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            t = model.forward_features(x.to(dev))
        loss = (t.float()[:, 1:] * w.to(dev)).sum(-1).square().mean()
        loss.backward()
    return loss.item(), torch.sqrt(sum(p.grad.double().square().sum() for p in model.parameters() if p.grad is not None)).item()


if "--cpu" in sys.argv:
    print("CPU fp32 batch2:", gnorm(m, x8[:2], "cpu"), flush=True)
m = m.cuda()
for B in (2, 8):
    for be in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
        for amp in (False, True):
            try:
                r = [gnorm(m, x8[:B], "cuda", be, amp) for _ in range(6)]
            except Exception as e:
                print(f"B{B} {be.name:20s} {'bf16' if amp else 'fp32'}: n/a {type(e).__name__}", flush=True)
                continue
            print(f"B{B} {be.name:20s} {'bf16' if amp else 'fp32'}: loss {r[0][0]:.6f}  |g| "
                  + ", ".join(f"{g:.4f}" for _, g in r), flush=True)
