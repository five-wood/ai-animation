"""Effect check: the DINOv2 forward/backward repeated 10x on the same input, fp32, deterministic, MATH attention.
Before the guard this gave e.g. |g| 3357, 13155, 2886, ... (wrong and different every time; the CPU reference
for the same input is the 'cpu' line printed below).  Run with and without the guard (argv[1] = on/off)."""
import os, sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch, timm
from torch.nn.attention import sdpa_kernel, SDPBackend
from v2r import gpuguard

on = sys.argv[1] == "on"
if on:
    os.environ["V2R_GPU_HEALTH_LOG"] = "/tmp/gpuguard_effect.jsonl"
    gpuguard.reserve_bad_memory()
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=(504, 448),
                      dynamic_img_size=True)
x = torch.randn(2, 3, 504, 448)
w = torch.randn(1, 1, 768) * 0.1


def run(model, dev):
    model.zero_grad(set_to_none=True)
    with sdpa_kernel([SDPBackend.MATH]):
        t = model.forward_features(x.to(dev))
        loss = (t[:, 1:] * w.to(dev)).sum(-1).square().mean()
        loss.backward()
    return loss.item(), torch.sqrt(sum(p.grad.double().square().sum() for p in model.parameters())).item()


if "--cpu" in sys.argv:
    print("cpu reference:", "%.6f / %.4f" % run(m, "cpu"), flush=True)
m = m.cuda()
# also put pressure on memory like training does: hold ~16 GiB of other tensors meanwhile
ballast = []
try:
    for _ in range(64):
        ballast.append(torch.ones(64 * 2 ** 20, dtype=torch.float32, device="cuda"))
except torch.OutOfMemoryError:
    ballast = ballast[:-4]
torch.cuda.empty_cache()
res = [run(m, "cuda") for _ in range(10)]
print(f"guard {'ON ' if on else 'OFF'} (held {gpuguard.held_mb()} MiB, ballast {len(ballast) * 256} MiB):",
      ", ".join("%.6f/%.4f" % r for r in res), flush=True)
print("ballast still intact:", all(bool((b == 1).all()) for b in ballast))
