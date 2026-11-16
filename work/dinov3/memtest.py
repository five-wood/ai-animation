"""GPU memory / compute consistency test (PyTorch only).
1. Fill most of the free memory with known patterns, read back repeatedly, count mismatching elements.
2. Same large fp32 matmul repeated (deterministic cuBLAS config): count runs whose result differs bitwise.
3. Same ViT forward+backward repeated with deterministic algorithms (fp32, MATH attention)."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time, torch
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
free, total = torch.cuda.mem_get_info()
print(f"free {free / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
# 1. memory patterns
n_chunks = max(1, int(free * 0.8) // (256 * 2**20))
pats = [0x00000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, 0x0F0F0F0F]
bad_total = 0
t0 = time.time()
for p in pats:
    val = torch.tensor(p, dtype=torch.int64).to(torch.int32) if p < 2**31 else torch.tensor(p - 2**32, dtype=torch.int32)
    bufs = [torch.full((64 * 2**20,), int(val), dtype=torch.int32, device=dev) for _ in range(n_chunks)]
    for rep in range(3):
        bad = sum(int((b != int(val)).sum()) for b in bufs)
        bad_total += bad
    # address-dependent pattern
    del bufs
    torch.cuda.empty_cache()
bufs = [torch.arange(64 * 2**20, dtype=torch.int32, device=dev) ^ i for i in range(n_chunks)]
for rep in range(3):
    bad_total += sum(int((b != (torch.arange(64 * 2**20, dtype=torch.int32, device=dev) ^ i)).sum()) for i, b in enumerate(bufs))
del bufs
torch.cuda.empty_cache()
print(f"1. memory pattern test over {n_chunks * 256 / 1024:.1f} GiB: mismatching words {bad_total} ({time.time() - t0:.0f}s)", flush=True)
# 2. repeated matmul
torch.manual_seed(0)
A = torch.randn(8192, 8192, device=dev)
B = torch.randn(8192, 8192, device=dev)
ref = (A @ B)
diff = 0
for i in range(200):
    C = A @ B
    if not torch.equal(C, ref):
        diff += 1
print(f"2. fp32 8192^2 matmul repeated 200x: runs differing from the first {diff}", flush=True)
Ab, Bb = A.bfloat16(), B.bfloat16()
refb = Ab @ Bb
diffb = sum(0 if torch.equal(Ab @ Bb, refb) else 1 for _ in range(200))
print(f"   bf16 same: runs differing {diffb}", flush=True)
del A, B, C, ref, Ab, Bb, refb
torch.cuda.empty_cache()
# 3. ViT forward/backward
import timm
from torch.nn.attention import sdpa_kernel, SDPBackend
torch.use_deterministic_algorithms(True, warn_only=True)
m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=(504, 448),
                      dynamic_img_size=True).to(dev).train()
torch.manual_seed(0)
x = torch.randn(2, 3, 504, 448, device=dev)
w = torch.randn(1, 1, 768, device=dev) * 0.1
res = []
for i in range(10):
    m.zero_grad(set_to_none=True)
    with sdpa_kernel([SDPBackend.MATH]):
        t = m.forward_features(x)
        loss = (t[:, 1:] * w).sum(-1).square().mean()
        loss.backward()
    res.append((loss.item(), torch.sqrt(sum(p.grad.double().square().sum() for p in m.parameters())).item()))
print("3. ViT fp32 MATH fwd/bwd x10 (loss, |g|):", [f"{l:.6f}/{g:.4f}" for l, g in res], flush=True)
