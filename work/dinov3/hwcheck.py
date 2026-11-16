"""Is the GPU computing deterministically?  Pure-torch workloads repeated: big fp32 matmul chain (memory heavy) and
a small fp32 ViT block stack with saved activations.  Any difference between repeats of deterministic ops = fault."""
import torch, time
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
dev = "cuda"
# 1. deterministic matmul chain held in memory (like saved activations), checked against a recomputation
A = [torch.randn(4096, 4096, device=dev) / 64 for _ in range(16)]
x0 = torch.randn(4096, 4096, device=dev)
ref = None
bad = 0
for rep in range(20):
    x = x0
    keep = []
    for a in A:
        x = torch.tanh(x @ a)
        keep.append(x)  # hold ~1 GiB of intermediate results
    s = torch.stack([k.double().sum() for k in keep]).cpu()
    if ref is None:
        ref = s
    elif not torch.equal(s, ref):
        bad += 1
        print("matmul chain differs at repeat", rep, (s - ref).abs().max().item())
print("matmul chain repeats with differences:", bad, "/ 19")
del A, keep, x
torch.cuda.empty_cache()
# 2. autograd through LayerNorm + attention (math) + MLP, fp32, plain vs recompute
import torch.nn as nn
L = nn.TransformerEncoder(nn.TransformerEncoderLayer(768, 12, 3072, dropout=0.0, batch_first=True, norm_first=True), 12).to(dev)
inp = torch.randn(8, 1153, 768, device=dev) * 3
gs = []
for rep in range(8):
    L.zero_grad(set_to_none=True)
    out = L(inp)
    (out.square().mean()).backward()
    gs.append(torch.sqrt(sum(p.grad.double().square().sum() for p in L.parameters())).item())
print("encoder grad norms (fp32, repeats):", [f"{g:.6f}" for g in gs])
