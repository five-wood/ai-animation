"""Detailed GPU memory test: where do the bad words sit (chunk index = rough address order), which bits flip,
do the same addresses fail again (stuck/weak cells) or random ones (transient)?"""
import time, torch
dev = "cuda"
free, total = torch.cuda.mem_get_info()
CH = 64 * 2**20  # int32 words per chunk = 256 MiB
n = max(1, int(free * 0.85) // (CH * 4))
print(f"free {free / 2**30:.1f} of {total / 2**30:.1f} GiB, testing {n} chunks x 256 MiB", flush=True)
bufs = [torch.empty(CH, dtype=torch.int32, device=dev) for _ in range(n)]
ptrs = [b.data_ptr() for b in bufs]
order = sorted(range(n), key=lambda i: ptrs[i])
idx = torch.arange(CH, dtype=torch.int32, device=dev)
first_bad = {}
for rnd in range(4):
    for name, pat in [("zeros", 0), ("ones", -1), ("0x55", 0x55555555), ("0xAA", -0x55555556), ("addr", None)]:
        for i, b in enumerate(bufs):
            if pat is None:
                b.copy_(idx ^ i)
            else:
                b.fill_(pat)
        torch.cuda.synchronize()
        time.sleep(0.5)
        for i, b in enumerate(bufs):
            exp = (idx ^ i) if pat is None else torch.full_like(b, pat)
            bad = (b != exp).nonzero().flatten()
            if bad.numel():
                x = (b[bad] ^ exp[bad])
                bits = torch.zeros(32, dtype=torch.int64)
                for k in range(32):
                    bits[k] = int(((x >> k) & 1).sum())
                key = (rnd, name, i)
                first_bad[key] = (bad.numel(), set(bad[:2000].tolist()), bits)
    tot = sum(v[0] for k, v in first_bad.items() if k[0] == rnd)
    print(f"round {rnd}: bad words {tot}", flush=True)
by_chunk = {}
for (rnd, name, i), (cnt, s, bits) in first_bad.items():
    by_chunk.setdefault(i, []).append((rnd, name, cnt))
print("bad words per chunk (chunk rank by address, offset GiB from lowest test chunk):")
base = min(ptrs)
for i in sorted(by_chunk, key=lambda i: ptrs[i]):
    print(f"  chunk {order.index(i):2d} @+{(ptrs[i] - base) / 2**30:5.2f} GiB: " +
          ", ".join(f"r{r}/{nm}:{c}" for r, nm, c in by_chunk[i]))
allbits = sum((v[2] for v in first_bad.values()), torch.zeros(32, dtype=torch.int64))
print("flipped-bit histogram (bit 0..31):", allbits.tolist())
# same addresses across rounds?
for i in by_chunk:
    sets = [first_bad[k][1] for k in first_bad if k[2] == i]
    if len(sets) > 1:
        inter = set.intersection(*sets)
        print(f"  chunk {order.index(i)}: {len(sets)} failing passes, addresses common to all {len(inter)}, "
              f"union {len(set.union(*sets))}")
