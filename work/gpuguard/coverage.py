"""After reserve_bad_memory(): scan everything still free with 1 MiB chunks, several rounds.  Must find 0 bad words."""
import torch
from v2r import gpuguard
import os
os.environ["V2R_GPU_HEALTH_LOG"] = "/tmp/gpuguard_cov.jsonl"
rep = gpuguard.reserve_bad_memory()
tot = 0
for r in range(3):
    s = gpuguard.scan(hold=False, chunk_mb=1, margin_mb=256)
    tot += s["bad_words"]
    print(f"fine scan {r}: tested {s['tested_mb']} MiB in 1 MiB pieces, bad words {s['bad_words']}", flush=True)
print("held", gpuguard.held_mb(), "MiB; remaining bad words over 3 fine scans:", tot)
