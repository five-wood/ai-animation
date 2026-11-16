"""GPU memory guard: find bad VRAM and keep it out of use for the whole process.

The training server's RTX 4090 has a region of GDDR6X with stuck cells (no ECC on GeForce cards, the driver
reports nothing).  Tensors that land there are silently corrupted: training gradients become garbage, readings
and solves can be wrong.  See work/dinov3/重训变好原因分析_20261114.md.

reserve_bad_memory() runs once at process start, before anything else uses the GPU:
  1. allocate (almost) all free memory in CHUNK_MB pieces,
  2. write test patterns, read them back,
  3. KEEP every piece that failed (held in a module global until the process exits; nothing else can be
     given that memory, including Blender child processes started by this process), free the rest.
It also appends one line per run to the health log, and refuses to run (SystemExit) when the bad memory grows
beyond V2R_GPU_MAX_BAD_MB, so a failing card stops jobs instead of producing quietly wrong results.

Environment:
  V2R_GPU_GUARD=0          skip completely
  V2R_GPU_MAX_BAD_MB=1024  abort above this much bad memory (default 1024)
  V2R_GPU_HEALTH_LOG=path  JSON lines health log (default /data/video2rig/gpu_health.jsonl if /data/video2rig exists)
  V2R_GPU_GUARD_MARGIN_MB  leave this much free while scanning (default 768), so other GPU users do not run out
"""
import os
import sys
import json
import time
import socket

CHUNK_MB = 64
PATTERNS = (0x55555555, -0x55555556, 0, -1)  # 0x55.., 0xAA.. (as int32), all zeros, all ones
_HELD = []          # bad chunks, kept for the lifetime of the process
_REPORT = None      # result of the last scan in this process


def _log_path():
    p = os.environ.get("V2R_GPU_HEALTH_LOG")
    if p:
        return p
    return "/data/video2rig/gpu_health.jsonl" if os.path.isdir("/data/video2rig") else None


def scan(device=0, chunk_mb=CHUNK_MB, margin_mb=None, rounds=2, hold=True):
    """Scan free memory; return a report dict.  With hold=True the bad chunks stay allocated."""
    import torch
    if margin_mb is None:
        margin_mb = int(os.environ.get("V2R_GPU_GUARD_MARGIN_MB", "768"))
    dev = torch.device("cuda", device)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info(dev)
    words = chunk_mb * 2 ** 20 // 4
    n = max(0, (free - margin_mb * 2 ** 20) // (words * 4))
    t0 = time.time()
    chunks = []
    try:
        for _ in range(n):
            chunks.append(torch.empty(words, dtype=torch.int32, device=dev))
    except torch.OutOfMemoryError:  # someone else allocated meanwhile: test what we got
        pass
    idx = torch.arange(words, dtype=torch.int32, device=dev)
    bad_words = [0] * len(chunks)
    for _ in range(rounds):
        for pat in PATTERNS + (None,):
            for i, c in enumerate(chunks):
                if pat is None:
                    c.copy_(idx ^ (i * 2654435761 & 0x7FFFFFFF))
                else:
                    c.fill_(pat)
            torch.cuda.synchronize(dev)
            for i, c in enumerate(chunks):
                if pat is None:
                    bad = int((c != (idx ^ (i * 2654435761 & 0x7FFFFFFF))).sum())
                else:
                    bad = int((c != pat).sum())
                bad_words[i] += bad
    del idx
    bad_idx = [i for i, b in enumerate(bad_words) if b]
    held = [chunks[i] for i in bad_idx]
    base = min((c.data_ptr() for c in chunks), default=0)
    report = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "argv": sys.argv[1:4],
        "gpu": torch.cuda.get_device_name(dev),
        "total_mb": total // 2 ** 20,
        "free_mb": free // 2 ** 20,
        "tested_mb": len(chunks) * chunk_mb,
        "chunk_mb": chunk_mb,
        "bad_chunks": len(bad_idx),
        "bad_mb": len(bad_idx) * chunk_mb,
        "bad_words": int(sum(bad_words)),
        "bad_offsets_mb": sorted(round((chunks[i].data_ptr() - base) / 2 ** 20) for i in bad_idx),
        "seconds": round(time.time() - t0, 2),
    }
    chunks.clear()
    c = None  # the loop variables still reference the last chunk
    if hold:
        _HELD.extend(held)
    del held
    torch.cuda.empty_cache()  # good memory goes back to the driver (and to child processes)
    # the scan itself briefly allocated nearly all memory; that must not show up as the job's own peak
    # (train.py prints torch.cuda.max_memory_allocated() as "peak GPU memory (training)")
    torch.cuda.reset_peak_memory_stats(dev)
    return report


def reserve_bad_memory(device=0, quiet=False):
    """Call once at process start.  Returns the report (None when skipped)."""
    global _REPORT
    if os.environ.get("V2R_GPU_GUARD", "1") == "0":
        return None
    if _REPORT is not None:
        return _REPORT
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except ImportError:
        return None
    rep = scan(device)
    _REPORT = rep
    limit = int(os.environ.get("V2R_GPU_MAX_BAD_MB", "1024"))
    rep["limit_mb"] = limit
    rep["action"] = "abort" if rep["bad_mb"] > limit else ("reserved" if rep["bad_chunks"] else "clean")
    path = _log_path()
    if path:
        try:
            with open(path, "a") as f:
                f.write(json.dumps(rep, ensure_ascii=False) + "\n")
        except OSError:
            pass
    if rep["action"] == "abort":
        raise SystemExit(f"[v2r] GPU MEMORY FAULT: {rep['bad_mb']} MiB of {rep['tested_mb']} MiB failed the "
                         f"memory test ({rep['bad_words']} wrong words), more than the {limit} MiB limit. "
                         f"Results on this GPU would be silently wrong; the job was not started. "
                         f"Health log: {path}")
    if not quiet:
        if rep["bad_chunks"]:
            print(f"[v2r] GPU memory guard: {rep['bad_chunks']} bad {CHUNK_MB} MiB region(s) "
                  f"({rep['bad_words']} wrong words) found and reserved, not used by this job "
                  f"(tested {rep['tested_mb']} MiB in {rep['seconds']:.1f}s)", flush=True)
        else:
            print(f"[v2r] GPU memory guard: {rep['tested_mb']} MiB tested, no errors ({rep['seconds']:.1f}s)",
                  flush=True)
    return rep


def held_mb():
    return len(_HELD) * CHUNK_MB


if __name__ == "__main__":  # python -m v2r.gpuguard : stand-alone health check (does not hold anything)
    r = scan(hold=False)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(1 if r["bad_chunks"] else 0)
