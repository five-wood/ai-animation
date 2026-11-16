cd /data/video2rig/code
PY=../.venv/bin/python
echo "== tests"
V2R_GPU_GUARD_EXPECT_BAD=1 $PY tools/test_gpu_guard.py 2>&1 | tail -3
for t in test_dense test_reader_tta test_clean_profile; do $PY tools/$t.py 2>&1 | tail -1 | sed "s/^/$t: /"; done
echo "== standalone health check"
$PY -m v2r.gpuguard > /tmp/gg.json; echo "exit $?"; grep -E '"(tested_mb|bad_chunks|bad_words)"' /tmp/gg.json
echo "== real production command (exam --regrade is CPU-only; use exam on an experiment copy)"
d=/data/video2rig/experiments/gpuguard/projects/lizard__guarded
$PY -m v2r.cli exam $d --reuse 2>&1 | grep -E 'guard|joint error|EXAM'
echo "== health log"
tail -n 2 /data/video2rig/gpu_health.jsonl | cut -c1-260
echo "== cli help"
$PY -m v2r.cli train -h | grep -A2 spike
