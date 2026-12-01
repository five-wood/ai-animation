"""Rebuild only the visual review from the same animated source and already-frozen scan."""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from scan_asset import NativeAsset
from v2r.general_scan import file_hash
from v2r.scan_review import bind_replay,make_review,read


def main():
    ap=argparse.ArgumentParser();ap.add_argument('scan',type=Path);ap.add_argument('source',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('--extras',type=Path);ap.add_argument('--replace',action='store_true');a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
    run=read(a.scan/'run.json');summary=read(a.scan/'scan.json')
    if run['checksums']!=summary['inputs'] or file_hash(a.source)!=run['source_bytes_sha256'] or run['source_bytes_sha256']!=summary['inputs']['baseline']:
        raise ValueError('Asset does not match this frozen scan')
    with NativeAsset(a.source) as source:
        if (source.frame_count,source.fps,source.source_start)!=(summary['frame_count'],summary['fps'],summary['native_start']):raise ValueError('Native frame clock mismatch')
        count=make_review(a.scan,a.dest,vertices=bind_replay(a.scan,source),extras=read(a.extras) if a.extras else None,replace=a.replace)
    print(f'[review] {a.dest} · {summary["frame_count"]} actual sampled poses, {count} review groups, {a.dest.stat().st_size:,} bytes; detector not rerun',flush=True)

if __name__=='__main__':main()
