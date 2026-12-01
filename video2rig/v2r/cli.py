"""video2rig command line.

  python -m v2r.cli prepare  <model.fbx|glb> <project> [--facing=-Y] [--up=+Z] [--procedural-material] [--no-drop-props]
  python -m v2r.cli gen      <project> [--n 3000] [--workers 8]
  python -m v2r.cli train    <project> [--epochs 40]
  python -m v2r.cli exam     <project> [--frames 150] [--seed 7]
  python -m v2r.cli animate  <project> <video.mp4> [--name clip] [--split auto|half] [--swap]
  python -m v2r.cli physics  <project> <result> --profile <contact.json> --name <new-result> [--export]
  python -m v2r.cli scan-surfaces <animated.blend|fbx> --out <new-diagnostics-dir>
  python -m v2r.cli retime   <project> <result> [--fps 30] [--keys detect|artist|auto|none] [--lock 11,35]
"""
import os
import sys
import json
import glob
import math
import time
import shutil
import argparse
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BL_DIR = os.path.join(ROOT, "v2r", "blender")
BLENDER = os.environ.get("V2R_BLENDER", "/opt/unimate/blender-4.0.2-linux-x64/blender")


def run_blender(script, *args, log=None, quiet=True):
    cmd = [BLENDER, "-b", "--factory-startup", "--python", os.path.join(BL_DIR, script), "--", *args]
    if log:
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, capture_output=quiet, text=True)
        if quiet:
            for line in (r.stdout or "").splitlines():
                if line.startswith("[v2r]") or "Error" in line or "Traceback" in line:
                    print(line)
    if r.returncode != 0:
        raise SystemExit(f"blender {script} failed (rc={r.returncode}) log={log}")
    return r


def resolve_drop_props(flag, geometry_from):
    """--drop-props is on by default for a new project.  With --geometry-from the rig comes from the template
    project, so unless the flag is given explicitly the template's own setting is used (a template without
    the key was prepared with its props)."""
    if flag is not None:
        return bool(flag)
    if geometry_from:
        p = os.path.join(geometry_from, "prepare_opts.json")
        return bool(json.load(open(p)).get("drop_props")) if os.path.exists(p) else False
    return True


def cmd_prepare(a):
    a.drop_props = resolve_drop_props(a.drop_props, a.geometry_from)
    opt = {"facing": a.facing, "up": a.up, "procedural_material": a.procedural_material, "fill": a.fill,
           "panel_w": a.panel_w, "panel_h": a.panel_h, "min_seg_frac": a.min_seg, "keep_bones": a.keep_bones,
           "visual_profile": a.visual_profile, "geometry_from": a.geometry_from,
           "limits_mode": "generic" if a.generic_limits else "anatomical",
           "fist_points": a.fist_points, "offaxis_points": a.offaxis_points, "drop_props": a.drop_props}
    if a.biped:  # only written when used: older projects keep identical prepare_opts.json
        opt.update(biped=True, hinge_deg=a.hinge_deg)
    if a.drop_keypoints:
        opt["drop_keypoints"] = a.drop_keypoints
    if a.limits:
        opt["limits"] = json.load(open(a.limits))
    os.makedirs(a.project, exist_ok=True)
    run_blender("prepare.py", os.path.abspath(a.model), os.path.abspath(a.project), json.dumps(opt), quiet=False)
    from PIL import Image
    ims = [Image.open(os.path.join(a.project, f"ref_{v}.png")).convert("RGBA") for v in ("front", "side")]
    W = sum(i.width for i in ims)
    out = Image.new("RGBA", (W, ims[0].height), (200, 200, 200, 255))
    x = 0
    for i in ims:
        out.alpha_composite(i, (x, 0))
        x += i.width
    out = out.convert("RGB")
    # thin divider like the split-screen in the video
    from PIL import ImageDraw
    ImageDraw.Draw(out).line([(ims[0].width, 0), (ims[0].width, out.height)], fill=(120, 120, 120), width=2)
    out.save(os.path.join(a.project, "reference_two_views.png"))
    print("[v2r] reference picture for Seedance:", os.path.join(a.project, "reference_two_views.png"))


def cmd_inspect(a):
    run_blender("inspect_model.py", os.path.abspath(a.model), quiet=True)


def cmd_gen(a):
    out = os.path.join(a.project, "train_data")
    if a.fresh and os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    logs = os.path.join(a.project, "logs")
    os.makedirs(logs, exist_ok=True)
    per = (a.n + a.workers - 1) // a.workers
    procs = []
    t0 = time.time()
    for w in range(a.workers):
        start = a.offset + w * per
        n = min(per, a.offset + a.n - start)
        if n <= 0:
            continue
        if os.path.exists(os.path.join(out, f"meta_{start:06d}.json")):
            continue
        opt = json.dumps({"mode": "random", "n": n, "start": start, "seed": a.seed,
                          "fast_frac": a.fast_frac, "samples": a.samples, "contact_poses": a.contact_poses,
                          "visibility": a.visibility})
        cmd = [BLENDER, "-b", "--factory-startup", "--python", os.path.join(BL_DIR, "gen_poses.py"), "--",
               os.path.abspath(a.project), os.path.abspath(out), opt]
        procs.append(subprocess.Popen(cmd, stdout=open(os.path.join(logs, f"gen_{start:06d}.log"), "w"),
                                      stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    print(f"[v2r] gen: {len(procs)} workers rc={rcs} {time.time() - t0:.0f}s")
    n_meta = sum(len(json.load(open(f))) for f in glob.glob(os.path.join(out, "meta_*.json")))
    print(f"[v2r] {n_meta} labelled samples in {out}")
    if any(rcs):
        raise SystemExit(1)


def cmd_train(a):
    from v2r.train import train
    train(a.project, epochs=a.epochs, batch=a.batch, lr=a.lr, backbone=a.backbone, img=a.img,
          workers=a.workers, steps=a.steps, hidden_empty=a.hidden_empty, smear_frac=a.smear, dense=a.dense,
          dense_from=a.dense_from, grad_ckpt=a.grad_ckpt, spike_factor=a.spike_factor)


def cmd_exam(a):
    if a.regrade:
        from v2r.exam import regrade
        regrade(a.project, style=a.style)
        return
    from v2r.exam import exam
    exam(a.project, frames=a.frames, seed=a.seed, render=not a.reuse, compress=not a.clean, style=a.style)


def nonnegative_finite(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number")
    return value


def cmd_animate(a):
    from v2r.pipeline import animate
    animate(a.project, a.video, name=a.name, split=a.split, swap=a.swap, fps=a.fps,
            max_frames=a.max_frames, force=a.force, calib_mode=a.calib, solver=a.solver, tta=a.tta,
            layered=a.layered, primary_re=a.primary, limit_model=a.limit_model,
            soft_limits=({"weight": a.soft_limits, "margin_deg": a.limit_margin} if a.soft_limits is not None else None))


def cmd_stabilize(a):
    from v2r.stabilize import stabilize
    stabilize(a.project, a.source, name=a.name, cutoff_hz=a.cutoff)


def cmd_contact(a):
    from v2r.contact import contact_export
    contact_export(a.project, a.source, a.name, foot=a.foot, start_seconds=a.start,
                   fade_seconds=a.fade, reference_seconds=a.reference)


def cmd_physics(a):
    try:
        from v2r.mujoco_refine import refine_project
        dst, report = refine_project(a.project, a.source, a.name, a.profile, export=a.export)
    except ModuleNotFoundError as exc:
        if exc.name not in {'mujoco', 'numpy', 'scipy'}:
            raise
        raise SystemExit('physics requires optional packages: python -m pip install -r '
                         + os.path.join(ROOT, 'requirements-mujoco.txt')) from exc
    print(f"[v2r] MuJoCo experimental preview: {dst}; {report['edited_window_frames']}/{report['frames']} "
          f"frames in annotated windows; FBX export: {a.export}")
    if report['review_flags']:
        print('[v2r] review before use: ' + ', '.join(report['review_flags']))


def cmd_scan_surfaces(a):
    from v2r.scan_command import run
    run(a.asset, a.out, blender=a.blender or BLENDER, candidate_limit=a.candidate_limit)


def cmd_retime(a):
    from v2r.retime import retime
    extra = [int(x) for x in a.lock.split(",") if x.strip()] if a.lock else []
    skip = [x.strip() for x in a.unlock.split(",") if x.strip()] if a.unlock else []
    retime(a.project, a.source, name=a.name, target_fps=a.fps, keys=a.keys, extra_anchors=extra,
           export=not a.no_export, render=a.render, skip_ids=skip, keys_from=a.keys_from)


def main(argv=None):
    p = argparse.ArgumentParser("v2r")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("model")
    s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("prepare")
    s.add_argument("model")
    s.add_argument("project")
    s.add_argument("--facing", default="-Y", choices=["-Y", "+Y", "-X", "+X"],
                   help="look direction AFTER --up is applied; write as --facing=-Y")
    s.add_argument("--up", default="+Z", choices=["+Z", "-Z", "+Y", "-Y", "+X", "-X"],
                   help="model axis the head points to after import (model lying down -> e.g. --up=-Y); "
                        "the model is rotated so this axis becomes +Z. Write as --up=-Y")
    s.add_argument("--procedural-material", action="store_true")
    s.add_argument("--visual-profile", choices=["legacy", "soft-clean"], default="legacy",
                   help="soft-clean: broad studio light, no cast floor shadow or added shadow/dust")
    s.add_argument("--geometry-from", default=None, help="reuse exact rig/cameras from an existing project for A/B tests")
    s.add_argument("--limits", help="json {bone-regex: [[x0,x1],[y0,y1],[z0,z1]]} in degrees (overrides the rest)")
    s.add_argument("--generic-limits", action="store_true",
                   help="old fixed Euler boxes instead of per-joint anatomical ranges")
    s.add_argument("--fist-points", action="store_true",
                   help="a closed hand keeps its wrist point and one knuckle point instead of every finger point")
    s.add_argument("--offaxis-points", action="store_true",
                   help="two skin points off the bone's line on each hand and on the head (shows their twist)")
    s.add_argument("--drop-props", action=argparse.BooleanOptionalAction, default=None,
                   help="remove meshes that ride on their own root bone (a gun that is not skinned to the hand): "
                        "not rendered, no keypoints, not exported; the skeleton is unchanged.  On by default; "
                        "--no-drop-props keeps them (with --geometry-from the template's setting is the default)")
    s.add_argument("--fill", type=float, default=0.68)
    s.add_argument("--min-seg", type=float, default=0.06,
                   help="bones shorter than this fraction of the body size are folded into their parent")
    s.add_argument("--keep-bones", default=None, help="regex of bones never folded")
    s.add_argument("--biped", action="store_true",
                   help="3ds Max Biped plan: keep hip/knee/ankle/ball-of-foot keypoints and free thigh/calf/foot "
                        "bones even on short legs; Biped elbows and knees bend about one axis only")
    s.add_argument("--hinge-deg", type=float, default=1.0,
                   help="with --biped: range of the two non-bending axes of a hinge joint (degrees)")
    s.add_argument("--drop-keypoints", default=None,
                   help="regex of keypoint names never used (unreadable / off-limb points), e.g. '^Bone004'")
    s.add_argument("--panel-w", type=int, default=640)
    s.add_argument("--panel-h", type=int, default=720)
    s.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("gen")
    s.add_argument("project")
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--offset", type=int, default=0)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fast-frac", type=float, default=0.5)
    s.add_argument("--samples", type=int, default=16)
    s.add_argument("--fresh", action="store_true")
    s.add_argument("--contact-poses", action="store_true",
                   help="about a third of the poses bring both hands together or lay one hand on the body")
    s.add_argument("--visibility", default="segment", choices=["segment", "ray"],
                   help="segment: a keypoint is seen when the surface at its pixel is its own body segment; "
                        "ray: the older 'camera-to-joint ray crosses at most one surface' test")
    s.set_defaults(fn=cmd_gen)
    s = sub.add_parser("train")
    s.add_argument("project")
    s.add_argument("--epochs", type=int, default=40)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--img", type=int, default=448)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    s.add_argument("--steps", type=int, default=None,
                   help="train exactly this many optimiser steps (overrides --epochs)")
    s.add_argument("--hidden-empty", action="store_true",
                   help="keypoints hidden by the body get an empty target: the reader learns a low peak there")
    s.add_argument("--smear", type=float, default=0.0,
                   help="share of training pictures with a limb smeared into a streak, e.g. 0.3")
    s.add_argument("--dense", type=float, default=0.0,
                   help="also train the dense correspondence head with this loss weight (e.g. 1.0); needs "
                        "train_data/dense_*.npz from python -m v2r.dense_labels")
    s.add_argument("--dense-from", default=None,
                   help="two-step: start from this trained keypoint reader (best.pt), freeze it and train only the "
                        "dense head, so the keypoints read exactly as before")
    s.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="gradient checkpointing of the backbone (default ON): same results, peak GPU memory at "
                        "batch 32 about 7 GiB instead of 18, about 10-20%% slower.  --no-grad-ckpt turns it off")
    s.add_argument("--spike-factor", type=float, default=20.0,
                   help="skip optimiser steps whose gradient norm is above this many times the recent median "
                        "(corrupted GPU memory, broken batch); 0 = only skip non-finite gradients")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("exam")
    s.add_argument("project")
    s.add_argument("--frames", type=int, default=150)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--reuse", action="store_true", help="reuse the rendered exam clip")
    s.add_argument("--clean", action="store_true", help="no Seedance-like compression on the exam video")
    s.add_argument("--regrade", action="store_true",
                   help="only grade the existing out/exam/motion.npz again (no render, no solve)")
    s.add_argument("--style", default="smooth", choices=["smooth", "strike"],
                   help="strike: abrupt-stop moves graded for impact fidelity, kept in exam_strike/ "
                        "(the standard exam/ is untouched)")
    s.set_defaults(fn=cmd_exam)
    s = sub.add_parser("contact")
    s.add_argument("project")
    s.add_argument("source")
    s.add_argument("--name", required=True)
    s.add_argument("--foot", default="ankle.L")
    s.add_argument("--start", type=float, default=3.0)
    s.add_argument("--fade", type=float, default=.5)
    s.add_argument("--reference", type=float, default=4.0)
    s.set_defaults(fn=cmd_contact)
    s = sub.add_parser('scan-surfaces', help='read-only anatomy-blind scan of actual deformed meshes in an animated file')
    s.add_argument('asset', help='single animated FBX or native Blender scene')
    s.add_argument('--out', required=True, help='new directory for evidence; existing paths are refused')
    s.add_argument('--blender', help='path to Blender (otherwise V2R_BLENDER)')
    s.add_argument('--candidate-limit', type=int, default=1_200_000, help='per-sample geometry budget; overflow fails rather than truncating')
    s.set_defaults(fn=cmd_scan_surfaces)
    s = sub.add_parser('physics', help='experimental, offline MuJoCo contact refinement of an existing solve')
    s.add_argument('project')
    s.add_argument('source', help='existing source result name under project/out')
    s.add_argument('--profile', required=True, help='JSON with explicit SI scale, ground, foot proxies and plant spans')
    s.add_argument('--name', required=True, help='new sibling result; never overwrite a source or previous output')
    s.add_argument('--export', action='store_true', help='also invoke existing Blender exporter (default: motion and diagnostics only)')
    s.set_defaults(fn=cmd_physics)
    s = sub.add_parser("stabilize")
    s.add_argument("project")
    s.add_argument("source", help="existing animation result name")
    s.add_argument("--name", default=None, help="new output name; source is never overwritten")
    s.add_argument("--cutoff", type=float, default=1.5, help="half-amplitude cutoff in Hz; lower = smoother")
    s.set_defaults(fn=cmd_stabilize)
    s = sub.add_parser("retime", help="convert a result to another frame rate (e.g. 24 -> 30 for 3ds Max); "
                                      "keyframes keep their exact poses on the nearest target frame")
    s.add_argument("project")
    s.add_argument("source", help="existing animation result name (run stabilize / contact first)")
    s.add_argument("--name", default=None, help="new output name (default <source>_<fps>fps); source is never overwritten")
    s.add_argument("--fps", type=float, default=30.0, help="target frame rate")
    s.add_argument("--keys", default="detect", choices=["detect", "artist", "auto", "none"],
                   help="locked frames: keyframes_artist.json (detect: artist, else auto, else clip ends only)")
    s.add_argument("--lock", default=None, help="extra source frames to lock, comma separated, e.g. 11,35,52")
    s.add_argument("--unlock", default=None, help="keyframe ids NOT to lock, comma separated, e.g. k027,k029")
    s.add_argument("--keys-from", default=None,
                   help="take the keyframe files from this result (same frames/fps); default: the source, "
                        "else the result it was stabilized / contact-refined from")
    s.add_argument("--no-export", action="store_true", help="only write motion.npz / retime.json (no Blender)")
    s.add_argument("--render", action="store_true", help="also render the preview frames")
    s.set_defaults(fn=cmd_retime)
    s = sub.add_parser("animate")
    s.add_argument("project")
    s.add_argument("video")
    s.add_argument("--name", default=None)
    s.add_argument("--split", default="auto")
    s.add_argument("--swap", action="store_true", help="video has side view on the left")
    s.add_argument("--fps", type=float, default=None)
    s.add_argument("--max-frames", type=int, default=None)
    s.add_argument("--force", action="store_true", help="continue even if the two views disagree")
    s.add_argument("--solver", default="legacy", choices=["legacy", "temporal", "adaptive"],
                   help="temporal: reliability fusion + joint temporal solve; adaptive: experimental temporal "
                        "solve with automatic segment direction, single-view and short-gap evidence")
    s.add_argument("--calib", default="auto", choices=["auto", "off"],
                   help="frame-0 re-framing correction (video starts from the reference picture)")
    s.add_argument("--tta", type=int, default=1,
                   help="read every panel N times (shifted / zoomed a little) and average the heatmaps; "
                        "about N times slower to read, small gain with the current reader (see work/analyze/research)")
    s.add_argument("--layered", action="store_true",
                   help="experimental: solve the Biped bones first (secondary keypoints ignored), then fit the "
                        "secondary bones (hair, ...) with the Biped motion fixed")
    s.add_argument("--primary", default=None,
                   help="regex of primary bone names for --layered (default 3ds Max Biped: '^Bip\\d+( |$)')")
    s.add_argument("--limit-model", choices=["euler", "cone"], default="euler",
                   help="cone: convert the prepared rig's existing limits into swing ellipses + axial twist "
                        "where supported; hinge joints retain their Euler limits")
    s.add_argument("--soft-limits", type=nonnegative_finite, default=None, metavar="WEIGHT",
                   help="experimental: use a quadratic penalty outside each joint's range (e.g. 0.03); "
                        "limits.json reports when and by how much; omit to keep hard limits")
    s.add_argument("--limit-margin", type=nonnegative_finite, default=20.0,
                   help="with --soft-limits: extra degrees of solver range on each side (default 20, plus 25%% of the span); "
                        "locked/hinge axes are not widened")
    s.set_defaults(fn=cmd_animate)
    a = p.parse_args(argv)
    if a.cmd in GPU_COMMANDS:
        # before anything else touches the GPU: test the free memory, keep bad regions out of use for this job,
        # refuse to run on a card whose bad memory has grown (see v2r/gpuguard.py)
        from v2r.gpuguard import reserve_bad_memory
        reserve_bad_memory()
    a.fn(a)


# commands that use the GPU, here or in the Blender processes they start (the bad regions stay reserved by this
# process while its children run, so Blender cannot be given them either); the guard is skipped for the others
GPU_COMMANDS = {"train", "exam", "animate", "gen", "prepare"}


if __name__ == "__main__":
    main()
