"""Command line:
    python -m portrait_ai analyze <photo-or-video> [options]
    python -m portrait_ai edit <photo> [--retouch 0.6 --smile 0.3 ...]
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="portrait_ai", description="Anatomy-aware portrait analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="map facial muscles, emotions and pose in a photo or video")
    a.add_argument("input")
    a.add_argument("-o", "--out", default="output", help="output folder (default: output)")
    a.add_argument("--seg", action="store_true", help="add segmentation tint (always on for photos)")
    a.add_argument("--no-seg", action="store_true", help="photos: skip segmentation")
    a.add_argument("--seg-every", type=int, default=10, help="video: segment every N frames")
    a.add_argument("--no-pose", action="store_true", help="skip body pose")
    a.add_argument("--max-side", type=int, default=None, help="downscale longest side (default 1280 photo / 720 video)")
    a.add_argument("--max-seconds", type=float, default=None, help="video: only the first N seconds")
    a.add_argument("--raw", action="store_true", help="video: no temporal smoothing")

    e = sub.add_parser("edit", help="anatomy-aware photo edits, verified by re-measuring the result")
    e.add_argument("input")
    e.add_argument("-o", "--out", default=None, help="output image (default: output/<name>_edited.png)")
    e.add_argument("--retouch", type=float, default=0.0, help="skin smoothing 0..1 (keeps pores and expression lines)")
    e.add_argument("--remove-dark-spots", action="store_true", help="also remove moles/freckles")
    e.add_argument("--smooth-expression-lines", action="store_true", help="retouch active-muscle wrinkles too")
    e.add_argument("--smile", type=float, default=0.0, help="-1..1 lip-corner pull (AU12); adds cheek raise unless --posed")
    e.add_argument("--posed", action="store_true", help="smile without cheek raise (no AU6)")
    e.add_argument("--au", action="append", default=[], metavar="AU=AMOUNT", help="direct muscle edit, e.g. --au AU1=0.3")
    e.add_argument("--intensify", choices=["happiness", "sadness", "surprise", "fear", "anger", "disgust"])
    e.add_argument("--intensify-amount", type=float, default=0.4)
    e.add_argument("--slim", type=float, default=0.0, help="jaw narrowing 0..1")
    e.add_argument("--eyes", type=float, default=0.0, help="eye clarity 0..1")
    e.add_argument("--teeth", type=float, default=0.0, help="teeth whitening 0..1")
    e.add_argument("--bg-blur", type=float, default=0.0, help="background blur 0..1")
    e.add_argument("--pro-retouch", type=float, default=0.0, help="learned professional retouch 0..1 (needs models/retouch_unet.onnx)")

    v = sub.add_parser("edit-video", help="temporally consistent video edits (keeps the audio)")
    v.add_argument("input")
    v.add_argument("-o", "--out", default=None)
    v.add_argument("--retouch", type=float, default=0.0)
    v.add_argument("--smile", type=float, default=0.0)
    v.add_argument("--posed", action="store_true")
    v.add_argument("--au", action="append", default=[], metavar="AU=AMOUNT")
    v.add_argument("--slim", type=float, default=0.0)
    v.add_argument("--eyes", type=float, default=0.0)
    v.add_argument("--teeth", type=float, default=0.0)
    v.add_argument("--bg-blur", type=float, default=0.0)
    v.add_argument("--pro-retouch", type=float, default=0.0, help="learned professional retouch 0..1 (needs models/retouch_unet.onnx)")
    v.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "edit":
        return run_edit(args)
    if args.cmd == "edit-video":
        return run_edit_video(args)

    from .analyze import VIDEO_EXT, analyze
    src = Path(args.input)
    if not src.exists():
        sys.exit(f"Not found: {src}")
    is_video = src.suffix.lower() in VIDEO_EXT
    kw = {"pose": not args.no_pose}
    if args.max_side:
        kw["max_side"] = args.max_side
    if is_video:
        kw.update(seg=args.seg, seg_every=args.seg_every, max_seconds=args.max_seconds, smooth=not args.raw)
    else:
        kw["seg"] = not args.no_seg
    res = analyze(src, args.out, **kw)

    out = Path(args.out)
    print(f"\nWrote to {out.resolve()}:")
    for f in sorted(out.glob(f"{src.stem}_*")):
        print("  ", f.name)
    if is_video:
        s = res["summary"]
        print(f"\nFace found in {s.get('face_frames', 0)}/{res['frames']} frames")
        if s.get("clip_emotion_learned"):
            top = list(s["clip_emotion_learned"].items())[:3]
            print("Clip emotion (learned model):", ", ".join(f"{k} {v:.0%}" for k, v in top))
        if s.get("emotion_share"):
            print("Per-frame dominant emotion share:", json.dumps(s["emotion_share"]))
            busiest = sorted(s["action_units"].items(), key=lambda kv: -len(kv[1]["events"]))[:5]
            for code, d in busiest:
                if d["events"]:
                    print(f"  {code} {d['name']:<22} {len(d['events'])} actions, peak {d['peak']:.2f}")
    else:
        fr = res["frame"].get("face")
        if fr:
            top = sorted(fr["emotions"].items(), key=lambda kv: -kv[1])[:3]
            print("\nTop emotions:", ", ".join(f"{k} {v:.2f}" for k, v in top))
            if fr["smile_genuineness"] is not None:
                print(f"Smile genuineness (AU6 vs AU12): {fr['smile_genuineness']:.0%}")


def run_edit(args):
    import cv2
    import numpy as np
    from .edits.editor import EditRecipe, PortraitEditor
    src = Path(args.input)
    bgr = cv2.imread(str(src))
    if bgr is None:
        sys.exit(f"Cannot read {src}")
    expr = {}
    for item in args.au:
        k, v = item.split("=")
        expr[k.strip().upper()] = float(v)
    recipe = EditRecipe(retouch=args.retouch, remove_dark_spots=args.remove_dark_spots,
                        keep_expression=0.0 if args.smooth_expression_lines else 0.85,
                        smile=args.smile, genuine=not args.posed, expression=expr,
                        intensify=args.intensify, intensify_amount=args.intensify_amount,
                        slim=args.slim, eyes=args.eyes, teeth=args.teeth, bg_blur=args.bg_blur,
                        pro_retouch=args.pro_retouch)
    ed = PortraitEditor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res = ed.edit(recipe)
    out = Path(args.out) if args.out else Path("output") / f"{src.stem}_edited.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(res.image, cv2.COLOR_RGB2BGR))
    cmp = np.hstack([bgr, cv2.cvtColor(res.image, cv2.COLOR_RGB2BGR)])
    cv2.imwrite(str(out.with_name(out.stem + "_compare.jpg")), cmp, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out.with_name(out.stem + "_report.json").write_text(json.dumps(res.report, indent=1))
    print(f"Wrote {out}, {out.stem}_compare.jpg, {out.stem}_report.json")
    v = res.report.get("verify", {})
    for code, d in v.get("requested", {}).items():
        print(f"  {code}: asked {d['asked']:+.2f}  shape {d['before']:.2f} -> {d['after']:.2f}  "
              f"(learned {d['learned_before']:.2f} -> {d['learned_after']:.2f})  {'OK' if d['ok'] else 'NOT VISIBLE'}")
    if v.get("drift"):
        print("  other muscles that changed:", v["drift"])
    if "retouch" in res.report:
        r = res.report["retouch"]
        print(f"  retouch: {r.get('blemishes', 0)} spots removed, skin texture kept {r['texture_kept']:.0%}")
    if "outside_face_max_change" in v:
        print(f"  pixels outside the face changed by at most {v['outside_face_max_change']}")


def run_edit_video(args):
    from .edits.editor import EditRecipe
    from .video import edit_video
    expr = {k.strip().upper(): float(v) for k, v in (item.split("=") for item in args.au)}
    recipe = EditRecipe(retouch=args.retouch, smile=args.smile, genuine=not args.posed, expression=expr,
                        slim=args.slim, eyes=args.eyes, teeth=args.teeth, bg_blur=args.bg_blur,
                        pro_retouch=args.pro_retouch)
    src = Path(args.input)
    out = Path(args.out) if args.out else Path("output") / f"{src.stem}_edited.mp4"
    st = edit_video(src, out, recipe, max_seconds=args.max_seconds)
    print(f"Wrote {out} ({st['seconds']} s, {st['processing_fps']} fps processing, audio "
          f"{'copied' if st['audio_copied'] else 'NOT copied'})")
    if st.get("flicker_ratio") is not None:
        print(f"  flicker in face region: original {st['flicker_original']}, edited {st['flicker_edited']} "
              f"(ratio {st['flicker_ratio']}; 1.0 = no added flicker)")


if __name__ == "__main__":
    main()
