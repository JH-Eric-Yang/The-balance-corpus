"""Convert the new-angle corpus videos from MPEG-4 Part 2 AVI to browser-playable H.264 MP4.

Browsers cannot decode MPEG-4 Part 2, so the video stream is re-encoded to H.264
(libx264, CRF 18 = visually lossless). Frame rate / timing / duration are preserved;
+faststart is set for instant browser seeking. Source files have no audio (-an).

Mirrors the input tree to an output tree with .mp4 extensions. Non-destructive:
never touches the source AVIs. Idempotent / resumable: an output whose duration
already matches the source (within tolerance) is skipped.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import subprocess
import sys
import time
from pathlib import Path

SRC_ROOT = Path("/Volumes/T7/Corpus_new_angles_oldlayout/videos")
OUT_ROOT = Path("/Volumes/T7/Corpus_new_angles_mp4/videos")
TOL = 0.15  # seconds


def duration(p: Path) -> float | None:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(p)],
        capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def convert_one(args: tuple[Path, Path, int]) -> dict:
    src, dst, threads = args
    src_dur = duration(src)
    if dst.exists():
        d = duration(dst)
        if d is not None and src_dur is not None and abs(d - src_dur) < TOL:
            return {"src": str(src), "status": "skipped"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / (dst.stem + ".partial.mp4")
    cmd = ["ffmpeg", "-nostdin", "-y", "-i", str(src),
           "-c:v", "libx264", "-crf", "18", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-threads", str(threads),
           "-movflags", "+faststart", "-an", "-f", "mp4", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        return {"src": str(src), "status": "error",
                "msg": r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "ffmpeg failed"}
    out_dur = duration(tmp)
    if out_dur is None or (src_dur is not None and abs(out_dur - src_dur) >= TOL):
        tmp.unlink()
        return {"src": str(src), "status": "error",
                "msg": f"duration mismatch src={src_dur} out={out_dur}"}
    tmp.replace(dst)
    return {"src": str(src), "status": "converted"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(SRC_ROOT))
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--jobs", type=int, default=9, help="Parallel ffmpeg processes.")
    ap.add_argument("--threads", type=int, default=2, help="x264 threads per process.")
    ap.add_argument("--limit", type=int, default=0, help="Convert at most N files (0=all).")
    args = ap.parse_args(argv)

    src_root = Path(args.src)
    out_root = Path(args.out)
    avis = sorted(src_root.rglob("*.avi"))
    if args.limit:
        avis = avis[:args.limit]
    tasks = [(p, out_root / p.relative_to(src_root).with_suffix(".mp4"), args.threads)
             for p in avis]
    total = len(tasks)
    print(f"START {total} files -> {out_root} | jobs={args.jobs} threads={args.threads} "
          f"(crf 18, libx264, +faststart)")

    done = conv = skip = err = 0
    errors: list[dict] = []
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for res in ex.map(convert_one, tasks):
            done += 1
            if res["status"] == "converted":
                conv += 1
            elif res["status"] == "skipped":
                skip += 1
            else:
                err += 1
                errors.append(res)
            if done % 50 == 0 or done == total:
                el = time.time() - t0
                rate = done / el if el else 0
                eta = (total - done) / rate / 60 if rate else 0
                print(f"PROGRESS {done}/{total} converted={conv} skipped={skip} "
                      f"errors={err} | {rate:.1f} files/s ETA {eta:.0f} min", flush=True)

    for e in errors[:40]:
        print(f"ERROR {e['src']}: {e.get('msg','')}")
    print(f"DONE total={total} converted={conv} skipped={skip} errors={err} "
          f"elapsed={ (time.time()-t0)/60:.1f} min")
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
