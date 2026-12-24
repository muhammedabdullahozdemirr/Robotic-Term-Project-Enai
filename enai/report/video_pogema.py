import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

import enai.report.fig_pogema as fp
import enai.base.replay as rp
from enai.report.methods import LABELS, trajectory
from pogema.svg_animation.animation_drawer import AnimationConfig

FONT = "/System/Library/Fonts/Helvetica.ttc"


def rasterize(svgs, out, size):
    for i in range(0, len(svgs), 40):
        subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(out), *map(str, svgs[i:i + 40])],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return [out / f"{p.name}.png" for p in svgs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="warehouse")
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["B1", "M1"], choices=list(LABELS))
    p.add_argument("--out", default=str(fp.OUT))
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--rho", default="0.05")
    p.add_argument("--fps", type=float, default=4)
    p.add_argument("--size", type=int, default=900)
    p.add_argument("--check_dir", default=None)
    a = p.parse_args()
    fp.enable_anim()
    algo = rp.load_algo()
    sc = rp.load_scenario(a.n, a.seed, a.suite)
    broken, t0, T = set(sc["broken"][a.rho]), sc["t0"], sc["max_steps"]
    envs = {}
    for m in a.methods:
        fp._envs.clear()
        trajectory(algo, sc, sorted(broken), m, a.stream)
        envs[m] = fp._envs[-1]
    tmp = Path(tempfile.mkdtemp())
    svgs = {m: [] for m in envs}
    for k in range(T + 1):
        col = {i: fp.BROKEN if (i in broken and k >= t0) else fp.HEALTHY for i in range(a.n)}
        for m, env in envs.items():
            f = tmp / f"{m}_{k:03d}.svg"
            f.write_text(fp.svg(env, broken, AnimationConfig(static_frame_idx=k), T, col))
            svgs[m].append(f)
    pngs = {m: rasterize(svgs[m], tmp, a.size) for m in svgs}
    first = Image.open(pngs[a.methods[0]][0]).convert("RGB")
    box = ImageChops.difference(first, Image.new("RGB", first.size, "white")).getbbox()
    pw, ph = box[2] - box[0], box[3] - box[1]
    pad, top, bottom = 30, 70, 90
    M = len(a.methods)
    W, H = M * pw + (M + 1) * pad, ph + top + bottom
    W, H = W + W % 2, H + H % 2
    big, small = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 28)
    frames = tmp / "frames"
    frames.mkdir()
    for k in range(T + 1):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        for j, m in enumerate(a.methods):
            x = pad + j * (pw + pad)
            im.paste(Image.open(pngs[m][k]).convert("RGB").crop(box), (x, top))
            d.text((x + pw // 2, top // 2), LABELS[m], font=big, fill="black", anchor="mm")
        note = f"step {k}" + ("   |   red: broken robots (from step %d)" % t0 if k >= t0 else "")
        d.text((W // 2, top + ph + bottom // 2), note, font=small, fill="black", anchor="mm")
        im.save(frames / f"{k:03d}.png")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out = Path(a.out) / f"pogema_{a.suite}_N{a.n}_seed{a.seed:03d}_rho{a.rho}_s{a.stream}_{'-'.join(a.methods)}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(frames / "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", str(out)], check=True)
    if a.check_dir:
        for k in (t0 - 1, t0, T):
            shutil.copy(frames / f"{k:03d}.png", Path(a.check_dir) / f"frame_{k:03d}.png")
    shutil.rmtree(tmp)
    print(out, f"{W}x{H}", f"{(T + 1) / a.fps:.1f}s")


if __name__ == "__main__":
    main()
