"""
Run the whole mini-ISP pipeline end to end for one input image.

Usage (from the project root, with the virtual environment active):

    python run_pipeline.py
    python run_pipeline.py --input data/waterfall.jpg --max-size 2000
    python run_pipeline.py --full-well 1000 --output output/input_fw1000

Order:
    stage 1  sensor simulation        (photo -> noisy 10-bit RGGB mosaic)
    stage 2  bilinear demosaic        (baseline, no denoising)
    stage 4  denoise sweep            (keeps the best result as stage4_rgb.npy)
    stage 3  WB + CCM on stage 4's result, once with gray-world WB and once
             with oracle WB

All files go to one folder, by default output/<image file name without
extension>, e.g. output/input/ for data/input.jpg. The final images are
saved as final_grayworld.png and final_oracle.png, and all numbers from the
summary as summary.json.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import run_stage1
import run_stage2
import run_stage3
import run_stage4
from isp import color, demosaic


def main(argv=None):
    """Run all stages. `argv`: argument list, or None for the real command line."""
    parser = argparse.ArgumentParser(description="Run the full mini-ISP pipeline on one image")
    parser.add_argument("--input", default="data/input.jpg")
    parser.add_argument("--output", default=None,
                        help="output folder (default: output/<input file stem>)")
    parser.add_argument("--max-size", type=int, default=None,
                        help="downscale so the long side is at most N pixels (default: no downscaling)")
    parser.add_argument("--full-well", type=float, default=10000.0,
                        help="electrons at full scale (lower = noisier)")
    parser.add_argument("--read-noise", type=float, default=3.0,
                        help="read noise standard deviation, in electrons")
    args = parser.parse_args(argv)

    # Path("data/waterfall.jpg").stem is "waterfall": the name without folder or extension.
    out = Path(args.output) if args.output else Path("output") / Path(args.input).stem
    out.mkdir(parents=True, exist_ok=True)

    # Each stage's main() takes the same arguments as on the command line,
    # as a list of strings. str() converts the Path objects to text.
    def path(name):
        return str(out / name)

    print("=" * 30, "Stage 1: sensor simulation", "=" * 30)
    s1_args = ["--input", args.input, "--output", str(out),
               "--full-well", str(args.full_well), "--read-noise", str(args.read_noise)]
    if args.max_size:
        s1_args += ["--max-size", str(args.max_size)]
    run_stage1.main(s1_args)

    print("\n" + "=" * 30, "Stage 2: demosaic", "=" * 30)
    s2 = run_stage2.main(["--raw", path("stage1_raw.npy"), "--gt", path("gt_camera.npy"),
                          "--output", str(out)])

    print("\n" + "=" * 30, "Stage 4: denoise sweep", "=" * 30)
    s4 = run_stage4.main(["--raw", path("stage1_raw.npy"), "--gt", path("gt_camera.npy"),
                          "--output", str(out)])

    s3 = {}
    for wb in ("grayworld", "oracle"):
        print("\n" + "=" * 30, f"Stage 3: color ({wb} WB, on denoised RGB)", "=" * 30)
        s3[wb] = run_stage3.main(["--wb", wb, "--rgb", path("stage4_rgb.npy"),
                                  "--gt", path("gt_linear.npy"), "--output", str(out)])
        # Keep a clearly named copy of each final image (denoise + color).
        shutil.copyfile(out / f"stage3_{wb}.png", out / f"final_{wb}.png")

    # --- For comparison: color processing WITHOUT denoising -------------------
    # Same WB + CCM, applied to stage 2's output. Shows how much the denoiser
    # helps once the color stage has amplified the noise.
    rgb2 = np.load(out / "stage2_rgb.npy")
    gt_linear = np.load(out / "gt_linear.npy")
    ccm = color.ccm_from_mix()
    no_denoise = {
        name: demosaic.psnr(gt_linear, run_stage3.process(rgb2, g, ccm))
        for name, g in [("grayworld", color.wb_gains_grayworld(rgb2)),
                        ("oracle", color.wb_gains_oracle())]
    }
    del rgb2, gt_linear  # free ~440 MB before printing the summary

    # --- Summary -------------------------------------------------------------
    # Both stage 3 runs compute PSNR and gains for both WB methods; the
    # numbers are identical, so we read them from the first run.
    psnr3 = s3["grayworld"]["psnr"]
    gains = s3["grayworld"]["gains"]

    # Save every number in the summary, so the README can quote real results.
    summary = {
        "input": args.input, "max_size": args.max_size,
        "full_well": args.full_well, "read_noise": args.read_noise,
        "demosaic_psnr": s2["psnr"], "demosaic_psnr_noise_free": s2["psnr_clean"],
        "denoise_best_psnr": s4["psnr_best"], "denoise_best": s4["best"],
        "color_psnr": psnr3, "color_psnr_no_denoise": no_denoise,
        # .tolist() turns a NumPy array into a plain Python list for JSON.
        "wb_gains": {name: g.tolist() for name, g in gains.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 30, "Summary", "=" * 30)
    print(f"input: {args.input}   output: {out}   "
          f"full well: {args.full_well:g} e-   read noise: {args.read_noise:g} e-")
    print(f"\n{'demosaic':>10} | {'best denoise':>12} | {'gray-world':>10} | {'oracle':>10}"
          f" |  best denoise method")
    print(f"{s2['psnr']:10.2f} | {s4['psnr_best']:12.2f} | {psnr3['grayworld']:10.2f} | "
          f"{psnr3['oracle']:10.2f} |  {s4['best']}")
    print("(PSNR in dB. Demosaic and denoise: vs. noise-free camera RGB."
          " Gray-world and oracle: vs. noise-free linear sRGB, after WB + CCM.)")
    print(f"Without denoising: gray-world {no_denoise['grayworld']:.2f} dB, "
          f"oracle {no_denoise['oracle']:.2f} dB")

    print("\nWB gains        R       G       B")
    for name, g in gains.items():
        print(f"  {name:<10} {g[0]:7.3f} {g[1]:7.3f} {g[2]:7.3f}")

    print("\nFinal images:")
    for wb in ("grayworld", "oracle"):
        print(f"  {out / f'final_{wb}.png'}")
    print(f"Numbers: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
