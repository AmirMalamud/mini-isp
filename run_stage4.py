"""
Stage 4: denoising before vs. after demosaicing.

Usage (from the project root, with the virtual environment active):

    python run_stage4.py

Reads:
    output/stage1_raw.npy   10-bit RGGB mosaic from stage 1
    output/gt_camera.npy    noise-free camera RGB from stage 1 (the "ground truth")

Writes to output/:
    stage4_rgb.npy             best denoised camera RGB (float32); use it with
                               python run_stage3.py --rgb output/stage4_rgb.npy
    stage4_crop_compare.png    ground truth | no denoise | best before | best after
    stage4_best.json           all sweep results and the best settings per placement
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from isp import demosaic, denoise
import crops
from run_stage2 import MAX_CODE               # same 10-bit scaling as stage 2
from run_stage3 import save_crop_compare      # generic N-column crop figure

# The parameter sweep: (placement, method, params). For "before" the sigmas
# are on the half-resolution Bayer planes, so 0.5 there is about 1.0 at full
# resolution (see denoise.denoise_raw).
SWEEP = [
    ("before", "gaussian", {"sigma": 0.5}),
    ("before", "gaussian", {"sigma": 0.75}),
    ("before", "gaussian", {"sigma": 1.0}),
    ("after", "gaussian", {"sigma": 0.5}),
    ("after", "gaussian", {"sigma": 1.0}),
    ("after", "gaussian", {"sigma": 1.5}),
    ("before", "bilateral", {"sigma_color": 0.01, "sigma_space": 1.0}),
    ("before", "bilateral", {"sigma_color": 0.03, "sigma_space": 1.0}),
    ("before", "bilateral", {"sigma_color": 0.1, "sigma_space": 1.0}),
    ("after", "bilateral", {"sigma_color": 0.01, "sigma_space": 2.0}),
    ("after", "bilateral", {"sigma_color": 0.03, "sigma_space": 2.0}),
    ("after", "bilateral", {"sigma_color": 0.1, "sigma_space": 2.0}),
]


def format_params(placement, params):
    """Turn {'sigma': 0.5} into 'sigma=0.5', adding the full-res equivalent for raw."""
    text = ", ".join(f"{k}={v:g}" for k, v in params.items())
    if placement == "before":
        full_res = params.get("sigma", params.get("sigma_space"))
        text += f"  (~{2 * full_res:g} px full-res)"
    return text


def run_one(mosaic, placement, method, params):
    """Return the demosaiced camera RGB with denoising at the given placement."""
    if placement == "before":
        return demosaic.demosaic_bilinear(denoise.denoise_raw(mosaic, method, **params))
    return denoise.denoise_rgb(demosaic.demosaic_bilinear(mosaic), method, **params)


def main(argv=None):
    """Run stage 4. `argv`: argument list, or None for the real command line."""
    parser = argparse.ArgumentParser(description="Stage 4: denoising before vs. after demosaic")
    parser.add_argument("--raw", default="output/stage1_raw.npy")
    parser.add_argument("--gt", default="output/gt_camera.npy",
                        help="noise-free camera RGB from stage 1 (PSNR reference)")
    parser.add_argument("--output", default="output")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Inputs, scaled exactly as in run_stage2.py --------------------------
    mosaic = np.load(args.raw).astype(np.float32) / MAX_CODE
    reference = np.load(args.gt)
    h, w = mosaic.shape
    if reference.shape[:2] != (h, w):
        raise ValueError(f"{args.gt} has shape {reference.shape}, expected ({h}, {w}, 3); "
                         "re-run run_stage1.py")

    # Sanity check: splitting and merging the mosaic must be lossless.
    assert np.array_equal(denoise.merge_bayer(denoise.split_bayer(mosaic)), mosaic)

    # --- Baseline: no denoising (same as stage 2) ------------------------------
    baseline = demosaic.demosaic_bilinear(mosaic)
    p_base = demosaic.psnr(reference, np.clip(baseline, 0, 1))

    # --- Sweep -----------------------------------------------------------------
    # For each placement, keep only the best result so far, to limit memory
    # (each full-size RGB image is ~220 MB).
    rows = []
    best = {}  # placement -> (psnr, label, image)
    for placement, method, params in SWEEP:
        t0 = time.perf_counter()
        rgb = run_one(mosaic, placement, method, params)
        p = demosaic.psnr(reference, np.clip(rgb, 0, 1))
        seconds = time.perf_counter() - t0
        rows.append((placement, method, format_params(placement, params), p, seconds))
        print(f"  ran {placement:<6} {method:<9} {format_params(placement, params):<52} {seconds:5.1f} s")
        if placement not in best or p > best[placement][0]:
            best[placement] = (p, f"{method}, {format_params(placement, params)}", rgb,
                               method, params)

    # --- Results table -----------------------------------------------------------
    print(f"\n{'placement':<10} {'method':<10} {'params':<52} {'PSNR':>7} {'delta':>8}")
    print("-" * 90)
    print(f"{'none':<10} {'-':<10} {'-':<52} {p_base:7.2f}  {0:+7.2f}")
    for placement, method, params, p, _ in rows:
        print(f"{placement:<10} {method:<10} {params:<52} {p:7.2f}  {p - p_base:+7.2f}")
    print("(PSNR in dB vs. noise-free camera RGB; delta vs. no denoising)")

    # --- Save the overall best result ------------------------------------------
    winner = max(best, key=lambda k: best[k][0])  # placement with the highest PSNR
    p_win, label_win, rgb_win = best[winner][:3]
    np.save(out_dir / "stage4_rgb.npy", rgb_win.astype(np.float32))
    print(f"\nBest overall: {winner} demosaic, {label_win}: {p_win:.2f} dB "
          f"({p_win - p_base:+.2f} dB) -> stage4_rgb.npy")

    # Small JSON record of the sweep, so make_figures.py can redo the best
    # settings on small crops instead of storing more 220 MB images.
    summary = {
        "baseline_psnr": p_base,
        "winner": winner,
        "best": {pl: {"method": b[3], "params": b[4], "psnr": b[0], "label": b[1]}
                 for pl, b in best.items()},
        "sweep": [{"placement": r[0], "method": r[1], "params": r[2], "psnr": r[3]}
                  for r in rows],
    }
    (out_dir / "stage4_best.json").write_text(json.dumps(summary, indent=2))

    # --- Crop comparison ---------------------------------------------------------
    crop_list = crops.load_crops(Path(args.raw).parent, h, w)
    save_crop_compare(out_dir / "stage4_crop_compare.png",
                      [("Ground truth", reference),
                       (f"No denoise ({p_base:.2f} dB)", baseline),
                       (f"Best before ({best['before'][0]:.2f} dB)\n{best['before'][1]}",
                        best["before"][2]),
                       (f"Best after ({best['after'][0]:.2f} dB)\n{best['after'][1]}",
                        best["after"][2])],
                      crop_list)

    print(f"Saved outputs to {out_dir.resolve()}")
    return {"psnr_baseline": p_base, "psnr_best": p_win,
            "best": f"{winner} demosaic, {label_win}"}


if __name__ == "__main__":
    main()
