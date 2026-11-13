"""
Stage 3: color processing (white balance + color correction matrix).

Usage (from the project root, with the virtual environment active):

    python run_stage3.py                  # gray-world white balance
    python run_stage3.py --wb oracle      # perfect white balance, for comparison
    python run_stage3.py --tonemap        # also apply a global tone curve

Reads:
    output/stage2_rgb.npy   demosaiced camera RGB from stage 2
    output/gt_linear.npy    noise-free linear sRGB from stage 1 (the "ground truth")

Writes to output/:
    stage3_<wb>.png            final sRGB image (stage3_<wb>_tonemap.png with --tonemap)
    stage3_crop_compare.png    zoomed crops: ground truth vs. gray world vs. oracle
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files only; no window needs to open
import matplotlib.pyplot as plt
import numpy as np

from isp import color, demosaic
from run_stage2 import CROPS  # same crop positions as stage 2


def process(rgb, gains, ccm):
    """White balance, then color correction. Returns linear sRGB in [0, 1]."""
    return color.apply_ccm(color.apply_wb(rgb, gains), ccm)


def save_crop_compare(path, images, crops):
    """Save one row per crop, one column per (title, linear image) pair."""
    fig, axes = plt.subplots(len(crops), len(images),
                             figsize=(5 * len(images), 5 * len(crops)),
                             squeeze=False)  # always return a 2D grid of axes
    for row, (label, y0, x0, size) in enumerate(crops):
        for col, (title, img) in enumerate(images):
            crop = img[y0:y0 + size, x0:x0 + size]
            ax = axes[row, col]
            ax.imshow(color.linear_to_srgb(crop), interpolation="nearest")
            ax.set_title(f"{label}: {title}\n{size}x{size} px at (row {y0}, col {x0})")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    """Run stage 3. `argv`: argument list, or None for the real command line."""
    parser = argparse.ArgumentParser(description="Stage 3: white balance + CCM")
    parser.add_argument("--wb", choices=["grayworld", "oracle"], default="grayworld",
                        help="white-balance method for the saved image")
    parser.add_argument("--tonemap", action="store_true",
                        help="apply a global Reinhard tone curve before gamma")
    parser.add_argument("--rgb", default="output/stage2_rgb.npy")
    parser.add_argument("--gt", default="output/gt_linear.npy",
                        help="noise-free linear sRGB from stage 1 (PSNR reference)")
    parser.add_argument("--output", default="output")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb = np.load(args.rgb)
    reference = np.load(args.gt)
    if reference.shape != rgb.shape:
        raise ValueError(f"{args.gt} has shape {reference.shape}, expected {rgb.shape}; "
                         "re-run run_stage1.py and run_stage2.py")
    print(f"camera RGB      {rgb.shape} {rgb.dtype}")

    # --- White-balance gains: both methods, side by side --------------------
    gains = {"grayworld": color.wb_gains_grayworld(rgb),
             "oracle": color.wb_gains_oracle()}
    print("\nWB gains        R       G       B")
    for name, g in gains.items():
        mark = "  <- used" if name == args.wb else ""
        print(f"  {name:<10} {g[0]:7.3f} {g[1]:7.3f} {g[2]:7.3f}{mark}")

    # --- Color correction matrix ------------------------------------------
    ccm = color.ccm_from_mix()
    print("\nCCM = inv(M_MIX)                    row sum")
    for row in ccm:
        print(f"  [{row[0]:7.3f} {row[1]:7.3f} {row[2]:7.3f} ]     {row.sum():.3f}")

    # --- Process with both WB methods (needed for the comparison figure) ----
    results = {name: process(rgb, g, ccm) for name, g in gains.items()}

    # --- Quality: PSNR in linear space after WB + CCM ----------------------
    psnrs = {name: demosaic.psnr(reference, img) for name, img in results.items()}
    print("\nPSNR vs. noise-free linear sRGB (after WB + CCM):")
    for name, p in psnrs.items():
        mark = "  <- used" if name == args.wb else ""
        print(f"  {name:<10} {p:6.2f} dB{mark}")

    # --- Final image -------------------------------------------------------
    final = results[args.wb]
    suffix = ""
    if args.tonemap:
        final = color.tonemap(final)
        suffix = "_tonemap"
    srgb8 = (color.linear_to_srgb(final) * 255 + 0.5).astype(np.uint8)
    out_path = out_dir / f"stage3_{args.wb}{suffix}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(srgb8, cv2.COLOR_RGB2BGR))  # OpenCV writes BGR

    # --- Crop comparison (no tone mapping, so all three are comparable) ------
    h, w = rgb.shape[:2]
    crops = [c for c in CROPS if c[1] + c[3] <= h and c[2] + c[3] <= w]
    if crops:
        save_crop_compare(out_dir / "stage3_crop_compare.png",
                          [("Ground truth", reference),
                           ("Gray-world WB + CCM", results["grayworld"]),
                           ("Oracle WB + CCM", results["oracle"])],
                          crops)
    else:
        print("note: crop positions are outside this image; skipped crop figure")

    print(f"\nSaved {out_path.name} and stage3_crop_compare.png to {out_dir.resolve()}")
    return {"psnr": psnrs, "gains": gains}


if __name__ == "__main__":
    main()
