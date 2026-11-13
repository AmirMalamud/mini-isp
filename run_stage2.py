"""
Stage 2: bilinear demosaicing.

Usage (from the project root, with the virtual environment active):

    python run_stage2.py

Reads:
    output/stage1_raw.npy   10-bit RGGB mosaic from stage 1
    output/gt_camera.npy    noise-free camera RGB from stage 1 (the "ground truth")

Writes to output/:
    stage2_camera_preview.png  the demosaiced camera RGB, gamma only, no white
                               balance (so the sensor's green cast is visible)
    stage2_crop_compare.png    zoomed crops: ground truth vs. demosaiced
    stage2_rgb.npy             the demosaiced camera RGB (float32), input for stage 3
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files only; no window needs to open
import matplotlib.pyplot as plt
import numpy as np

from isp import demosaic, sensor

BITS = 10
MAX_CODE = (1 << BITS) - 1

# Crops to compare: (label, top row, left column, size). The positions are
# for the 5712x3213 lake photo in data/input.jpg. Keep them even so each
# crop starts on an R pixel of the RGGB pattern.
CROPS = [
    ("Horizon / shoreline", 1836, 3000, 48),
    ("Grass", 3000, 4400, 48),
]


def save_crop_compare(path, reference, result, crops):
    """Save one row per crop: [original | demosaiced], both enlarged."""
    fig, axes = plt.subplots(len(crops), 2, figsize=(10, 5 * len(crops)),
                             squeeze=False)  # always return a 2D grid of axes
    for row, (label, y0, x0, size) in enumerate(crops):
        for col, (title, img) in enumerate([("Ground truth (noise-free)", reference),
                                            ("Bilinear demosaic", result)]):
            crop = img[y0:y0 + size, x0:x0 + size]
            ax = axes[row, col]
            # interpolation="nearest" shows each pixel as a sharp square, so
            # zipper and false-color artifacts aren't smoothed away.
            ax.imshow(sensor.linear_to_srgb(crop), interpolation="nearest")
            ax.set_title(f"{label}: {title}\n{size}x{size} px at (row {y0}, col {x0})")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    """Run stage 2. `argv`: argument list, or None for the real command line."""
    parser = argparse.ArgumentParser(description="Stage 2: bilinear demosaic")
    parser.add_argument("--raw", default="output/stage1_raw.npy")
    parser.add_argument("--gt", default="output/gt_camera.npy",
                        help="noise-free camera RGB from stage 1 (PSNR reference)")
    parser.add_argument("--output", default="output")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load the raw mosaic and convert 10-bit codes back to [0, 1] -------
    raw = np.load(args.raw)
    mosaic = raw.astype(np.float32) / MAX_CODE
    h, w = mosaic.shape
    print(f"raw mosaic      {raw.shape} {raw.dtype}, codes [{raw.min()}, {raw.max()}]")

    # --- Load the noise-free ground truth saved by stage 1 ------------------
    # The mosaic was sampled from camera RGB (after the sensor color model),
    # so that's what the demosaiced result should be compared against.
    # Stage 1 already cropped it to the mosaic size.
    reference = np.load(args.gt)
    if reference.shape[:2] != (h, w):
        raise ValueError(f"{args.gt} has shape {reference.shape}, expected ({h}, {w}, 3); "
                         "re-run run_stage1.py")

    # --- Demosaic ---------------------------------------------------------
    rgb = demosaic.demosaic_bilinear(mosaic)
    print(f"demosaiced      {rgb.shape} {rgb.dtype}")

    # --- Quality ----------------------------------------------------------
    # 1) The real pipeline: noise + 10-bit quantization + demosaic errors.
    p_full = demosaic.psnr(reference, np.clip(rgb, 0, 1))
    # 2) For comparison: demosaic a *clean* mosaic, so the only error left
    #    is from interpolation. The gap between the two numbers shows how
    #    much of the error is sensor noise rather than demosaicing.
    clean_rgb = demosaic.demosaic_bilinear(sensor.make_bayer_rggb(reference))
    p_clean = demosaic.psnr(reference, clean_rgb)
    print(f"PSNR vs. noise-free camera RGB:      {p_full:.2f} dB")
    print(f"  (demosaic of a noise-free mosaic:  {p_clean:.2f} dB, interpolation error only)")

    # --- Save outputs -------------------------------------------------------
    # Unclipped float32 data for stage 3 (white balance can bring values
    # slightly above 1 back into range, so we keep them).
    np.save(out_dir / "stage2_rgb.npy", rgb.astype(np.float32))

    # Camera RGB with only the display gamma applied: no white balance or
    # color correction yet, so the sensor's green cast is visible.
    display = sensor.linear_to_srgb(rgb)
    img8 = (display * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(out_dir / "stage2_camera_preview.png"),
                cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))  # OpenCV writes BGR

    # Skip crops that don't fit, e.g. when running on a different photo.
    crops = [c for c in CROPS if c[1] + c[3] <= h and c[2] + c[3] <= w]
    if crops:
        save_crop_compare(out_dir / "stage2_crop_compare.png", reference, rgb, crops)
    else:
        print("note: crop positions are outside this image; skipped crop figure")

    print(f"Saved outputs to {out_dir.resolve()}")
    return {"psnr": p_full, "psnr_clean": p_clean}


if __name__ == "__main__":
    main()
