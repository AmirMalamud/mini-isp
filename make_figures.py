"""
Make the small README figures in docs/images/ from the pipeline outputs.

Usage (from the project root, with the virtual environment active):

    python make_figures.py

Reads output/input/ and output/waterfall/ (written by run_pipeline.py). If a
needed file is missing, it runs the pipeline for that image first.

Writes JPEGs (long side <= 1200 px) to docs/images/:
    bayer_zoom.jpg           labeled RGGB pattern (stage 1)
    <image>_pipeline.jpg     raw | demosaiced camera RGB | gray-world | oracle | ground truth
    <image>_demosaic.jpg     crops: ground truth vs. bilinear demosaic
    <image>_denoise.jpg      crops: ground truth | no denoise | best before | best after
    <image>_color.jpg        crops: ground truth | gray-world WB | oracle WB
"""

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files only; no window needs to open
import matplotlib.pyplot as plt
import numpy as np

import crops
import run_pipeline
import run_stage4
from isp import color
from run_stage2 import MAX_CODE

DOCS = Path("docs/images")
MAX_SIDE = 1200          # pixels, longest side of every figure
DPI = 100                # figure inches * DPI = pixels
JPEG = {"quality": 85}   # passed through matplotlib to Pillow's JPEG writer

# Image name -> how run_pipeline.py should be called for it.
IMAGES = {
    "input": ["--input", "data/input.jpg"],
    "waterfall": ["--input", "data/waterfall.jpg", "--max-size", "2000"],
}
NEEDED = ["stage1_raw.npy", "stage1_raw_gray.png", "stage1_crop_zoom.png",
          "stage2_camera_preview.png", "stage2_rgb.npy", "gt_camera.npy", "gt_linear.npy",
          "final_grayworld.png", "final_oracle.png", "crops.json", "stage4_best.json",
          "summary.json"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def read_rgb(path):
    """Read an 8-bit PNG as RGB floats in [0, 1] (OpenCV reads BGR)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def shrink(img, long_side):
    """Downscale so the longest side is `long_side` pixels (INTER_AREA averages)."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def to_view(camera_rgb):
    """Camera RGB -> displayable sRGB, using oracle WB + CCM.

    Used for the demosaic and denoise crops so they show natural colors
    instead of the green camera cast. The same transform is applied to every
    panel, so artifacts are compared fairly.
    """
    lin = color.apply_ccm(color.apply_wb(camera_rgb, color.wb_gains_oracle()),
                          color.ccm_from_mix())
    return color.linear_to_srgb(lin)


def save(fig, name):
    """Save a figure as JPEG, scaled so its longest side is MAX_SIDE pixels."""
    w, h = fig.get_size_inches()
    fig.set_size_inches(w * MAX_SIDE / (max(w, h) * DPI), h * MAX_SIDE / (max(w, h) * DPI))
    path = DOCS / name
    fig.savefig(path, dpi=DPI, pil_kwargs=JPEG)
    plt.close(fig)
    print(f"  wrote {path}  ({path.stat().st_size / 1024:.0f} KB)")


def crop_grid(name, crop_list, columns, title):
    """Figure with one row per crop and one column per (header, function).

    Each column is (header, f) where f(y0, x0, size) returns a displayable
    sRGB crop.
    """
    rows, cols = len(crop_list), len(columns)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.75 * rows + 0.4),
                             squeeze=False)
    for r, (label, y0, x0, size) in enumerate(crop_list):
        for c, (header, f) in enumerate(columns):
            ax = axes[r, c]
            # interpolation="nearest": show each pixel as a sharp square.
            ax.imshow(np.clip(f(y0, x0, size), 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(header, fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# Figures for one image
# ---------------------------------------------------------------------------
def pipeline_strip(name, d):
    """raw mosaic | demosaiced camera RGB | gray-world | oracle | ground truth."""
    summary = json.loads((d / "summary.json").read_text())
    gt = np.load(d / "gt_linear.npy", mmap_mode="r")
    h, w = gt.shape[:2]
    portrait = h > w
    panel = 500  # long side of each panel before the final resize

    # Shrink in linear light first, then apply the display gamma.
    gt_small = color.linear_to_srgb(shrink(np.asarray(gt), panel))
    raw_small = shrink(read_rgb(d / "stage1_raw_gray.png"), panel)
    panels = [
        ("1. Raw mosaic (10-bit)", raw_small),
        ("2. Demosaiced camera RGB", shrink(read_rgb(d / "stage2_camera_preview.png"), panel)),
        (f"3a. Gray-world WB ({summary['color_psnr']['grayworld']:.1f} dB)",
         shrink(read_rgb(d / "final_grayworld.png"), panel)),
        (f"3b. Oracle WB ({summary['color_psnr']['oracle']:.1f} dB)",
         shrink(read_rgb(d / "final_oracle.png"), panel)),
        ("Ground truth", gt_small),
    ]

    # Portrait images fit in one row of 5; landscape ones in 2 rows of 3.
    rows, cols = (1, 5) if portrait else (2, 3)
    ph, pw = panels[0][1].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * pw / 100, rows * (ph / 100 + 0.35)),
                             squeeze=False)
    for ax in axes.flat:      # .flat walks a 2D grid as one flat list
        ax.axis("off")
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save(fig, f"{name}_pipeline.jpg")


def crop_figures(name, d):
    """Demosaic, denoise and color crop comparisons."""
    raw = np.load(d / "stage1_raw.npy", mmap_mode="r")   # mmap: read only the parts we slice
    gt_cam = np.load(d / "gt_camera.npy", mmap_mode="r")
    gt_lin = np.load(d / "gt_linear.npy", mmap_mode="r")
    rgb2 = np.load(d / "stage2_rgb.npy", mmap_mode="r")
    final_gw = read_rgb(d / "final_grayworld.png")
    final_or = read_rgb(d / "final_oracle.png")
    best = json.loads((d / "stage4_best.json").read_text())
    summary = json.loads((d / "summary.json").read_text())
    h, w = raw.shape
    crop_list = crops.load_crops(d, h, w)

    def cut(img, y0, x0, size):
        return np.asarray(img[y0:y0 + size, x0:x0 + size])

    def denoised(placement):
        """Redo the best denoiser for `placement` on a padded crop of the mosaic.

        All filters only look a few pixels around each pixel, so with 16 px
        of padding the crop's center equals the full-image result, at a
        fraction of the cost and without storing more full-size images.
        """
        b = best["best"][placement]

        def f(y0, x0, size, pad=16):
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)          # stays even: y0, pad even
            yb, xb = min(y0 + size + pad, h), min(x0 + size + pad, w)
            mosaic = np.asarray(raw[ya:yb, xa:xb]).astype(np.float32) / MAX_CODE
            out = run_stage4.run_one(mosaic, placement, b["method"], b["params"])
            return to_view(out[y0 - ya:y0 - ya + size, x0 - xa:x0 - xa + size])
        return f, b

    gt_view = lambda y, x, s: color.linear_to_srgb(cut(gt_lin, y, x, s))  # noqa: E731

    crop_grid(f"{name}_demosaic.jpg", crop_list,
              [("Ground truth", gt_view),
               (f"Bilinear demosaic ({summary['demosaic_psnr']:.2f} dB)",
                lambda y, x, s: to_view(cut(rgb2, y, x, s)))],
              "Demosaicing (shown with oracle WB + CCM)")

    f_before, b_before = denoised("before")
    f_after, b_after = denoised("after")
    crop_grid(f"{name}_denoise.jpg", crop_list,
              [("Ground truth", gt_view),
               (f"No denoise\n{best['baseline_psnr']:.2f} dB",
                lambda y, x, s: to_view(cut(rgb2, y, x, s))),
               (f"Best before demosaic\n{b_before['method']}, {b_before['psnr']:.2f} dB", f_before),
               (f"Best after demosaic\n{b_after['method']}, {b_after['psnr']:.2f} dB", f_after)],
              "Denoising (shown with oracle WB + CCM)")

    crop_grid(f"{name}_color.jpg", crop_list,
              [("Ground truth", gt_view),
               (f"Gray-world WB ({summary['color_psnr']['grayworld']:.2f} dB)",
                lambda y, x, s: cut(final_gw, y, x, s)),
               (f"Oracle WB ({summary['color_psnr']['oracle']:.2f} dB)",
                lambda y, x, s: cut(final_or, y, x, s))],
              "White balance + CCM (after denoising)")

    # Self-check: the crop-based "after" result must match the full-image
    # stage 4 output wherever stage 4's winner was the "after" placement.
    if best["winner"] == "after":
        full = np.load(d / "stage4_rgb.npy", mmap_mode="r")
        label, y0, x0, size = crop_list[0]
        b = best["best"]["after"]
        pad = 16
        ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
        mosaic = np.asarray(raw[ya:y0 + size + pad, xa:x0 + size + pad]).astype(np.float32) / MAX_CODE
        out = run_stage4.run_one(mosaic, "after", b["method"], b["params"])
        diff = np.abs(out[y0 - ya:y0 - ya + size, x0 - xa:x0 - xa + size] - cut(full, y0, x0, size)).max()
        print(f"  check: crop-based denoise vs. full image, max difference {diff:.2e}")


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    for name, pipeline_args in IMAGES.items():
        d = Path("output") / name
        missing = [f for f in NEEDED if not (d / f).exists()]
        if missing:
            print(f"{d} is missing {missing}; running the pipeline for {name} ...")
            run_pipeline.main(pipeline_args + ["--output", str(d)])
        print(f"{name}:")
        pipeline_strip(name, d)
        crop_figures(name, d)

    # Stage 1 figure: the labeled RGGB zoom from the lake run.
    zoom = read_rgb(Path("output/input/stage1_crop_zoom.png"))
    fig = plt.figure(figsize=(zoom.shape[1] / DPI, zoom.shape[0] / DPI))
    fig.add_axes([0, 0, 1, 1]).imshow(zoom)   # an axes covering the whole figure
    fig.axes[0].axis("off")
    save(fig, "bayer_zoom.jpg")

    total = sum(p.stat().st_size for p in DOCS.glob("*.jpg"))
    print(f"docs/images total: {total / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
