"""
Stage 1: simulate a camera sensor from a normal photo.

Usage (from the project root, with the virtual environment active):

    python run_stage1.py
    python run_stage1.py --input path/to/photo.jpg --full-well 2000 --read-noise 5

Writes to output/:
    stage1_raw_gray.png      the 10-bit mosaic shown as a grayscale image
    stage1_raw_colored.png   each pixel tinted by the color of its filter
    stage1_crop_zoom.png     a zoomed-in crop with the 2x2 RGGB pattern labeled
    stage1_raw.npy           the actual 10-bit raw data, for the next stages
    crops.json               crop positions for the comparison figures (see crops.py)
    gt_linear.npy            clean ground truth: linear sRGB (no mosaic, no noise)
    gt_camera.npy            clean ground truth: camera RGB, after the sensor color model

Use --no-color-cast to skip the sensor color model (then gt_camera == gt_linear).
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files only; no window needs to open
import matplotlib.pyplot as plt
import numpy as np

import crops
from isp import sensor

BITS = 10
MAX_CODE = (1 << BITS) - 1  # 1023


def to_display(linear):
    """Prepare linear [0, 1] values for viewing on a screen.

    Raw sensor data is linear, so viewed directly it looks very dark (most
    of a typical scene sits in the low values). For display only, we
    re-apply the sRGB gamma curve, the inverse of sensor.srgb_to_linear.
    The saved .npy raw data is not affected.
    """
    return sensor.linear_to_srgb(linear)


def save_rgb(path, rgb01):
    """Save an RGB float image in [0, 1] as an 8-bit PNG."""
    img8 = (np.clip(rgb01, 0, 1) * 255 + 0.5).astype(np.uint8)
    # OpenCV expects BGR order when writing, so swap back.
    cv2.imwrite(str(path), cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))


def colorize_mosaic(raw01):
    """Turn the 1-channel mosaic into RGB with each pixel in its filter's color.

    An R pixel with value v becomes (v, 0, 0), a G pixel (0, v, 0), and a
    B pixel (0, 0, v). This shows what the sensor actually "sees".
    """
    h, w = raw01.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)  # all black, like calloc()
    # Same strided-slicing trick as in sensor.make_bayer_rggb, in reverse:
    # copy each filter position into its own color channel.
    rgb[0::2, 0::2, 0] = raw01[0::2, 0::2]  # R
    rgb[0::2, 1::2, 1] = raw01[0::2, 1::2]  # G
    rgb[1::2, 0::2, 1] = raw01[1::2, 0::2]  # G
    rgb[1::2, 1::2, 2] = raw01[1::2, 1::2]  # B
    return rgb


def save_crop_zoom(path, raw_codes, colored_display, size=8):
    """Save a zoomed crop around the image center, labeling each pixel.

    `size` must be even so the crop holds whole 2x2 tiles.
    """
    h, w = raw_codes.shape
    # Start at an even row and column, so the crop's top-left pixel is R.
    # `// 2 * 2` is integer division followed by multiplication, which
    # rounds down to an even number (like `(n / 2) * 2` with C ints).
    y0 = (h // 2 - size // 2) // 2 * 2
    x0 = (w // 2 - size // 2) // 2 * 2

    # 2-D slicing takes a rectangular sub-block (a view, not a copy).
    crop_rgb = colored_display[y0:y0 + size, x0:x0 + size]
    crop_codes = raw_codes[y0:y0 + size, x0:x0 + size]
    crop_cmap = sensor.bayer_channel_map((size, size))

    fig, ax = plt.subplots(figsize=(7, 7))
    # interpolation="nearest" draws each pixel as a sharp square instead of
    # blurring between neighbors.
    ax.imshow(crop_rgb, interpolation="nearest")

    letters = "RGB"
    for y in range(size):        # A plain Python loop is fine here, since
        for x in range(size):    # it only visits size*size = 64 pixels.
            ax.text(x, y, f"{letters[crop_cmap[y, x]]}\n{crop_codes[y, x]}",
                    ha="center", va="center", fontsize=9, color="white",
                    fontweight="bold")

    # Thin grid lines between pixels, and thicker lines around each 2x2 tile.
    for i in range(size + 1):
        lw = 2.5 if i % 2 == 0 else 0.5
        ax.axhline(i - 0.5, color="white", linewidth=lw)
        ax.axvline(i - 0.5, color="white", linewidth=lw)

    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.set_xticklabels(range(x0, x0 + size))
    ax.set_yticklabels(range(y0, y0 + size))
    ax.set_title(f"RGGB mosaic, {size}x{size} crop at (row {y0}, col {x0})\n"
                 f"letter = filter color, number = 10-bit raw value")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    """Run stage 1. `argv` is a list of command-line style arguments, e.g.
    ["--input", "x.jpg"]; None means "use the real command line" (sys.argv).
    This lets run_pipeline.py call main() directly instead of starting a
    new Python process."""
    parser = argparse.ArgumentParser(description="Stage 1: sensor simulation")
    parser.add_argument("--input", default="data/input.jpg")
    parser.add_argument("--max-size", type=int, default=None,
                        help="downscale so the long side is at most this many pixels")
    parser.add_argument("--output", default="output")
    parser.add_argument("--full-well", type=float, default=10000.0,
                        help="electrons at full scale (lower = noisier)")
    parser.add_argument("--read-noise", type=float, default=3.0,
                        help="read noise standard deviation, in electrons")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for reproducible noise")
    parser.add_argument("--no-color-cast", action="store_true",
                        help="skip the sensor color model (mosaic linear sRGB directly)")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)  # like `mkdir -p`

    # --- The five sensor-simulation steps -------------------------------
    img = sensor.load_image(args.input)
    print(f"1. loaded      {img.shape} {img.dtype}, range [{img.min():.3f}, {img.max():.3f}]")

    h, w = img.shape[:2]
    if args.max_size and max(h, w) > args.max_size:
        scale = args.max_size / max(h, w)
        # cv2.resize takes (width, height), the opposite of NumPy's (rows, cols).
        # INTER_AREA averages all source pixels that fall into each output
        # pixel, which is the right choice for shrinking (it avoids aliasing).
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
        print(f"   downscaled  to {img.shape} (--max-size {args.max_size})")

    linear = sensor.srgb_to_linear(img)
    print(f"2. linearized  mean {img.mean():.3f} -> {linear.mean():.3f} (linear is darker)")

    if args.no_color_cast:
        camera = linear
        print("2b. color      skipped (--no-color-cast)")
    else:
        camera = sensor.apply_sensor_color(linear)
    # reshape(-1, 3) views the (H, W, 3) image as an (H*W, 3) table, one row
    # per pixel (-1 = "work out this size"), so mean(axis=0) gives one mean
    # per channel: [mean R, mean G, mean B].
    # dtype=np.float64: the sum runs over ~18 million pixels, and a float32
    # accumulator has only a 24-bit mantissa (about 7 significant digits).
    # Once the running sum is in the millions, each new value of ~0.3 is
    # rounded to the sum's coarse resolution, so low bits are lost on every
    # addition and the error builds up. A double accumulator (53 bits) avoids
    # that; it's like summing into `double` instead of `float` in C.
    mean_before = linear.reshape(-1, 3).mean(axis=0, dtype=np.float64)
    mean_after = camera.reshape(-1, 3).mean(axis=0, dtype=np.float64)
    print(f"2b. channel means (R, G, B): before {np.round(mean_before, 3)}"
          f" -> after {np.round(mean_after, 3)}")

    mosaic = sensor.make_bayer_rggb(camera)
    print(f"3. mosaic      {mosaic.shape} single channel")

    noisy = sensor.add_sensor_noise(mosaic, args.full_well, args.read_noise, args.seed)
    print(f"4. noise       added, std of difference = {(noisy - mosaic).std():.4f}")

    raw = sensor.quantize(noisy, bits=BITS)
    print(f"5. quantized   {raw.dtype}, codes [{raw.min()}, {raw.max()}] of 0..{MAX_CODE}")

    # --- Save outputs ----------------------------------------------------
    raw01 = raw.astype(np.float32) / MAX_CODE  # back to [0, 1] for display

    np.save(out_dir / "stage1_raw.npy", raw)

    # Clean ground truths for PSNR in later stages. Crop them to the mosaic
    # size (even width and height) so they line up pixel for pixel.
    h, w = mosaic.shape
    np.save(out_dir / "gt_linear.npy", linear[:h, :w])
    np.save(out_dir / "gt_camera.npy", camera[:h, :w])

    # Crop positions for this image at this size, used by the later stages'
    # comparison figures (see crops.py).
    crops.save_crops(out_dir / "crops.json", crops.crops_for(Path(args.input).stem, h, w))

    gray = to_display(raw01)
    cv2.imwrite(str(out_dir / "stage1_raw_gray.png"),
                (gray * 255 + 0.5).astype(np.uint8))

    colored = to_display(colorize_mosaic(raw01))
    save_rgb(out_dir / "stage1_raw_colored.png", colored)

    save_crop_zoom(out_dir / "stage1_crop_zoom.png", raw, colored)

    print(f"Saved outputs to {out_dir.resolve()}")
    return {"shape": raw.shape}


if __name__ == "__main__":
    main()
