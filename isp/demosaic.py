"""
Demosaicing: rebuild a full RGB image from a single-channel Bayer mosaic.

After stage 1, each pixel has only ONE color measurement (R, G or B, as
set by its filter). Demosaicing estimates the two missing colors at
every pixel from its neighbors. Here we use the simplest good method,
bilinear interpolation: each missing value is the average of the nearest
pixels that *did* measure that color.

The RGGB layout, repeated across the sensor:

        x:  0  1  2  3
    y: 0    R  G  R  G
       1    G  B  G  B
       2    R  G  R  G
       3    G  B  G  B

Approach used here (convolution)
--------------------------------
1. Split the mosaic into three "sparse" planes, one per color. Each plane
   is full size but holds the measured value only where that color was
   measured, and 0 everywhere else.
2. Convolve each plane with a small 3x3 kernel. At pixels that measured
   the color, the kernel returns the value unchanged. At pixels that didn't,
   it returns the average of the neighbors that did.

What is a 2D convolution? For a 3x3 kernel K, it computes every output
pixel as a weighted sum of the 3x3 neighborhood around it. In C:

    for (y = 0; y < H; y++)
        for (x = 0; x < W; x++) {
            float sum = 0;
            for (ky = -1; ky <= 1; ky++)
                for (kx = -1; kx <= 1; kx++)
                    sum += K[ky + 1][kx + 1] * in[y + ky][x + kx];
            out[y][x] = sum;
        }

We let OpenCV's `cv2.filter2D` run that loop in optimized C. (Strictly,
filter2D computes correlation, meaning the kernel isn't flipped. Our
kernels are symmetric, so this makes no difference.)
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# The interpolation kernels
# ---------------------------------------------------------------------------
#
# GREEN kernel: a cross ("+" shape)
#
#         | 0  1  0 |
#   1/4 * | 1  4  1 |
#         | 0  1  0 |
#
# Green sits on a checkerboard. Every pixel without a green measurement
# (an R or B pixel) has exactly 4 green neighbors: up, down, left, right.
# Its diagonal neighbors are never green:
#
#        R  G  R
#        G [B] G      <- the center B has G at N, S, E, W
#        R  G  R
#
#   * At an R/B pixel, the center plane value is 0 and the 4 cross
#     neighbors are green, so the result is (G_n + G_s + G_e + G_w) / 4,
#     their average.
#   * At a G pixel, the cross neighbors are all 0 (non-green), so the
#     result is 4 * G / 4 = G. The measured value is kept unchanged.
#   Corner weights would be useless here: the diagonals of an R/B pixel are
#   never green, and at a G pixel they would wrongly blend neighbors into
#   a value we measured.
#
# RED/BLUE kernel: the full 3x3 "tent"
#
#         | 1  2  1 |
#   1/4 * | 2  4  2 |
#         | 1  2  1 |
#
# Red occupies only one pixel in each 2x2 tile (even row, even column),
# so its sparse plane has a value every 2 pixels in both directions.
# A pixel without red is in one of three situations:
#
#   (a) G pixel in a red row:  red is LEFT and RIGHT    R [G] R
#       -> only the two weight-2 side entries hit red: (2R + 2R)/4 = average of 2
#   (b) G pixel in a blue row: red is ABOVE and BELOW   (same as (a), turned 90 degrees)
#       -> (2R + 2R)/4 = average of 2
#   (c) B pixel: red is at all 4 DIAGONALS             R . R
#       -> only the weight-1 corner entries hit red:    . B .
#          (R + R + R + R)/4 = average of 4             R . R
#   (d) R pixel itself: only the center (4) hits red -> 4R/4 = R, unchanged.
#
# The corner weights are needed for case (c): the nearest reds to a blue
# pixel lie on the diagonals. In every case the weights that land on real
# samples add up to 4, so dividing by 4 always gives a true average. Blue
# is the same with the pattern shifted by one pixel, so it uses the same kernel.
#
# (This kernel is the outer product [1,2,1]^T x [1,2,1] / 4: linear
# interpolation done horizontally, then vertically. That's where the
# name "bi-linear" comes from.)

KERNEL_G = np.array([[0, 1, 0],
                     [1, 4, 1],
                     [0, 1, 0]], dtype=np.float32) / 4.0

KERNEL_RB = np.array([[1, 2, 1],
                      [2, 4, 2],
                      [1, 2, 1]], dtype=np.float32) / 4.0


# ---------------------------------------------------------------------------
# Typical artifacts of bilinear demosaicing
# ---------------------------------------------------------------------------
# Bilinear interpolation assumes the image is smooth. At sharp edges it
# averages across the edge, which causes two characteristic errors:
#
# * Zipper artifacts: along a sharp edge, the interpolated values alternate
#   between "too bright" and "too dark" from one pixel to the next, because
#   the 2x2 pattern makes neighboring pixels average different sample
#   positions. The edge ends up with a jagged, zipper-like pattern of
#   alternating pixels.
#
# * False color: R, G and B are interpolated independently from samples at
#   *different* positions. At a sharp black/white edge, the red estimate may
#   come mostly from the bright side while the blue estimate comes from the
#   dark side. A gray edge then gets colored fringes (often magenta/green or
#   orange/blue), and fine gray texture such as grass or hair can show
#   colorful speckles or moire patterns.
#
# Better algorithms (e.g. Malvar-He-Cutler, or edge-directed methods)
# interpolate along edges instead of across them, and use the green
# channel to guide red and blue. Bilinear is the baseline they're
# compared against.


def split_bayer_rggb(mosaic):
    """Split an RGGB mosaic into three sparse full-size color planes.

    Returns (r, g, b). Each is an (H, W) float32 array, equal to the mosaic
    where that color was measured and 0 everywhere else.
    """
    mosaic = mosaic.astype(np.float32)
    r = np.zeros_like(mosaic)  # zeros_like = same shape/dtype, filled with 0
    g = np.zeros_like(mosaic)
    b = np.zeros_like(mosaic)

    # Same strided slicing as in sensor.make_bayer_rggb (0::2 = even, 1::2 = odd).
    r[0::2, 0::2] = mosaic[0::2, 0::2]
    g[0::2, 1::2] = mosaic[0::2, 1::2]
    g[1::2, 0::2] = mosaic[1::2, 0::2]
    b[1::2, 1::2] = mosaic[1::2, 1::2]
    return r, g, b


def demosaic_bilinear(mosaic):
    """Bilinear demosaic of an RGGB mosaic using 2D convolution.

    Input:  (H, W) mosaic with even H and W (any float scale, e.g. [0, 1]).
    Output: (H, W, 3) float32 RGB image in the same scale.
    """
    r, g, b = split_bayer_rggb(mosaic)

    # Border handling: the kernel reaches 1 pixel past the image edge, so
    # filter2D has to invent values there. BORDER_REFLECT_101 mirrors around
    # the edge pixel (index -1 reads index 1, index -2 reads index 2, ...).
    # Mirroring by an even distance keeps the Bayer pattern consistent:
    # a red column mirrors onto another red column. So the border pixels
    # still get correct averages. Padding with zeros would make them too dark.
    #
    # ddepth=-1 means "output has the same type as the input" (float32).
    border = cv2.BORDER_REFLECT_101
    r = cv2.filter2D(r, -1, KERNEL_RB, borderType=border)
    g = cv2.filter2D(g, -1, KERNEL_G, borderType=border)
    b = cv2.filter2D(b, -1, KERNEL_RB, borderType=border)

    # np.stack glues the three (H, W) planes into one (H, W, 3) array,
    # i.e. it interleaves them into rgb[y][x][c], the same layout as the
    # input photo.
    return np.stack([r, g, b], axis=-1)


def psnr(reference, test, peak=1.0):
    """Peak signal-to-noise ratio in decibels (higher = closer to reference).

        MSE  = mean((reference - test)^2)       over all pixels and channels
        PSNR = 10 * log10(peak^2 / MSE)

    `peak` is the largest possible value (1.0 for [0, 1] images). As a rough
    guide for 8-bit-style images: ~30 dB is decent, 40+ dB is very close,
    and each +6 dB halves the RMS error.
    """
    # Compute in float64 so large images don't lose precision in the sum.
    diff = reference.astype(np.float64) - test.astype(np.float64)
    mse = np.mean(diff * diff)
    if mse == 0:
        return float("inf")  # identical images
    return 10.0 * np.log10(peak * peak / mse)
