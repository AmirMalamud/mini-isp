"""
Denoising: reduce sensor noise either BEFORE or AFTER demosaicing.

Two places to put the denoiser in the pipeline:

    raw mosaic --[denoise_raw]--> demosaic --[denoise_rgb]--> camera RGB

* Before demosaic (denoise_raw): the noise is still "pure", independent from
  pixel to pixel. Demosaicing hasn't smeared it into neighbors yet, so it
  is easier to tell apart from real detail. But a mosaic can't be filtered
  directly: neighboring pixels have different colors (R next to G), and
  averaging them would mix colors. So we split the mosaic into 4 same-color
  planes and filter each one on its own.

* After demosaic (denoise_rgb): simpler, since it's an ordinary RGB image.
  But bilinear interpolation has already spread each noisy sample over its
  neighbors, so the noise is now correlated (blotchy) and harder to remove.

Two filters:

* Gaussian blur: a weighted average with weights that fall off with
  *distance* (a bell curve with width sigma). It removes noise well but
  blurs edges just as much.
* Bilateral filter: weights fall off with distance AND with *difference in
  value*. Neighbors across a strong edge differ a lot in value, get almost
  no weight, and the edge stays sharp. Flat areas are still smoothed.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Splitting and merging the RGGB mosaic
# ---------------------------------------------------------------------------
def split_bayer(raw):
    """Split an RGGB mosaic into 4 half-resolution planes: [R, Gr, Gb, B].

        x:  0   1
    y: 0    R   Gr      Gr = green pixel in a red row
       1    Gb  B       Gb = green pixel in a blue row

    Each plane has shape (H/2, W/2) and holds only one kind of pixel, so
    neighbors within a plane have the same color filter and can safely be
    averaged. The two greens are kept apart because, on real sensors, Gr and
    Gb can respond slightly differently.
    """
    # Strided slicing, as in sensor.make_bayer_rggb. raw[0::2, 0::2] is, in C:
    #     for (y = 0; y < H/2; y++)
    #         for (x = 0; x < W/2; x++)
    #             r[y][x] = raw[2*y][2*x];
    # Slicing gives a *view* with a stride of 2 elements. OpenCV functions
    # need densely packed memory, so np.ascontiguousarray copies each view
    # into its own compact array (like memcpy-ing it into a new buffer).
    return [np.ascontiguousarray(raw[0::2, 0::2]),  # R
            np.ascontiguousarray(raw[0::2, 1::2]),  # Gr
            np.ascontiguousarray(raw[1::2, 0::2]),  # Gb
            np.ascontiguousarray(raw[1::2, 1::2])]  # B


def merge_bayer(planes):
    """Inverse of split_bayer: interleave [R, Gr, Gb, B] back into a mosaic.

    merge_bayer(split_bayer(raw)) reproduces raw exactly, since it's only
    copying values (no arithmetic).
    """
    r, gr, gb, b = planes
    h, w = r.shape
    raw = np.empty((2 * h, 2 * w), dtype=r.dtype)  # like malloc(); fully written below
    raw[0::2, 0::2] = r   # same slices as split_bayer, but now on the left
    raw[0::2, 1::2] = gr  # side: writing into every other pixel
    raw[1::2, 0::2] = gb
    raw[1::2, 1::2] = b
    return raw


# ---------------------------------------------------------------------------
# The filters
# ---------------------------------------------------------------------------
def _filter(img, method, sigma=1.0, sigma_color=0.05, sigma_space=1.0):
    """Apply one filter to a float32 image (1 or 3 channels).

    method="gaussian":  uses `sigma`, in pixels.
    method="bilateral": uses `sigma_space` (pixels) and `sigma_color` (in
                        image value units; our data is in [0, 1], so 0.05
                        means "5% of full scale").
    """
    img = img.astype(np.float32)
    if method == "gaussian":
        # Gaussian blur, as a C loop (r = kernel radius, about 3*sigma):
        #     for each pixel (y, x):
        #         sum = 0; wsum = 0;
        #         for (dy = -r; dy <= r; dy++)
        #             for (dx = -r; dx <= r; dx++) {
        #                 w = exp(-(dx*dx + dy*dy) / (2*sigma*sigma));
        #                 sum += w * in[y+dy][x+dx];  wsum += w;
        #             }
        #         out[y][x] = sum / wsum;
        # ksize=(0, 0) tells OpenCV to choose the kernel size from sigma.
        # OpenCV also uses the fact that a 2D Gaussian splits into a
        # horizontal pass and a vertical pass, which is much faster.
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma,
                                borderType=cv2.BORDER_REFLECT_101)

    if method == "bilateral":
        # Bilateral filter: same loop as above, but each weight also depends
        # on how different the neighbor's value is from the center pixel:
        #     w = exp(-(dx*dx + dy*dy) / (2*sigma_space^2))
        #       * exp(-(in[y+dy][x+dx] - in[y][x])^2 / (2*sigma_color^2));
        # For 3-channel images, OpenCV measures the value difference over all
        # three channels together, so R, G and B use the same weights.
        # d=-1 tells OpenCV to choose the neighborhood size from sigma_space.
        # Unlike GaussianBlur, this filter can't be split into two 1D
        # passes, so it is much slower.
        return cv2.bilateralFilter(img, d=-1, sigmaColor=sigma_color,
                                   sigmaSpace=sigma_space,
                                   borderType=cv2.BORDER_REFLECT_101)

    raise ValueError(f"unknown method: {method!r} (use 'gaussian' or 'bilateral')")


def denoise_raw(raw, method, **params):
    """Denoise a mosaic BEFORE demosaicing: split, filter each plane, merge.

    `raw` is the (H, W) mosaic as float in [0, 1]. `**params` collects any
    keyword arguments (e.g. sigma=0.5) into a dict and passes them on to
    the filter; it's roughly like forwarding a `va_list` in C.

    Important: each plane is half resolution, so neighboring samples in a
    plane are 2 pixels apart on the sensor. A sigma of s on a plane
    therefore smooths as much as a sigma of 2*s at full resolution. Keep
    this in mind when comparing with denoise_rgb.
    """
    # A "list comprehension": builds a new list by applying an expression to
    # each element, like a for-loop that fills an array in C.
    planes = [_filter(p, method, **params) for p in split_bayer(raw)]
    return merge_bayer(planes)


def denoise_rgb(rgb, method, **params):
    """Denoise a demosaiced (H, W, 3) image AFTER demosaicing.

    Gaussian filters each channel separately. Bilateral uses one set of
    weights for all three channels (see _filter). Sigmas are in
    full-resolution pixels.
    """
    return _filter(rgb, method, **params)
