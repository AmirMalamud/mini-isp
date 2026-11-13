"""
Color processing: from "camera RGB" to a display-ready sRGB image.

Stage 1 simulated how the sensor distorts color (see sensor.apply_sensor_color):

    camera = (linear @ M_MIX.T) * SENSOR_GAINS       mix channels, then scale each one

Stage 3 undoes this in reverse order:

    apply_wb   ->  apply_ccm        ->  (tonemap)  ->  linear_to_srgb
    undo gains     undo mixing          optional       gamma for display

White balance (WB) comes first because the gains were applied last. To undo
f(g(x)) you undo f first, then g, like taking off socks after shoes.
"""

import numpy as np

from isp import sensor


# ---------------------------------------------------------------------------
# White balance gains
# ---------------------------------------------------------------------------
def wb_gains_grayworld(rgb):
    """Estimate white-balance gains with the "gray world" assumption.

    Assumption: averaged over the whole scene, the world is gray, so the
    true mean R, G and B should be equal. Any difference between the channel
    means is therefore blamed on the sensor (or the light), and we pick
    gains that make the means equal:

        gain[c] = mean(G) / mean(c)      ->  gain[G] is always exactly 1

    This is a cheap guess and fails on scenes that really are mostly one
    color, like a big blue sky or a green lawn: it removes real color too.

    Returns a float64 array [gain_R, gain_G, gain_B].
    """
    # reshape(-1, 3) views the (H, W, 3) image as an (H*W, 3) table, one row
    # per pixel, so mean(axis=0) gives the three per-channel means. We
    # accumulate in float64 (a C `double`), because summing millions of
    # values into a float32 accumulator loses precision (see run_stage1.py).
    means = rgb.reshape(-1, 3).mean(axis=0, dtype=np.float64)

    # Dividing a scalar by an array divides by each element:
    #     for (c = 0; c < 3; c++) gains[c] = means[1] / means[c];
    return means[1] / means


def wb_gains_oracle():
    """The "perfect" white-balance gains: exactly undo sensor.SENSOR_GAINS.

    A real camera can't know these. We know them only because we built the
    simulator. Useful as a best-case comparison for gray world.
    """
    return 1.0 / sensor.SENSOR_GAINS.astype(np.float64)


def apply_wb(rgb, gains):
    """Multiply each channel by its gain: out[y][x][c] = rgb[y][x][c] * gains[c].

    No clipping here: values may go slightly above 1 and are only clipped
    after the color matrix, so that the CCM still works on exact linear data.
    """
    # Broadcasting: an (H, W, 3) array times a (3,) array pairs the last
    # axis with the gains, applying gains[c] to channel c of every pixel.
    # NumPy does this without copying the gains H*W times.
    return (rgb * gains).astype(np.float32)


# ---------------------------------------------------------------------------
# Color correction matrix (CCM)
# ---------------------------------------------------------------------------
def ccm_from_mix(m_mix=sensor.M_MIX):
    """Return the color correction matrix that undoes the sensor's mixing.

    The sensor computed cam = M_MIX @ lin for each pixel (as a column
    vector), so lin = inv(M_MIX) @ cam. np.linalg.inv computes the
    matrix inverse, like a small Gauss-Jordan elimination routine in C.

    Note: since every row of M_MIX sums to 1, every row of its inverse also
    sums to 1. That's a useful property: a gray pixel (R = G = B) stays
    gray, so the CCM fixes colors without undoing the white balance.
    """
    return np.linalg.inv(m_mix.astype(np.float64))


def apply_ccm(rgb, ccm):
    """Apply a 3x3 color matrix to every pixel, then clip to [0, 1].

    Per pixel, as a C loop:

        for (i = 0; i < 3; i++)
            out[i] = ccm[i][0]*in[0] + ccm[i][1]*in[1] + ccm[i][2]*in[2];

    A CCM usually has negative off-diagonal entries (to "subtract" crosstalk
    from neighboring channels), so the result can go below 0 or above 1.
    Those values can't be displayed, so we clip them.
    """
    # Each pixel is a *row* of the (H*W, 3) data, so we multiply by the
    # transpose: row @ ccm.T equals ccm @ column. `@` is matrix multiply.
    out = rgb @ ccm.T.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Tone mapping (optional) and display gamma
# ---------------------------------------------------------------------------
def tonemap(x, key=0.18):
    """Simple global Reinhard tone curve, applied to luminance.

    1. Exposure normalization: scale the image so its "typical" brightness
       (the log-average luminance) lands on `key` (0.18 = photographic
       middle gray). Using the log-average instead of the plain mean
       keeps a few very bright pixels from dominating.
    2. Compress with L / (1 + L) * (1 + L / Lwhite^2), "extended
       Reinhard". Dark values pass almost unchanged (L/(1+L) ~ L for small
       L), highlights are compressed smoothly, and Lwhite (here the
       brightest pixel) maps exactly to 1.0.
    3. Scale R, G and B by the same factor, new_L / L, so hue is preserved.

    Input and output are linear RGB.
    """
    x = np.clip(x, 0.0, None)  # clip only from below (None = no upper limit)
    eps = 1e-6                 # avoids log(0) and division by 0 on black pixels

    # Luminance (perceived brightness) of linear sRGB: a weighted sum of the
    # channels, i.e. a dot product of each pixel with the weight vector.
    lum = x @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    # Step 1: log-average, i.e. exp(mean(log(L))), the geometric mean.
    log_avg = np.exp(np.mean(np.log(lum + eps), dtype=np.float64))
    scaled = lum * (key / log_avg)

    # Step 2: extended Reinhard, with the brightest pixel as "white".
    l_white = scaled.max()
    mapped = scaled * (1 + scaled / (l_white * l_white)) / (1 + scaled)

    # Step 3: scale each pixel's RGB by mapped / lum. `[..., None]` adds a
    # length-1 last axis, turning (H, W) into (H, W, 1), so broadcasting
    # multiplies all three channels of a pixel by that pixel's ratio.
    ratio = mapped / (lum + eps)
    return np.clip(x * ratio[..., None], 0.0, 1.0).astype(np.float32)


def linear_to_srgb(x):
    """Encode linear values with the sRGB gamma: the exact inverse of
    sensor.srgb_to_linear, used in stage 1.

        x <= 0.0031308 :  srgb = 12.92 * x
        otherwise      :  srgb = 1.055 * x^(1/2.4) - 0.055

    (0.0031308 is 0.04045 / 12.92, so the two cases switch at the same
    point as in the decoding formula.) Values are clipped to [0, 1] first.
    The formula is already implemented in sensor.py for display; we reuse it
    so there is exactly one copy.
    """
    return sensor.linear_to_srgb(x)
