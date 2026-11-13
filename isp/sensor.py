"""
Camera sensor simulator.

We start from an ordinary photo (e.g. a JPEG) and work *backwards* to what a
camera sensor would have recorded before any processing happened:

    load_image  ->  srgb_to_linear  ->  apply_sensor_color  ->  make_bayer_rggb  ->  add_sensor_noise  ->  quantize
    (8-bit RGB)     (linear light)      (camera RGB)            (1 channel)          (realistic noise)     (10-bit ints)

Each step is a separate function so you can inspect the result in between.

A note on NumPy for C programmers
---------------------------------
An image here is a NumPy array ("ndarray"): one contiguous block of numbers
with a shape such as (height, width, 3). Think of it as `float img[H][W][3]`
in C, except the size is chosen at runtime and the array knows its own shape.

The main idea in NumPy is *vectorization*: instead of writing a loop over all
pixels, you write one expression that applies to the whole array, e.g.

    out = img * 2.0

does what this C code does:

    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            for (int c = 0; c < 3; c++)
                out[y][x][c] = img[y][x][c] * 2.0f;

The loop still runs, but inside NumPy's compiled C code. A Python-level
loop over millions of pixels would be roughly 100x slower.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Step 1: load the image as floating point in [0, 1]
# ---------------------------------------------------------------------------
def load_image(path):
    """Load an image file and return it as a float32 RGB array in [0, 1].

    Returns an array of shape (H, W, 3); img[y, x] is the [R, G, B] triple of
    the pixel at row y, column x.
    """
    # cv2.imread returns a uint8 array (like `unsigned char img[H][W][3]`)
    # with values 0..255. It returns None instead of raising an error when
    # the file is missing, so we check for that ourselves.
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    # Quirk: OpenCV stores the channels in B, G, R order, while nearly
    # everything else (including matplotlib) uses R, G, B. Swap them.
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to float and scale to [0, 1]. `astype` makes a converted copy,
    # like casting each element in a loop: out[i] = (float)in[i] / 255.0f;
    # Working in [0, 1] floats means the math doesn't depend on bit depth
    # and we don't have to worry about integer overflow or truncation.
    return img.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Step 2: undo the sRGB gamma to get linear light
# ---------------------------------------------------------------------------
def srgb_to_linear(img):
    """Convert sRGB-encoded values in [0, 1] to linear light in [0, 1].

    Why: a sensor counts photons, so its output is *linear*: twice the light
    gives twice the value. JPEGs are stored with a "gamma" curve applied,
    which spends more code values on dark tones because human vision is more
    sensitive there. To pretend we are a sensor, we undo that curve.

    The official sRGB decoding formula has two pieces:
        c <= 0.04045 :  linear = c / 12.92                    (a straight line near black)
        otherwise    :  linear = ((c + 0.055) / 1.055) ^ 2.4  (a power curve)
    """
    # np.where(condition, a, b) picks a or b element-by-element, like the C
    # ternary operator in a loop:
    #     out[i] = (img[i] <= 0.04045f) ? A[i] : B[i];
    # Note that NumPy computes BOTH A and B for every element and then
    # chooses. That's a bit wasteful, but simple, and still fast.
    return np.where(
        img <= 0.04045,
        img / 12.92,
        ((img + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(linear):
    """Inverse of srgb_to_linear: re-apply the sRGB gamma for display.

    Linear data looks very dark on a normal screen, so we use this when
    saving images for viewing. Values are clipped to [0, 1] first.
    """
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * linear ** (1 / 2.4) - 0.055,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 2b: sensor color response (linear sRGB -> "camera RGB")
# ---------------------------------------------------------------------------
# Color mixing (crosstalk) matrix. Row i says how much of the true R, G and B
# light ends up in camera channel i. Each row sums to 1, so a neutral gray
# stays the same brightness after mixing (before the gains below).
M_MIX = np.array([[0.80, 0.15, 0.05],
                  [0.10, 0.80, 0.10],
                  [0.05, 0.20, 0.75]], dtype=np.float32)

# Per-channel sensitivity (R, G, B), applied after the matrix. Silicon plus
# the green filter respond most strongly to green, so raw images look green.
SENSOR_GAINS = np.array([0.5, 1.0, 0.6], dtype=np.float32)


def apply_sensor_color(linear):
    """Convert linear sRGB into the sensor's own "camera RGB".

    Real color filters overlap (a red filter also passes some green light),
    which mixes the channels; that's what M_MIX models. The channels also
    differ in sensitivity (SENSOR_GAINS). Undoing both is the job of later
    white-balance and color-correction stages.
    """
    # `@` is matrix multiplication. linear has shape (H, W, 3), and NumPy
    # treats it as H*W row vectors of length 3, so this computes, per pixel:
    #     for (i = 0; i < 3; i++)
    #         cam[i] = M[i][0]*lin[0] + M[i][1]*lin[1] + M[i][2]*lin[2];
    # We use M_MIX.T (the transpose) because the pixel is a *row* vector:
    # row @ M.T is the same as M @ column.
    cam = linear @ M_MIX.T

    # Broadcasting: multiplying (H, W, 3) by shape (3,) applies gain[c] to
    # channel c of every pixel, like `cam[y][x][c] *= gain[c]` in a loop.
    # Because the rows sum to 1 and every gain is <= 1, the values stay in [0, 1].
    return (cam * SENSOR_GAINS).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 3: build an RGGB Bayer mosaic (one value per pixel)
# ---------------------------------------------------------------------------
def make_bayer_rggb(linear_rgb):
    """Sample a full-color image through an RGGB color filter array.

    A real sensor pixel measures only one number, the amount of light that
    passed through a small color filter on top of it. The filters are laid
    out in a repeating 2x2 tile:

        x:  0  1
    y: 0    R  G
       1    G  B

    So half of the pixels are green (our eyes are most sensitive to green),
    a quarter are red, and a quarter are blue.

    Input:  (H, W, 3) linear RGB.
    Output: (H', W') single-channel mosaic, where H' and W' are H and W
            rounded down to even numbers so the 2x2 tiles fit exactly.
    """
    h, w, _ = linear_rgb.shape
    h, w = h - h % 2, w - w % 2  # drop the last row/column if the size is odd

    # np.empty allocates memory without initializing it, like malloc().
    # It's fine because we write every element below.
    mosaic = np.empty((h, w), dtype=np.float32)

    # The key NumPy trick here is *strided slicing*: `start:stop:step`.
    #   0::2  ->  indices 0, 2, 4, ...  (even)
    #   1::2  ->  indices 1, 3, 5, ...  (odd)
    # Leaving out `stop` means "to the end"; `:h` means "from 0 up to h".
    # Channel index: 0 = R, 1 = G, 2 = B.
    #
    # So the first line below is equivalent to this C code:
    #     for (y = 0; y < h; y += 2)
    #         for (x = 0; x < w; x += 2)
    #             mosaic[y][x] = rgb[y][x][0];   /* red */
    # The other three lines do the same for the other three positions in
    # the 2x2 tile. No data is copied while slicing: `mosaic[0::2, 0::2]` is
    # a "view", essentially a pointer plus strides into the same memory.
    mosaic[0::2, 0::2] = linear_rgb[0:h:2, 0:w:2, 0]  # R  at (even row, even col)
    mosaic[0::2, 1::2] = linear_rgb[0:h:2, 1:w:2, 1]  # G  at (even row, odd col)
    mosaic[1::2, 0::2] = linear_rgb[1:h:2, 0:w:2, 1]  # G  at (odd row,  even col)
    mosaic[1::2, 1::2] = linear_rgb[1:h:2, 1:w:2, 2]  # B  at (odd row,  odd col)
    return mosaic


def bayer_channel_map(shape):
    """Return an int array of `shape` giving the filter color at each pixel.

    0 = R, 1 = G, 2 = B, following the RGGB layout. Useful for visualization.
    """
    cmap = np.empty(shape, dtype=np.uint8)
    cmap[0::2, 0::2] = 0
    cmap[0::2, 1::2] = 1
    cmap[1::2, 0::2] = 1
    cmap[1::2, 1::2] = 2
    return cmap


# ---------------------------------------------------------------------------
# Step 4: add realistic sensor noise
# ---------------------------------------------------------------------------
def add_sensor_noise(mosaic, full_well_electrons=10000.0,
                     read_noise_electrons=3.0, seed=None):
    """Add photon shot noise (Poisson) and read noise (Gaussian).

    Physical model:
      * Each pixel collects photo-electrons. A completely full pixel (value
        1.0) holds `full_well_electrons`. Smaller pixels, like in phone
        cameras, hold fewer electrons and therefore look noisier.
      * Shot noise: light arrives as discrete photons at random times, so the
        count follows a Poisson distribution. Its standard deviation is
        sqrt(mean), so bright areas have more absolute noise but a better
        signal-to-noise ratio than dark areas.
      * Read noise: the readout electronics add a small, constant amount of
        Gaussian (normal-distributed) noise to every pixel, measured in
        electrons. It mostly matters in the shadows.

    Parameters
    ----------
    mosaic : (H, W) float array, linear values in [0, 1]
    full_well_electrons : electrons corresponding to value 1.0 (lower = noisier)
    read_noise_electrons : standard deviation of the read noise, in electrons
    seed : integer for reproducible noise, or None for different noise each run

    Returns a float32 array in the same [0, 1] units. Values can now fall
    slightly below 0 or above 1. Step 5 clips them.
    """
    # A random number generator object. Passing the same seed gives the same
    # "random" numbers every run, similar to srand(seed) in C.
    rng = np.random.default_rng(seed)

    # Convert normalized values to expected electron counts (the Poisson mean).
    expected_electrons = mosaic * full_well_electrons

    # rng.poisson(lam) draws one Poisson sample per element of the array
    # `lam`. In C this would be a loop that calls a poisson() function for
    # every pixel with that pixel's mean.
    electrons = rng.poisson(expected_electrons).astype(np.float32)

    # rng.normal(mean, std, size) returns an array of `size` independent
    # Gaussian samples. `mosaic.shape` is the tuple (H, W).
    electrons += rng.normal(0.0, read_noise_electrons, size=mosaic.shape)

    # Convert back to normalized units.
    return (electrons / full_well_electrons).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5: quantize to N-bit integers (the ADC)
# ---------------------------------------------------------------------------
def quantize(signal, bits=10):
    """Simulate the analog-to-digital converter (ADC).

    Maps [0, 1] to integer codes 0 .. 2^bits - 1 (0..1023 for 10 bits),
    rounding to the nearest code and clipping values out of range.

    The result is a uint16 array, since 10 bits don't fit in a uint8. That's
    like storing the values in `uint16_t raw[H][W]` in C.

    Note: real sensors add a "black level" offset (e.g. 64) before the ADC
    so that negative noise isn't lost to clipping. We don't simulate that
    yet, so very dark pixels clip at 0 here.
    """
    max_code = (1 << bits) - 1  # same bit shift as in C: 2^bits - 1

    # np.round -> nearest integer (still float)
    # np.clip  -> clamp each element: out = v < lo ? lo : (v > hi ? hi : v)
    # astype   -> convert to integer type. Like a C cast, this truncates,
    #             which is why we round first.
    codes = np.clip(np.round(signal * max_code), 0, max_code)
    return codes.astype(np.uint16)
