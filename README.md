# mini-isp

A small camera **image signal processor (ISP)** in Python. It simulates a raw Bayer sensor from an ordinary photo, then rebuilds the image stage by stage: demosaicing, denoising, white balance and color correction. Each stage is measured with PSNR against a noise-free ground truth.
I built mini-isp to understand the complexity, and the beauty, of how a camera turns light into an image, to broaden my knowledge of image processing, and to learn to work with an AI coding assistant thoughtfully and efficiently. Because the "sensor" is simulated, the right answer is always known, so every algorithm choice can be measured instead of judged by eye.

![Lake: pipeline overview](docs/images/input_pipeline.jpg)
![Waterfall: pipeline overview](docs/images/waterfall_pipeline.jpg)

## Pipeline

```mermaid
flowchart LR
    IN[JPEG photo] --> S1["Stage 1<br/>sensor simulation"]
    S1 -->|"10-bit RGGB mosaic"| S2["Stage 2<br/>bilinear demosaic"]
    S2 -->|"camera RGB"| S4["Stage 4<br/>denoise"]
    S4 -->|"denoised camera RGB"| S3["Stage 3<br/>WB + CCM + gamma"]
    S3 --> OUT[final sRGB image]
    S1 -.-> GTC[("gt_camera.npy")]
    S1 -.-> GTL[("gt_linear.npy")]
    GTC -.->|"PSNR"| S2
    GTC -.->|"PSNR"| S4
    GTL -.->|"PSNR"| S3
```

Stages are numbered in the order they were built. `run_pipeline.py` runs denoising before color processing, as a real ISP does. Stage 4 tries both placements: on the raw mosaic *before* demosaicing, and on camera RGB *after* it.

## Stages

### 1. Sensor simulation — `isp/sensor.py`
The photo is decoded to linear light. A sensor color response is applied: crosstalk between color channels, then per-channel sensitivity. The result is sampled through an RGGB color filter array, shot noise and read noise are added, and it is quantized to 10 bits:

```math
\text{lin} = \begin{cases} c / 12.92, & c \le 0.04045 \\ \left(\tfrac{c + 0.055}{1.055}\right)^{2.4}, & c > 0.04045 \end{cases}\qquad
\text{cam} = (M_{\text{mix}}\,\text{lin}) \odot (0.5,\ 1.0,\ 0.6),\qquad
e \sim \text{Poisson}(\text{cam}\cdot FW) + \mathcal{N}(0, \sigma_{\text{read}}^2)
```

Defaults: full well $FW$ = 10000 e⁻, read noise 3 e⁻, fixed random seed. Stage 1 also saves the noise-free images in camera RGB and in linear sRGB as ground truth.

<img src="docs/images/bayer_zoom.jpg" width="420" alt="RGGB mosaic, labeled 10-bit values">

### 2. Demosaicing — `isp/demosaic.py`
The mosaic is split into three sparse color planes and each one is convolved with a 3×3 kernel. Green sits on a checkerboard, so every missing green has 4 green neighbors in a "+" shape. Red and blue are missing either between 2 neighbors or between 4 diagonal ones, which is why their kernel has corner weights:

```math
K_G = \tfrac14\begin{bmatrix}0&1&0\\1&4&1\\0&1&0\end{bmatrix},\qquad
K_{R,B} = \tfrac14\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix}
```

Bilinear interpolation averages across edges. That produces *zipper* patterns and *false color* fringes, which are clearly visible on the basalt columns:

<img src="docs/images/waterfall_demosaic.jpg" width="480" alt="Demosaic crops: basalt columns, waterfall edge, flat cloud">

### 4. Denoising — `isp/denoise.py`
There are two filters:
- **Gaussian blur:** a weighted average whose weights depend on distance only.
- **Bilateral filter:** the weights also fall off with the *difference in value*, so strong edges are kept.

There are two placements:
- **Before demosaicing:** the mosaic is split into 4 half-resolution planes (R, Gr, Gb, B), and each plane is filtered on its own. A σ on a half-resolution plane equals 2σ at full resolution.
- **After demosaicing:** the filter runs on camera RGB.

A sweep of 12 settings keeps the best result by PSNR.

![Denoise crops: lake](docs/images/input_denoise.jpg)

### 3. Color processing — `isp/color.py`
This stage undoes the sensor model in reverse order:
1. **White balance:** either gray-world gains $g_c = \overline{G}/\overline{c}$, or the true ("oracle") gains $1/(0.5,\ 1,\ 0.6)$.
2. **Color correction matrix:** $M_{\text{mix}}^{-1}$, whose rows sum to 1, so grays stay gray.
3. **Clip, then sRGB gamma.** An optional tone curve exists but is not used in the results.

![Color crops: lake](docs/images/input_color.jpg)

## Results

Settings: full well 10000 e⁻, read noise 3 e⁻, seed 0. The waterfall was run with `--max-size 2000`.

| | Lake (`input.jpg`, 5712×3212) | Waterfall (`waterfall.jpg`, 1500×2000) |
|---|---|---|
| Demosaic PSNR (noise-free mosaic) | 44.24 dB (46.33) | 35.75 dB (35.93) |
| Best denoise PSNR | **45.62 dB**, bilateral after demosaic, σ_color 0.03, σ_space 2 | **35.99 dB**, bilateral after demosaic, σ_color 0.03, σ_space 2 |
| Gray-world WB + CCM | 15.56 dB | 27.02 dB |
| Oracle WB + CCM | 40.30 dB | 30.84 dB |
| WB gains R / G / B, gray world | 2.96 / 1.00 / 1.16 | 2.12 / 1.00 / 1.52 |
| WB gains R / G / B, true | 2.00 / 1.00 / 1.67 | 2.00 / 1.00 / 1.67 |

Demosaic and denoise PSNR are measured against the noise-free camera RGB. WB + CCM PSNR is measured against noise-free linear sRGB.

### Key findings
- **Most demosaic error is interpolation, not noise.** Demosaicing the noise-free mosaic accounts for about 62% of the error (MSE) on the lake and 96% on the downscaled waterfall, where each pixel holds much more fine detail.
- **Gray world fails on the blue scene but nearly works on the neutral one.** On the sky-dominated lake it gives 15.56 dB vs. 40.30 dB with oracle gains, and the photo turns orange. On the gray rock and white water of the waterfall it comes within 3.8 dB of oracle (27.02 vs. 30.84 dB).
- **Color processing costs about 5 dB on both images.** Even with oracle WB, PSNR drops from 45.62 to 40.30 dB on the lake and from 35.99 to 30.84 dB on the waterfall. WB gains up to 2× and a CCM with diagonal values of about 1.3 plus negative off-diagonal values amplify the remaining error.
- **Denoising gains more after color processing.** Measured on camera RGB, the best denoiser adds +1.38 dB on the lake and +0.24 dB on the waterfall. Measured on the final oracle image, it adds +2.01 dB (38.29 → 40.30) and +0.60 dB (30.24 → 30.84).
- **The best bilateral σ_color tracks the noise level.** On the lake, dropping the full well 10× (10000 → 1000 e⁻, `run_pipeline.py --full-well 1000`) moved the best σ_color from 0.03 to 0.1. With Poisson noise, the noise std should grow by √10 ≈ 3.2. The measured ratio (0.1/0.03 ≈ 3.3) matches; the sweep is coarse (steps of ~3×), so it cannot pin the value down more precisely.

### Limitations
- The raw data is **simulated from a JPEG**, not captured by a real sensor. The photo was already demosaiced, denoised and sharpened by the phone that took it.
- **Bilinear demosaicing only.** Better methods interpolate along edges rather than across them, and use the correlation between color channels; these are not implemented.
- **The "oracle" WB and CCM use the known simulation parameters.** A real camera would need calibration and illuminant estimation.
- **Not modeled:** black level, defective pixels, lens shading, sharpening and real tone mapping.
- **PSNR depends on downscaling.** The waterfall at 2000 px packs more detail per pixel than the full-size lake, so the two images' absolute numbers aren't comparable.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

python run_pipeline.py                                              # data/input.jpg  -> output/input/
python run_pipeline.py --input data/waterfall.jpg --max-size 2000   # -> output/waterfall/
python run_pipeline.py --full-well 1000 --output output/input_fw1000   # 10x noisier sensor
python make_figures.py                                              # README figures -> docs/images/
```

Each run prints a summary table and writes `final_grayworld.png`, `final_oracle.png` and `summary.json` to its output folder. A full-resolution run of the lake takes about 35 s and writes about 1 GB of intermediate `.npy` files; `--max-size` keeps runs small. The stages can also be run on their own: `python run_stage1.py` … `python run_stage4.py`.

## Project structure

```
isp/
  sensor.py      stage 1: sRGB decode, sensor color model, Bayer mosaic, noise, 10-bit ADC
  demosaic.py    stage 2: bilinear demosaic by convolution, PSNR
  denoise.py     stage 4: Bayer split/merge, Gaussian and bilateral filters
  color.py       stage 3: gray-world / oracle WB, CCM, tone curve, sRGB gamma
run_stage1.py … run_stage4.py   one script per stage, with figures and printed metrics
run_pipeline.py                 all stages end to end for one image
make_figures.py                 README figures in docs/images/
crops.py                        crop positions (fractions of the image) for the comparison figures
data/                           test photos
```

## How this was built

I designed each stage and reviewed every change. [Claude Code](https://claude.com/claude-code) wrote most of the code. The git history shows the project growing stage by stage.

All photos in data/ were taken by me.
