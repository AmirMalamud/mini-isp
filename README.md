# mini-isp

A small, educational camera **Image Signal Processor (ISP)** pipeline written in Python.

## Goal

Take raw Bayer sensor data and turn it into a viewable RGB image, one stage at a time,
so each step of a real camera pipeline can be inspected and understood. Planned stages:

1. **Black level correction** – subtract the sensor's dark offset
2. **Defective pixel correction** – patch hot/dead pixels
3. **Lens shading correction** – compensate for vignetting
4. **White balance** – per-channel gains to neutralize the illuminant
5. **Demosaicing** – reconstruct full RGB from the Bayer mosaic
6. **Color correction** – apply a color correction matrix (CCM)
7. **Gamma / tone mapping** – map linear values to display space
8. **Denoising & sharpening** – optional image-quality touch-ups

Intermediate results are visualized with matplotlib so each stage's effect is visible.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Dependencies

- [NumPy](https://numpy.org/) – array math
- [OpenCV](https://opencv.org/) – image I/O and reference implementations
- [Matplotlib](https://matplotlib.org/) – visualizing pipeline stages
