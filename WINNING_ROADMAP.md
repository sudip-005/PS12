# ISRO PS12 Winning Roadmap

## Project Name

**SatFlow-Interp: AI Optical Flow Frame Interpolation for Geostationary Thermal IR Satellite Imagery**

## Core Pitch

SatFlow-Interp increases the temporal resolution of geostationary thermal infrared satellite imagery by generating physically plausible intermediate `.nc` frames between two observed frames. The prototype trains and validates on high-cadence GOES/Himawari data, then applies the best model to INSAT-3DS/3DR TIR1 imagery and visualizes original, interpolated, and ground-truth animations with objective quality metrics.

## What Will Make This Competitive

1. **End-to-end `.nc` pipeline**
   - Input: two consecutive satellite `.nc` or `.h5` frames.
   - Output: interpolated satellite frame saved as `.nc` with geospatial metadata preserved.
   - This directly matches the problem statement and will stand out compared with image-only demos.

2. **Satellite-specific preprocessing**
   - Convert radiance to brightness temperature where possible.
   - Normalize per-scene robustly using percentile clipping.
   - Crop to regions of dynamic cloud motion such as cyclones, convection, monsoon cloud bands, or storm systems.
   - Preserve timestamps, projection metadata, latitude/longitude grid, and channel information.

3. **Strong model ladder**
   - Baseline 1: linear blend.
   - Baseline 2: classical optical flow warping, Farneback or TV-L1.
   - Baseline 3: pretrained RIFE/Super SloMo adapted to single-channel TIR.
   - Final: satellite-tuned interpolation model using optical-flow-guided synthesis.

4. **Validation story**
   - Train/evaluate using 10-minute GOES/Himawari data.
   - Simulate lower temporal resolution by using `t0` and `t20` as inputs and `t10` as ground truth.
   - Report MSE, MAE, PSNR, SSIM, FSIM if available, LPIPS optional, and cloud-edge focused metrics.
   - Show both full-frame and region-of-interest scores.

5. **Dashboard**
   - Side-by-side animation:
     - Observed low-frequency input sequence.
     - Generated high-frequency sequence.
     - Ground truth high-frequency sequence where available.
   - Metric plots over time.
   - Pixel-difference heatmap.
   - Optional draggable before/after slider for a selected timestamp.

## Recommended Architecture

```text
data ingestion
  -> download/collect GOES/Himawari/INSAT files
  -> read .nc/.h5 using xarray, netCDF4, h5py
  -> extract TIR band
  -> radiance/temperature conversion
  -> geospatial crop and normalization

dataset builder
  -> create triplets: frame_t0, frame_t_mid, frame_t1
  -> train: t0,t20 -> t10
  -> optional recursive test: t0,t30 -> t15 -> t7.5,t22.5

model
  -> optical flow estimator
  -> bidirectional warping
  -> occlusion/confidence mask
  -> refinement network for cloud edge/detail recovery

evaluation
  -> MSE, MAE, PSNR, SSIM, FSIM
  -> temporal consistency metric
  -> cloud-edge error metric
  -> report CSV + plots

dashboard
  -> FastAPI backend
  -> React/Next.js or Streamlit frontend
  -> animations, metric charts, heatmaps
  -> export report
```

## Suggested Repository Structure

```text
ISRO_PS12/
  README.md
  requirements.txt
  pyproject.toml
  configs/
    goes_ch13.yaml
    insat_tir1.yaml
  data/
    raw/
    processed/
    samples/
  notebooks/
    01_data_exploration.ipynb
    02_baseline_optical_flow.ipynb
  src/
    satflow/
      data/
        download_goes.py
        mosdac_insat.py
        dataset.py
        nc_io.py
        preprocessing.py
      models/
        classical_flow.py
        rife_adapter.py
        slomo.py
        sat_interp_net.py
      eval/
        metrics.py
        report.py
      viz/
        animation.py
        tiles.py
      cli.py
  dashboard/
    app/
  outputs/
    frames/
    animations/
    reports/
  tests/
```

## Dataset Strategy

### Phase 1: GOES/Himawari for Training and Validation

Use high-cadence data so ground truth exists.

- GOES ABI Channel 13 is near 10.3 micrometer and is a good thermal IR target.
- Create triplets like:
  - input: `00:00`, `00:20`
  - target: `00:10`
  - generated: `00:10`
- This gives a clean quantitative evaluation.

### Phase 2: INSAT-3DS/3DR for Final Application

Use the trained/fine-tuned model on INSAT TIR1.

- Input: INSAT frames separated by 30 minutes.
- Output: 15-minute interpolated frames.
- Optional: recursively interpolate to 7.5-minute frames, but clearly label recursive output as lower confidence.

## Model Plan

### Baseline A: Linear Interpolation

Very fast and essential for proving improvement.

```text
I_mid = 0.5 * I_t0 + 0.5 * I_t1
```

### Baseline B: Classical Optical Flow Warping

Estimate motion from `t0 -> t1` and `t1 -> t0`, then warp both frames to the midpoint and blend.

Good for explainability and demos.

### Baseline C: RIFE or Super SloMo

Use a pretrained video interpolation model adapted for single-channel thermal images:

- Repeat TIR channel into 3 channels for pretrained inference.
- Fine-tune with satellite triplets if compute allows.
- Save output back as single-channel brightness temperature/radiance.

### Final Model: Satellite Optical-Flow-Guided Interpolation

Recommended minimum winning model:

- Encoder-decoder refinement network.
- Bidirectional optical flow input.
- Warped `t0` and `t1` frames.
- Occlusion/confidence mask.
- Loss:
  - L1 reconstruction loss.
  - SSIM loss.
  - gradient/edge loss for cloud boundaries.
  - optional temporal consistency loss.

## Evaluation Metrics

Mandatory:

- MSE
- MAE
- PSNR
- SSIM

Strong additions:

- FSIM if implementation is stable.
- Gradient magnitude error for cloud edges.
- Pearson correlation.
- Histogram distance for brightness temperature distribution.
- Temporal consistency error over generated sequences.

## Dashboard Features

Must-have:

- Upload/select `.nc` sequence.
- Run interpolation.
- Show original low-frequency animation.
- Show interpolated high-frequency animation.
- Show ground truth animation when available.
- Show MSE, PSNR, SSIM plots.
- Export generated `.nc` and PDF/HTML report.

Nice-to-have:

- Difference heatmap.
- ROI selection.
- Timeline scrubber.
- Before/after swipe view.

## Demo Story for Judges

1. Show original 20/30-minute gap where clouds jump.
2. Show baseline linear interpolation and optical-flow baseline artifacts.
3. Show AI optical-flow model preserving cloud motion and structure better.
4. Show quantitative metrics against real `t_mid` ground truth.
5. Apply the model to INSAT-3DS/3DR TIR1 and show 15-minute animation.
6. Export interpolated frame as `.nc` with metadata.

## Implementation Milestones

### Day 1-2

- Set up repo, environment, data readers.
- Download/sample GOES or Himawari TIR data.
- Create `.nc` triplet dataset builder.

### Day 3-4

- Implement linear and classical optical-flow baselines.
- Build evaluation metrics.
- Generate first animations.

### Day 5-7

- Integrate pretrained RIFE or Super SloMo.
- Adapt to thermal IR.
- Fine-tune on satellite triplets if GPU is available.

### Day 8-10

- Build dashboard.
- Add metric plots, heatmaps, report generation.
- Apply model to INSAT sample files.

### Final Polish

- Prepare 2-3 visually impressive case studies.
- Keep one cyclone/thunderstorm/cloud-band example.
- Keep one INSAT-specific demo.
- Prepare fallback demo assets in case live data access fails.

## Minimum Viable Winning Prototype

If time is short, prioritize this:

1. `.nc` input/output support.
2. GOES/Himawari triplet validation.
3. RIFE/Super SloMo inference adapted to TIR.
4. Classical optical-flow baseline comparison.
5. Dashboard with animations and metrics.
6. INSAT output demo at 15-minute interval.

## Key Risks and Fixes

- **Large data files**: use cropped regions and cached samples.
- **MOSDAC access delay**: keep GOES/Himawari prototype ready; plug INSAT files when available.
- **Model too slow**: support patch-based inference and mixed precision.
- **Blurred output**: include edge/gradient loss and compare against optical-flow baseline.
- **Different satellite domains**: normalize brightness temperatures consistently and fine-tune on INSAT if enough samples are available.

