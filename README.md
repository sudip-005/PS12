# SatFlow-Interp

SatFlow reconstructs thermal infrared satellite observations between scans. It accepts INSAT-3DS and INSAT-3DR TIR1 series, writes geolocated NetCDF brightness temperatures in Kelvin, and evaluates reconstructed frames against withheld observations. Two trained GOES-19 checkpoints, three real GOES-19 example crops, a command-line interface, and a Streamlit dashboard are included.

The INSAT workflow has been exercised with native-format HDF5 fixtures and calibrated NetCDF. Accuracy on real INSAT observations is still unmeasured. The published accuracy figures below are from NOAA GOES-19.

## Phase 2 — official INSAT input qualification

The qualification command is available in the development build. Phase 2 remains open until three consecutive approved INSAT-3DS L1B STD HDF5 files pass the source checks. The command and its failure paths have been tested with generated HDF5 fixtures.

MOSDAC returned granules `17936304`, `17936406` and `17936540` for 00:00, 00:30 and 01:00 UTC on June 19, 2026. [Saved official records](validation/insat/catalogue-20260619.json) · [Public catalogue query run](https://github.com/sudip-005/PS12/actions/runs/47130328550)

Install this branch from its repository root with `python -m pip install -e .`. An anonymous catalogue query can locate candidate granules. The pixel checks use the original HDF5 downloads.

```shell
python scripts/find_insat_triplet.py --day 2026-06-19 --output catalogue.json
satflow qualify-insat --input data/raw/insat --catalogue validation/insat/catalogue-20260619.json --output outputs/insat-qualification.json
```

The report records original product names, SHA-256 hashes, UTC acquisition intervals, valid and missing pixel counts, sample raw counts, and maximum differences from source temperatures and coordinates. [Acquisition and qualification guide](docs/insat-runs.md#qualify-original-observations) · [MOSDAC download manual](https://mosdac.gov.in/downloadapi-manual)

## Install and run

For the Phase 1 binary installation, download the `satflow-wheel` artifact from the [verified Phase 1 run](https://github.com/sudip-005/PS12/actions/runs/47072762305) and extract it. The artifact contains the wheel, its SHA-256 digest and the source revision. In a fresh Python 3.12 virtual environment, run:

```shell
python -m pip install satflow_interp-0.3.0-py3-none-any.whl
python -m pip check
satflow dashboard
```

Run these commands from the extracted wheel directory. The dashboard includes the GOES-19 example. The verification artifacts for Windows and Linux record dependency versions, packaged data and model hashes, and test results for the same wheel. [Verification runs](https://github.com/sudip-005/PS12/actions/workflows/verify.yml?query=branch%3Asatflow-project-updates)

Use Python 3.10 or later in a virtual environment. From the repository root:

```shell
python -m pip install -e ".[test]"
python -m pytest -q
satflow dashboard
```

Open the local address printed by Streamlit. Choose **INSAT series** for MOSDAC inputs or **Sequence playback → GOES-19 example → Generate time-lapse** for an offline run with a real withheld reference. The dashboard provides the generated NetCDF files, animation, and applicable scores in a ZIP. For full-disk files larger than the browser upload limit, use the CLI.

## Process INSAT observations

The [INSAT run guide](docs/insat-runs.md) covers loading large files directly from disk in the dashboard, exporting a product without benchmarking, and verifying the downloaded NetCDF and report files.

Use two or more consecutive, same-platform 30-minute TIR1 observations in a dedicated input directory. The supported MOSDAC standard full-disk product is identified as `3SIMG_L1B_STD` for INSAT-3DS. Native HDF5 files need `IMG_TIR1`, the `IMG_TIR1_TEMP` calibration lookup, and latitude/longitude on the thermal grid. Calibrated NetCDF needs Kelvin units, acquisition time, platform and TIR1 channel metadata, plus geographic coordinates or projected axes with a CF grid mapping. [MOSDAC product guide](https://mosdac.gov.in/docs/INSAT-3DS_Operational_Products_V1.pdf) · [MOSDAC download instructions](https://www.mosdac.gov.in/node/2033)

```shell
satflow insat --input data/raw/insat --output outputs/insat --parts 2
satflow insat --input data/raw/insat --output outputs/insat --parts 4
```

| Setting | Result |
|---|---|
| `--parts 2` | One generated frame between each pair, nominally at 15 minutes |
| `--parts 4` | Three generated frames, nominally at 7½, 15 and 22½ minutes |
| `--roi ROW COLUMN HEIGHT WIDTH` | Process a zero-based crop on the thermal grid |
| `--registration-radius-km R` | Align differing geographic grids to the earliest scan by nearest neighbour. Destinations beyond R stay missing. Choose R for the navigation uncertainty and pixel spacing of the product. |
| `--method symmetric` | Default. Average the learned blend in both endpoint orders. Additional choices are `motion`, `learned`, `flow` and `linear`. |

Each successful command prints a new run directory. Open `index.html` to inspect the animation and any validation report. `sequence/` contains the intermediate frames. `manifest.json` records UTC times, input and output SHA-256 hashes, model identity, registration, and valid-pixel fractions. A failed run leaves earlier runs intact.

With three or more inputs, `withheld/` scores every other interior scan by reconstructing it from its two neighbours. This measures **60-minute inputs → observed 30-minute targets**. The 15- and 7½-minute products require observations at those times to measure their accuracy directly.

## GOES-19 validation

The central test block contains 13 successive 256 × 256 GOES-19 ABI C13 crops from June 19, 2026. Six observed midpoints were withheld from 20-minute endpoint pairs. A one-hour embargo separates all model development times from the test block. Values below are means across frames, with methods evaluated on common valid pixels.

| Method | MAE (K) | MSE (K²) | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Persistence | 4.630 | 52.987 | 26.87 | 0.730 |
| Linear | 3.009 | 24.207 | 30.26 | 0.812 |
| Classical optical flow | 1.555 | 6.029 | 36.33 | 0.9460 |
| Learned blend | 1.523 | 6.262 | 36.17 | 0.9470 |
| Symmetric blend | **1.518** | 6.001 | 36.35 | **0.9475** |
| Motion correction | 1.525 | **5.911** | **36.42** | 0.9472 |

The blend checkpoint also has verified geographic holdouts. On four northwest and four equatorial midpoints, symmetric MAE was 0.484 K and 0.693 K. Northwest MSE increased from 2.131 to 2.135 K² relative to the one-direction blend. Those regions were used to train the separate motion model, so the spatial-holdout reports cover the blend model and baselines. These measurements cover one date. [Central per-frame scores](validation/motion-goes19/metrics.csv) · [Northwest scores](validation/spatial-goes19/northwest/metrics.csv) · [Equatorial scores](validation/spatial-goes19/equatorial/metrics.csv) · [Observed and generated sequence](validation/goes19/comparison.gif)

Reports include valid-pixel coverage, gradient error, 95th-percentile absolute error, and 235 K cold-cloud overlap and centroid displacement. PSNR and SSIM use a fixed 160 K span. Undefined values appear as blank CSV cells or JSON nulls.

## Run the examples and reproduce the measurements

```shell
satflow sequence --input examples/goes19 --output outputs/example --minutes 20 --references --method symmetric
satflow benchmark --input examples/goes19 --output outputs/example-report --same-day-holdout
satflow fetch-goes --day 2025-05-30 --hour 0 --roi 1900 2300 256 256 --output data/raw/independent-day
satflow benchmark --input data/raw/independent-day --output outputs/independent-day
```

The first two commands use the bundled observations. The last two retrieve an independent UTC hour from NOAA's public GOES-19 archive and score the complete triplets. Each downloaded crop records its source URL. GOES L1b radiances are converted with the file's Planck coefficients. Nonzero DQF pixels are excluded.

For training, place the original 33 scans listed in the [source manifest](validation/goes19/sources.csv) in `data/raw/goes19`. The blend uses six central training triplets. The motion model uses 12 training triplets across three regions and selects an epoch using one later central-region triplet. The release checkpoint selected epoch 7 of 8. The final central test block is shared by both experiments.

```shell
python scripts/prepare_goes.py --source data/raw/goes19 --output data/processed/june19 --roi 1900 2300 256 256
satflow train --input data/processed/june19/train --output outputs/goes19.pt --epochs 12
python scripts/prepare_study.py --source data/raw/goes19 --output data/processed/study
satflow train-motion --manifest data/processed/study/release.json --output outputs/motion.pt --epochs 8
satflow evaluate-study --manifest data/processed/study/release.json --output outputs/study --motion-checkpoint outputs/motion.pt --same-day-holdout
```

For custom event studies, use a JSON list with `name`, `split`, `folder`, and `minutes` per sequence. Paths resolve relative to the manifest. The evaluation writes per-frame results, event means, and a worst-event summary. Independent-date evaluation is the default. Spatial holdout for the released blend uses `satflow benchmark --spatial-holdout` and checks the native-grid bounds against its training footprint.

## Single frames and custom checkpoints

```shell
satflow interpolate --frame-a A.nc --frame-b B.nc --output outputs/mid.nc --method symmetric --t 0.5
satflow evaluate --prediction outputs/mid.nc --target reference.nc --json-output outputs/score.json
```

Use `--variable` or `--config configs/goes_ch13.yaml` on interpolation for variable selection. Dated predictions and references must match in time and grid. The CLI accepts `--checkpoint` for the selected learned method. The dashboard reads `SATFLOW_CHECKPOINT` for learned/symmetric blend weights and `SATFLOW_MOTION_CHECKPOINT` for motion weights. `satflow demo --output outputs/synthetic` produces a procedural sequence for offline testing.
