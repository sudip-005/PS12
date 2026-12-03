# SatFlow-Interp

AI-assisted optical-flow frame interpolation for geostationary thermal infrared satellite imagery.

This project targets ISRO Hackathon Problem Statement 12: enhancing the temporal resolution of satellite imagery by generating intermediate frames between consecutive `.nc` / `.h5` satellite observations.

## Release progress

**Phase 1 is complete as of December 3, 2026.** SatFlow 0.3.0 on `satflow-project-updates` packages the CLI, dashboard, trained GOES-19 models, and example observations. The same wheel passed all 15 pipeline tests on both Windows and Linux. The installed CLI generated a timestamped NetCDF frame and an animation, and the dashboard produced a downloadable result. [Verified build](https://github.com/sudip-005/PS12/actions/runs/47072762305) · [Installation and usage](https://github.com/sudip-005/PS12/blob/satflow-project-updates/README.md)

The INSAT workflow takes consecutive 30-minute TIR1 scans and generates a 15-minute or 7½-minute series. Native-format HDF5 fixtures and calibrated NetCDF files cover the processing path. On six withheld GOES-19 midpoints, the symmetric model achieved a mean absolute error of **1.518 K**. Accuracy on real INSAT observations remains pending. [INSAT processing guide](https://github.com/sudip-005/PS12/blob/satflow-project-updates/docs/insat-runs.md) · [GOES-19 measurements](https://github.com/sudip-005/PS12/blob/satflow-project-updates/validation/motion-goes19/by_event.csv)

The Phase 2 command ships in the 0.4.0 development build. It produces a JSON report for an approved download, including catalogue IDs, input hashes, native-grid pixel counts and maximum numerical differences. [Phase 2 build and tests](https://github.com/sudip-005/PS12/actions/runs/47130871781)

## Project plan

| Phase | Status | What closes the phase |
|---|---|---|
| 1. Reproducible installation | **Done** | The same wheel passed clean-install, CLI, and dashboard checks on Windows and Linux. The build records the source revision, wheel hash, and dependency versions. |
| 2. Verify real INSAT inputs | **In progress** | Three official INSAT-3DS granules identified. The qualification CLI checks file values and matches the files to official granule IDs. Fixture regressions cover both checks. Pixel-level verification awaits the original HDF5 files. Qualify INSAT-3DR separately. |
| 3. Verify generated products | **In progress** | Fixture checks cover both output cadences. Repeat on real scans and verify every exported frame’s time, grid, units, mask, and source observations. |
| 4. Validate model accuracy | **In progress** | GOES-19 results cover one date. Compare methods on independent dates and real INSAT events. Direct accuracy claims at 15 or 7½ minutes require observations at those times. |
| 5. Measure workstation performance | **Pending** | Record full-disk runtime, peak memory, and disk use on named hardware. Verify recovery after interruption and low disk space. |
| 6. Release and handover | **Pending** | Tag the accepted revision, publish weights and operating instructions, and have a second operator reproduce the reference run. |

**Phase 2 acquisition target.** MOSDAC's public catalogue lists `3SIMG_L1B_STD` scans for June 19, 2026 at 00:00, 00:30 and 01:00 UTC. Their granule IDs are `17936304`, `17936406` and `17936540`, respectively. The original HDF5 downloads require an approved MOSDAC account. With those files, `satflow qualify-insat` on the development branch checks source temperatures, geolocation, missing-data masks and acquisition times, then records evidence and SHA-256 hashes. Real-file qualification and INSAT interpolation accuracy remain open. [Official catalogue result saved in the project](https://github.com/sudip-005/PS12/blob/02bbaada21cd08722e47ef1569d10f8540afd92f/validation/insat/catalogue-20260619.json) · [Qualification instructions](https://github.com/sudip-005/PS12/blob/eb87cfa6ff107a62c99aa62ee890f6e2d87fe036/docs/insat-runs.md#qualify-original-observations) · [MOSDAC download manual](https://mosdac.gov.in/downloadapi-manual)

 [Full release plan and acceptance evidence](https://github.com/sudip-005/PS12/blob/satflow-project-updates/docs/release-plan.md)

## Prototype available on main

The first build includes:

- NetCDF/HDF5-style array loading helpers.
- Robust thermal image normalization.
- Linear interpolation baseline.
- Classical optical-flow midpoint interpolation baseline.
- Image quality metrics: MSE, MAE, PSNR, SSIM, correlation, gradient error.
- CLI for interpolating two frames and saving an output `.nc`.
- Streamlit dashboard skeleton for side-by-side visualisation and metrics.

## Install from main

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## CLI Example

```powershell
python -m satflow.cli interpolate `
  --frame-a data/samples/frame_000.nc `
  --frame-b data/samples/frame_020.nc `
  --output outputs/frames/frame_010_interpolated.nc `
  --method flow
```

With ground truth:

```powershell
python -m satflow.cli evaluate `
  --prediction outputs/frames/frame_010_interpolated.nc `
  --target data/samples/frame_010.nc
```

## Dashboard

```powershell
streamlit run dashboard/app.py
```

## Roadmap

See [WINNING_ROADMAP.md](WINNING_ROADMAP.md).
