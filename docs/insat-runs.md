# Processing an INSAT TIR1 series

Start with two or more consecutive 30-minute INSAT-3DS or INSAT-3DR TIR1 observations from the same satellite. Keep your original files in a separate input directory. For a quantitative check, supply at least three scans.

## Input formats

- Native L1B HDF5 files need the count image `IMG_TIR1`, the brightness-temperature lookup table `IMG_TIR1_TEMP`, and latitude and longitude on the thermal grid. The reader applies packing factors and masks missing counts, invalid temperatures and invalid navigation.
- A calibrated NetCDF needs one 2D Kelvin image, acquisition time, `platform_ID`, `channel="TIR1"`, and either geographic coordinates or projected axes with a CF grid mapping. An example variable name is `brightness_temperature`.
- MOSDAC documents the imager product families and filenames. Use the original thermal data for processing. [INSAT-3DS operational products](https://mosdac.gov.in/docs/INSAT-3DS_Operational_Products_V1.pdf)

## Generate a run

```powershell
satflow insat --input data/raw/insat --output outputs/insat
```

The default symmetric model inserts one frame between each pair. For scans at 00:00, 00:30 and 01:00 UTC, it produces 00:15 and 00:45. With three scans it also makes a separate prediction for 00:30 using only 00:00 and 01:00. The errors in the withheld report describe that 60-to-30-minute experiment. Direct measurement of the 15-minute product would require observations at the generated times.

| Option | Effect |
|---|---|
| `--parts 4` | Generates three intermediate frames per pair at nominal 7.5-minute intervals. |
| `--roi ROW COLUMN HEIGHT WIDTH` | Reads a rectangular window using zero-based grid indices. This reduces memory and disk use. |
| `--registration-radius-km 4` | Maps each later scan to the first scan's latitude/longitude grid when grids differ. The example radius is 4 km. Choose it for the navigation uncertainty of your data. |
| `--product-only` | Exports the NetCDF sequence and animation and skips the withheld benchmark. |
| `--method motion` | Uses the bundled GOES-trained motion correction checkpoint. The manifest records which model generated the series. |

The command prints a new run directory when it finishes. Open its `index.html` for playback, `sequence/` for timestamped NetCDF files, and `withheld/metrics.csv` for the per-method scores when available. The manifest lists the source names, UTC times, input and output checksums, and valid-pixel fractions.

## Use the dashboard

Run `satflow dashboard`, select **INSAT series**, and upload the observations together. For full-disk files already on the dashboard computer, set a folder before launching it. This avoids copying the inputs through the browser.

```powershell
$env:SATFLOW_INSAT_DIR = (Resolve-Path data/raw/insat).Path
satflow dashboard
```

Select **Configured folder**, choose the cadence, and click **Process INSAT series**. **Download INSAT run** saves a ZIP with the same product layout as the CLI. Long series can be written straight to disk using the CLI.

## Verify a delivered product

After moving a run or extracting its ZIP, point `--run` to the directory containing `manifest.json`. Supply `--input` to compare the originals as well.

```powershell
satflow verify-insat --run outputs/extracted-run --input data/raw/insat
```

Verification checks the NetCDF inventory, file hashes, generated timestamps, method, platform, thermal units and checkpoint identity against the manifest. New runs also include checksums for playback and report files. A discrepancy produces a nonzero exit code and identifies the failed check.

## Qualify original observations

Select **INSAT-3DS → Imager → 3SIMG_L1B_STD** in MOSDAC. Three adjacent nominal slots on one platform are sufficient. The public catalogue accepts anonymous searches. The official download client requires an approved account. Supply credentials to MOSDAC locally. Record the granule IDs or order reference privately and keep original HDF5 files in a dedicated input directory. [MOSDAC client manual](https://mosdac.gov.in/downloadapi-manual)

Run `satflow qualify-insat --input data/raw/insat --output outputs/qualification.json` from an installation of this development branch. An optional `--source-reference` is copied verbatim into the local report. Use `--platform 3DR` in a separate run when qualifying INSAT-3DR.

For each original file the audit decodes the count-to-temperature lookup and packed navigation independently of the production reader and compares all thermal-grid pixels. Missing-data masks must agree. Maximum numerical differences are 0.0001 K and 0.000001 degree. The original product name may come from the HDF5 header if the local file has been renamed. The audit expects a declared platform and acquisition start, starts within 90 seconds of the nominal names, 30-minute nominal steps, and actual gaps within 30 seconds of 30 minutes. These are SatFlow acceptance tolerances. A failure identifies the file or check, returns a nonzero exit code and leaves an existing output report intact.

A passing report establishes agreement with the supplied file values. To close Phase 2, retain the matching official acquisition record as provenance and review the evidence for that instrument. The acquisition check and the interpolation accuracy study answer separate questions.

For the June 19 acquisition, use granule IDs `17936304`, `17936406`, and `17936540` with the official client’s `gId` search field, one at a time. Once downloaded, add `--catalogue validation/insat/catalogue-20260619.json` to the qualification command. This binds each file's original product name and nominal UTC to the recorded granule ID and includes the catalogue's SHA-256 in the report. [Saved catalogue evidence](../validation/insat/catalogue-20260619.json)
