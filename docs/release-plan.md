# SatFlow release plan

## Release target

Deliver an installable research application for a satellite analyst who has consecutive INSAT TIR1 observations. From a clean installation, the analyst can generate 15-minute or 7½-minute geolocated NetCDF frames, identify the observations and model behind each frame, and reproduce a withheld-observation assessment. The first release targets local workstation and headless CLI use. A hosted multi-user service would require separate requirements.

## Starting point

The published development branch was at `7319882` when this plan was prepared. The workspace has a newer INSAT workflow, packaged motion weights, spatial holdout results, and dashboard tests. On six central GOES-19 midpoints the symmetric blend achieved 1.518 K MAE and the motion model achieved 5.911 K² MSE. Those scores cover a single date. Real INSAT acceptance and full-disk resource measurements remain open.

## Delivery milestones

| Phase | Work and dependency | Evidence required to close |
|---|---|---|
| 1. Establish a reproducible build | Reconcile the workspace with the development branch. Inventory source, model hashes, data manifests and test fixtures. Build a wheel from the candidate commit. | A fresh install outside the checkout runs the packaged CLI and dashboard example on Windows and Linux. Save the commit, wheel hash, dependency versions and test results. |
| 2. Qualify real INSAT inputs | In parallel with phase 1, obtain at least three consecutive approved INSAT-3DS TIR1 observations. Record original filenames, timestamps and hashes. Check calibration, fill values and geolocation against independent readings of the source. Repeat for 3DR before claiming verified support. | Preserve a validation manifest and permitted derived results. Verify selected pixel temperatures, navigation, masks and actual scan intervals. Treat download rights and redistribution rights separately. |
| 3. Verify the generated product | Run both cadences through CLI and dashboard. Exercise grid shifts, missing scans, mixed platforms, interrupted writes and repeat runs. Use fixtures now and repeat on phase 2 inputs. | For N consecutive observations, inspect N−1 generated frames at 15-minute cadence or 3(N−1) at 7½-minute cadence. Reopen every NetCDF, verify UTC time, grid, units, missing-data mask, endpoint and model provenance. Failed runs preserve earlier results. |
| 4. Qualify model accuracy | Freeze checkpoints and split definitions before scoring. Compare persistence, linear interpolation, classical flow, symmetric blend and motion correction on independent GOES dates and real INSAT sequences. Keep storms and days together when splitting. | Publish per-event MAE, MSE, coverage, cold-cloud overlap and error maps, including failures. Select the default using a declared primary metric and coverage criterion. Report 60→30-minute INSAT validation separately. Direct 15- or 7½-minute accuracy claims require matched independent observations at those times. |
| 5. Qualify workstation operation | Measure a full-disk pair and a multi-scan series on a named reference machine. Record peak RAM, elapsed time, temporary disk and output size. Test headless execution, low disk space, restart and dashboard download after rerun. | Publish a measured hardware profile, supported sequence sizes, actionable error messages and a recovery example. Check that the CLI and dashboard produce equivalent scientific outputs with the same inputs and settings. |
| 6. Release and hand over | Assemble the tested wheel, source tag, checkpoint hashes, installation guide, model limitations, provenance and operator instructions. Release only the platforms and product variants supported by the evidence. | A second operator can install the exact candidate, process a documented sequence and reproduce reference scores to a declared numerical tolerance. Link CI, validation evidence and known limitations to the release tag. |

## Execution order and ownership

Engineering owns phases 1, 3 and 5. The data-access owner supplies the approved observations for phase 2. The evaluation owner freezes the protocol and reviews phase 4. The release maintainer checks the evidence and signs off phase 6. One person may fill multiple roles. Start the build and data-access work together. Fixture regressions and independent GOES scoring can proceed while INSAT access is pending.

## Resuming after an interruption

At each milestone, record the commit, exact command, input manifest, result location, failures and next unchecked item in the development branch. A phase closes when its evidence is available from the candidate revision. The immediate checkpoint is a clean wheel installation and a passing test suite for the reconciled branch. The external dependency is an approved INSAT observation series.

## Phase 1 acceptance — December 3, 2026

Verified source revision [f33ea17](https://github.com/sudip-005/PS12/commit/f33ea17322f4bfe967d94922a5431fd6484bc2d4). The CI build produced `satflow_interp-0.3.0-py3-none-any.whl` with SHA-256 `4ebab6952c8e68ade5849da10ec6041f268bed3ba385d4905760f917f1c2d5ed`. Both runners installed that exact wheel into a fresh virtual environment, passed `pip check`, generated a dated 256 × 256 NetCDF and a three-frame GIF with the packaged motion checkpoint, and exercised the packaged dashboard through its GOES example download control. [Build and test run](https://github.com/sudip-005/PS12/actions/runs/47072762305) · [Wheel archive](https://github.com/sudip-005/PS12/actions/runs/47072762305/artifacts/15701594894)

| Platform | Python | Pipeline tests | Installation evidence |
|---|---|---:|---|
| Windows x64 | 3.12.10 | 15 passed | [Versions, model and data hashes, JUnit results](https://github.com/sudip-005/PS12/actions/runs/47072762305/artifacts/15701434380) |
| Linux x64 | 3.12.16 | 15 passed | [Versions, model and data hashes, JUnit results](https://github.com/sudip-005/PS12/actions/runs/47072762305/artifacts/15702197396) |

Both CI installations used NumPy 2.5.5, netCDF4 1.7.5.1.post1, xarray 2026.9.0, PyTorch 2.15.0+cpu and Streamlit 1.68.0. The suite treats the previously observed NumPy array-size ABI warning as an error. A dedicated test round-trips NetCDF through a Unicode directory.

All 80 source-tree files in the local build snapshot matched the verified Git revision. Two local Windows builds produced the same wheel hash (`15dc3d64828f332a0c0afea0cf3fdbe9f5ff80b056ccec614f17afd863a161d1`). A separate Python 3.12.5 environment passed all 15 tests and the installed dashboard returned HTTP 200 for its home page and health endpoint. The CI digest above identifies the distributed wheel.

Phase 2 remains open. Its acceptance evidence requires an approved real INSAT observation series.

## Phase 2 progress — December 3, 2026

The public catalogue query identified three consecutive INSAT-3DS L1B STD granules on June 19. The qualification CLI checks native HDF5 calibration, navigation, masks, timestamps and catalogue identity. Fixture regressions cover corrupted output and inconsistent inputs. Real-file qualification remains pending an approved download of the three originals. [Acquisition record](../validation/insat/catalogue-20260619.json) · [Operator instructions](insat-runs.md#qualify-original-observations)
