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
