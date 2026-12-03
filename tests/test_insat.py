import csv
import json

import h5py
import numpy as np
import pytest
import xarray as xr
from PIL import Image

from satflow.cli import main
from satflow.data.nc_io import open_satellite_frame
from satflow.data.navigation import align_navigation
from satflow.workflows import predictor


def observation(path, clock, offset=0, date="05-Jul-2026"):
    y,x = np.indices((24,32))
    with h5py.File(path,"w") as ds:
        ds.attrs["Acquisition_Start_Time"] = f"{date}T{clock}:00"
        ds.attrs["Satellite_Name"] = "INSAT-3DS"
        ds["IMG_TIR1"] = ((2*x + y + int(clock[-2:])//5) % 120)[None].astype("uint16")
        lut = ds.create_dataset("IMG_TIR1_TEMP",data=np.arange(121,dtype="int16"))
        lut.attrs.update(units="K",scale_factor=.5,add_offset=215.)
        for key,raw in [("Latitude",1000+4*y),("Longitude",8000+4*x+offset)]:
            nav = ds.create_dataset(key,data=raw.astype("int16"))
            nav.attrs.update(scale_factor=.01,_FillValue=-32768)
            nav[3,4]=-32768


def test_packaging_cadence_and_reference_separation(tmp_path):
    inputs, output = tmp_path/"input",tmp_path/"runs"
    inputs.mkdir()
    for name,time in [("a","01:00"),("b","00:00"),("c","00:30")]:
        observation(inputs/f"{name}.h5",time,offset=int(name=="c"))
    args=["insat","--input",str(inputs),"--output",str(output),"--roi","2","3","18","20"]
    with pytest.raises(ValueError,match="Navigation"):
        main(args)
    assert list(output.iterdir())==[]
    assert main(args+["--registration-radius-km","2","--method","symmetric"])==0
    run, = output.iterdir()
    manifest=json.loads((run/"manifest.json").read_text())
    assert manifest["registered_files"]==["c.h5"]
    assert manifest["method"]=="symmetric" and len(manifest["checkpoint_sha256"])==64
    products=[open_satellite_frame(run/g["file"]) for g in manifest["generated"]]
    assert [g.time for g in products]==[np.datetime64("2026-07-05T00:15"),np.datetime64("2026-07-05T00:45")]
    assert all(g.array.shape==(18,20) and np.isnan(g.array[1,1]) for g in products)
    original=open_satellite_frame(inputs/"b.h5",roi=[2,3,18,20])
    assert original.array[0,0]==219 and original.dataset.longitude[0,0]==80.12
    with Image.open(run/"sequence/comparison.gif") as gif:
        assert gif.n_frames==5
    with (run/"withheld/metrics.csv").open() as f:
        scores=list(csv.DictReader(f))
    assert {s["reference"] for s in scores}=={"c.h5"}
    assert all(np.datetime64(s["time"])==np.datetime64("2026-07-05T00:30") for s in scores)
    assert (run/"index.html").is_file() and (run/"withheld/scores.png").is_file()
    verify = ["verify-insat", "--run", str(run), "--input", str(inputs)]
    assert main(verify) == 0
    with (run/"withheld/metrics.csv").open("ab") as changed:
        changed.write(b"altered")
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1


def test_pair_supports_quarter_frames_and_preserves_completed_runs(tmp_path):
    inputs,output=tmp_path/"input",tmp_path/"out"
    inputs.mkdir()
    observation(inputs/"a.h5","23:00")
    observation(inputs/"b.h5","23:30")
    args=["insat","--input",str(inputs),"--output",str(output),"--parts","4","--method","linear"]
    main(args)
    run,=output.iterdir()
    times=[open_satellite_frame(p).time for p in sorted((run/"sequence").glob("*.nc"))]
    assert times==[np.datetime64("2026-07-05T23:"+s) for s in ("07:30","15:00","22:30")]
    assert not (run/"withheld").exists()
    observation(inputs/"b.h5","22:00")
    with pytest.raises(ValueError,match="30-minute"):
        main(args)
    assert list(output.iterdir())==[run]


def test_registration_excludes_distant_and_missing_source_samples(tmp_path):
    a,b=tmp_path/"a.h5",tmp_path/"b.h5"
    observation(a,"00:00")
    observation(b,"00:30",offset=1)
    source,ref=open_satellite_frame(b),open_satellite_frame(a)
    source.array[4,5]=np.nan
    with pytest.raises(ValueError,match="radius"):
        align_navigation(source,ref,.1)
    aligned=align_navigation(source,ref,2.)
    assert np.isnan(aligned.array[4,5])
    np.testing.assert_allclose(aligned.dataset.longitude,ref.dataset.longitude,equal_nan=True)


def test_cross_sensor_validation_on_goes_training_date(tmp_path):
    from satflow.insat import run_insat
    files = [tmp_path / f"scan-{i}.h5" for i in range(3)]
    for path, clock in zip(files, ("00:00", "00:30", "01:00")):
        observation(path, clock, date="19-Jun-2026")
    output = run_insat(files, tmp_path / "runs", method="motion")
    with (output / "withheld/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(r["method"] == "motion" and r["reference"] == files[1].name for r in rows)
    assert "GOES-19 training and INSAT" in (output / "withheld/report.html").read_text()


def test_calibrated_netcdf_requires_navigation_and_original_inputs(tmp_path):
    from satflow.insat import run_insat
    ds = xr.Dataset({"brightness_temperature": (("y","x"), np.full((8,8), 264.), {"units":"K"})},
                    attrs={"platform_ID":"INSAT-3DS", "channel":"TIR1"})
    paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
    def save():
        for i, path in enumerate(paths):
            dt = np.datetime64("2026-07-05T00:00") + np.timedelta64(i * 30, "m")
            ds.assign_coords(time=dt).to_netcdf(path, engine="scipy")
    save()
    with pytest.raises(ValueError, match="latitude/longitude"):
        run_insat(paths, tmp_path / "runs", method="linear")
    ds = ds.assign_coords(latitude=("y", [np.nan,1,2,3,4,5,6,7]), longitude=("x", np.arange(8)))
    ds.attrs["satflow_interpolated"] = "true"
    save()
    with pytest.raises(ValueError, match="original observation"):
        run_insat(paths, tmp_path / "runs", method="linear")
    del ds.attrs["satflow_interpolated"]
    save()
    output = run_insat(paths, tmp_path / "runs", method="linear")
    product = open_satellite_frame(next((output / "sequence").glob("*.nc")))
    assert np.isnan(product.array[0]).all()
    np.testing.assert_array_equal(product.array[1:], 264.)


def test_symmetric_inference_is_invariant_to_endpoint_order():
    rng = np.random.default_rng(13)
    a=rng.normal(265,4,(32,48)).astype("float32")
    b=np.roll(a,2,axis=1)+1
    a[5,8]=np.nan
    model=predictor("symmetric")
    np.testing.assert_allclose(model(a,b,.25),model(b,a,.75),atol=.0001,equal_nan=True)
    np.testing.assert_array_equal(model(a,b,0),a)


def test_footprint_rejects_training_region_and_unrecognized_checkpoint():
    from pathlib import Path
    from satflow.eval.footprint import verify_spatial_holdout
    folder = Path(__file__).resolve().parents[1]/"examples/goes19"
    frame = open_satellite_frame(next(folder.glob("*.nc")))
    model = predictor("symmetric")
    with pytest.raises(ValueError,match="overlaps"):
        verify_spatial_holdout(frame,model)
    model.provenance["checkpoint_sha256"] = "unknown"
    with pytest.raises(ValueError,match="No verified"):
        verify_spatial_holdout(frame,model)
