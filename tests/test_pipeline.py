import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import xarray as xr
from PIL import Image

from satflow.cli import main
from satflow.data.nc_io import open_satellite_frame, check_grid
from satflow.models.baselines import optical_flow_interpolate
from satflow.workflows import predictor


def sample(path, minute, image, grid=0):
    ds = xr.Dataset({"CMI":(("y","x"),image,{"units":"K","grid_mapping":"projection"}),
                     "projection":((),0,{"longitude_of_projection_origin":grid}),
                     "band_id":((),13)},coords={"time":np.datetime64("2025-05-01T00:00")+np.timedelta64(minute,"m"),
                                                "x":np.arange(image.shape[1]),"y":np.arange(image.shape[0])})
    ds.attrs["platform_ID"]="G19"
    ds.to_netcdf(path,engine="scipy")


def test_motion_and_endpoints():
    a = cv2.GaussianBlur(np.random.default_rng(3).random((96,96)).astype("float32"),(5,5),1)*50+240
    b = np.roll(a,4,axis=1)
    for t in (0,.25,.5,1):
        mid = optical_flow_interpolate(a,b,t)
        expected = np.roll(a,int(4*t),axis=1)
        np.testing.assert_allclose(mid[20:-20,20:-20],expected[20:-20,20:-20],atol=.25)
    b[25,25]=np.nan
    assert np.isnan(optical_flow_interpolate(a,b,.5)[25,25])
    np.testing.assert_array_equal(optical_flow_interpolate(a,b,0),a)
    with pytest.raises(ValueError):
        optical_flow_interpolate(a,b,1.2)


def test_physical_bias_and_metadata(tmp_path):
    a,b,g,p = [tmp_path/(i+".nc") for i in "abgp"]
    truth = np.arange(256,dtype="float32").reshape(16,16)+180
    truth[0,0]=np.nan
    sample(a,0,truth+5)
    sample(b,30,truth+15)
    sample(g,15,truth)
    main(["interpolate","--frame-a",str(a),"--frame-b",str(b),"--output",str(p),"--method","linear"])
    out = open_satellite_frame(p)
    assert out.time == np.datetime64("2025-05-01T00:15")
    assert "projection" in out.dataset and out.attrs["units"]=="K"
    assert np.isnan(out.array[0,0])
    report = tmp_path/"score.json"
    cmd = ["evaluate","--prediction",str(p),"--target",str(g),"--json-output",str(report)]
    main(cmd)
    metrics=json.loads(report.read_text())
    assert metrics["mae"]==10 and metrics["mse"]==100 and metrics["valid_pixels"]==255
    sample(g,16,truth)
    with pytest.raises(ValueError,match="time"):
        main(cmd)
    sample(g,15,truth,grid=20)
    with pytest.raises(ValueError,match="grid"):
        main(cmd)


def test_native_insat_fixture(tmp_path):
    p = tmp_path/"3SIMG_01MAY2025_0030_L1B_STD.h5"
    with h5py.File(p,"w") as h:
        h["IMG_TIR1"]=np.array([[[0,1],[2,255]]],dtype="uint16")
        h["IMG_TIR1_TEMP"]=[0.,240.,280.]
        h["Latitude"]=np.zeros((2,2))
        h["Longitude"]=np.ones((2,2))
    frame = open_satellite_frame(p)
    assert frame.time == np.datetime64("2025-05-01T00:30")
    np.testing.assert_allclose(frame.array,[[np.nan,240],[280,np.nan]],equal_nan=True)
    assert {"latitude","longitude"} <= set(frame.dataset.coords)


def test_netcdf_product_in_unicode_folder(tmp_path):
    folder = tmp_path / "観測"
    folder.mkdir()
    data = np.arange(256, dtype="float32").reshape(16, 16) + 210
    a, b, output = [folder / name for name in ("a.nc", "b.nc", "mid.nc")]
    sample(a, 0, data)
    sample(b, 30, data + 2)
    main(["interpolate", "--frame-a", str(a), "--frame-b", str(b),
          "--output", str(output), "--method", "linear"])
    assert h5py.is_hdf5(output)
    product = open_satellite_frame(output)
    assert product.time == np.datetime64("2025-05-01T00:15")
    np.testing.assert_array_equal(product.array, data + 1)


def test_sequence_and_learned_report(tmp_path):
    inputs,out = tmp_path/"in",tmp_path/"out"
    main(["demo","--output",str(inputs)])
    main(["sequence","--input",str(inputs),"--output",str(out),"--minutes","20","--references","--method","learned"])
    assert len(list(out.glob("*.nc")))==3
    with Image.open(out/"comparison.gif") as gif:
        assert gif.n_frames==7
    main(["benchmark","--input",str(inputs),"--output",str(out)])
    import csv
    with (out/"metrics.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    methods = {row["method"] for row in scores}
    assert {"persistence","linear","flow","learned","symmetric"} <= methods
    assert len(scores) == 3*len(methods)
    assert (out/"report.html").is_file() and (out/"scores.png").is_file()
    weight = tmp_path/"model.pt"
    main(["train","--input",str(inputs),"--output",str(weight),"--epochs","1"])
    with pytest.raises(ValueError,match="overlaps"):
        main(["benchmark","--input",str(inputs),"--output",str(out),"--checkpoint",str(weight)])
