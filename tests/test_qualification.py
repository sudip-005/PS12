import hashlib
import json

import h5py
import pytest

from satflow.cli import main
from satflow import qualification
from test_insat import observation


@pytest.fixture
def series(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    for stamp in ("0100", "0030", "0000"):
        name = f"3SIMG_05JUL2026_{stamp}_L1B_STD_V01R00.h5"
        path = folder / name
        observation(path, stamp[:2] + ":" + stamp[2:])
        with h5py.File(path, "r+") as ds:
            ds.attrs["HDF_Product_File_Name"] = name
            ds["IMG_TIR1"].attrs["_FillValue"] = 255
            ds["IMG_TIR1"][0,0,0] = 255
            ds["IMG_TIR1_TEMP"].attrs["missing_value"] = 7
    return folder


def test_qualify_native_source(series, tmp_path):
    first = sorted(series.glob("*.h5"))[0]
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    first.rename(series / "renamed.h5")
    output = tmp_path / "pass.json"
    main(["qualify-insat", "--input", str(series), "--output", str(output),
          "--source-reference", "generated test fixture"])
    evidence = json.loads(output.read_text())
    assert evidence["intervals_seconds"] == [1800, 1800]
    scan = evidence["scans"][0]
    assert scan["sha256"] == digest and scan["original_product"] == first.name
    assert scan["shape"] == [24,32] and scan["missing_pixels"] == 6
    assert scan["max_absolute_difference"]["kelvin"] == 0
    assert scan["source_samples"] and evidence["platform"] == "INSAT-3DS"


@pytest.mark.parametrize("failure", ["counts", "navigation", "mask", "clock", "cadence", "platform"])
def test_qualify_rejects_disagreement(series, tmp_path, monkeypatch, failure):
    path = sorted(series.glob("*.h5"))[0]
    if failure in {"counts", "navigation", "mask"}:
        read = qualification.open_satellite_frame
        def corrupt(path):
            frame = read(path)
            if failure == "counts":
                frame.array[1,1] += 1
            elif failure == "navigation":
                frame.dataset.latitude.values[1,1] += .1
            else:
                frame.array[0,0] = 220
            return frame
        monkeypatch.setattr(qualification, "open_satellite_frame", corrupt)
    else:
        with h5py.File(path, "r+") as ds:
            if failure == "platform":
                ds.attrs["Satellite_Name"] = "INSAT-3DR"
            else:
                ds.attrs["Acquisition_Start_Time"] = "05-Jul-2026T00:03:00" if failure=="clock" else "05-Jul-2026T00:01:00"
    out = tmp_path / "pass.json"
    with pytest.raises(SystemExit) as error:
        main(["qualify-insat", "--input", str(series), "--output", str(out)])
    assert error.value.code == 1 and not out.exists()

def test_catalogue_binding(series, tmp_path):
    paths = sorted(series.glob("*.h5"))
    catalog = tmp_path / "catalogue.json"
    output = tmp_path / "pass.json"
    entries = [dict(identifier=p.name, granule_id=str(i+10), nominal_utc=f"2026-07-05T{clock}:00Z")
               for i,(p,clock) in enumerate(zip(paths, ["00:00","00:30","01:00"]))]
    def save():
        catalog.write_text(json.dumps(dict(dataset_id="3SIMG_L1B_STD", entries=entries)))
    save()
    args = ["qualify-insat", "--input", str(series), "--catalogue", str(catalog), "--output", str(output)]
    assert main(args) == 0
    previous = output.read_bytes()
    evidence = json.loads(previous)
    assert [r["granule_id"] for r in evidence["scans"]] == ["10","11","12"]
    assert evidence["catalogue"]["sha256"] == hashlib.sha256(catalog.read_bytes()).hexdigest()
    entries[0]["identifier"] = "another product"
    save()
    with pytest.raises(SystemExit):
        main(args)
    assert output.read_bytes() == previous
